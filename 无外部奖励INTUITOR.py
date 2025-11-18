import torch
import torch.nn.functional as F
import torch.optim as optim
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from dataclasses import dataclass
from torch.utils.data import Dataset

@dataclass
class IntuitorConfig:
    model_name: str = 'gpt2'
    batch_size: int = 128
    num_candidates: int = 7
    kl_penalty: int = 0.005
    lr: int = 3e-5
    max_length: int = 1024
    num_epochs: int = 3
    clip_epsilon: float = 0.2
    advantage_scale: float = 1.0
    use_online_self_certainty: bool = True

class SelfCertaintyCalculator:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.uniform_dist = torch.ones(vocab_size) / vocab_size

    def compute_self_certainty(self, logits, attention_mask):
        """计算自我确定性分数"""
        # 获取概率分布
        probs = F.softmax(logits, dim=-1)  # [batch_size, seq_len, vocab_size]

        # 将均匀分布移到设备上
        uniform = self.uniform_dist.to(logits.device).unsqueeze(0).unsqueeze(0)  # [1, 1, vocab_size]

        # 计算每个位置的KL散度：KL(uniform || p)
        kl_divergence = F.kl_div(
            input=torch.log(probs + 1e-8),
            target=uniform.expand_as(probs),
            reduction='none',
            log_target=False
        ).sum(dim=-1)  # [batch_size, seq_len]

        kl_divergence = kl_divergence * attention_mask

        # 计算序列平均自我确定性
        seq_lengths = attention_mask.sum(dim=1)
        self_certainty = kl_divergence.sum(dim=1) / (seq_lengths + 1e-8)

        return self_certainty 

    def compute_token_level_self_certainty(self, logits):
        """计算token级别的自我确定性"""
        probs = F.softmax(logits, dim=-1)
        uniform = self.uniform_dist.to(logits.device).unsqueeze(0).unsqueeze(0)

        token_self_certainty = F.kl_div(
            input=torch.log(probs + 1e-8),
            target=uniform.expand_as(probs),
            reduction='none',
            log_target=False
        ).sum(dim=-1)

        return token_self_certainty
    
class GRPOTrainer:
    def __init__(self, model, tokenizer, config):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.self_certainty_calculator = SelfCertaintyCalculator(len(tokenizer))

        # 参考模型（用于KL散度计算）
        device = next(model.parameters()).device
        self.reference_model = AutoModelForCausalLM.from_pretrained(self.config.model_name).to(device)
        self.reference_model.eval()

        for param in self.reference_model.parameters():
            param.requires_grad = False
        
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.config.lr)

    def compute_advantages(self, self_certainty_scores):
        advantages = (self_certainty_scores - self_certainty_scores.mean()) / (self_certainty_scores.std() + 1e-8)
        return advantages * self.config.advantage_scale
    
    def compute_kl_penalty(self, logits, ref_logits, attention_mask):
        probs = F.softmax(logits, dim=-1)
        ref_probs = F.softmax(ref_logits, dim=-1)

        kl_divergence = F.kl_div(
            input=torch.log(probs + 1e-8),
            target=ref_probs,
            reduction='none',
            log_target=False
        ).sum(dim=-1)

        kl_divergence = kl_divergence * attention_mask

        seq_lengths = attention_mask.sum(dim=1)
        avg_kl = kl_divergence.sum(dim=1) / (seq_lengths + 1e-8)

        return avg_kl
    
    def generate_candidates(self, input_ids, num_candidates):
        self.model.eval()

        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)

        batch_size = input_ids.shape[0]
        all_candidates_ids = []
        all_attention_mask = []

        with torch.no_grad():
            for i in range(batch_size):
                expanded_input = input_ids[i:i+1].repeat(num_candidates, 1)

                outputs = self.model.generate(
                    expanded_input,
                    max_new_tokens=self.config.max_length,
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=0.7,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    attention_mask=torch.ones_like(expanded_input)
                )

                input_len = expanded_input.shape[1]
                generated_ids = outputs[:, input_len:]

                full_sequence = torch.cat([expanded_input, generated_ids], dim=1)
                attention_mask = torch.ones_like(full_sequence)

                all_candidates_ids.append(full_sequence)
                all_attention_mask.append(attention_mask)

        candidates_ids = torch.cat(all_candidates_ids, dim=0)
        candidates_mask = torch.cat(all_attention_mask, dim=0)

        return candidates_ids, candidates_mask
    
    def compute_gradients(self, input_ids, attention_mask, candidate_ids, candidate_masks):
        self.model.train()
        batch_size = input_ids.shape[0]
        num_candidates = self.config.num_candidates

        # 前向传播计算候选的logits
        candidates_outputs = self.model(
            candidate_ids,
            attention_mask=candidate_masks,
            output_hidden_states=False,
            output_attentions=False,
            return_dict=True
        )
        candidates_logits = candidates_outputs.logits

        # 计算自我确定性奖励
        self_certainty_scores = self.self_certainty_calculator.compute_self_certainty(candidates_logits, candidate_masks)

        # 计算优势函数
        advantages = []
        for i in range(batch_size):
            batch_scores = self_certainty_scores[i*num_candidates:(i+1)*num_candidates]
            batch_advantages = self.compute_advantages(batch_scores)
            advantages.append(batch_advantages)
        advantages = torch.cat(advantages)

        # 计算参考模型的logits
        with torch.no_grad():
            ref_outputs = self.reference_model(
                candidate_ids,
                attention_mask=candidate_masks,
                output_hidden_states=False,
                output_attentions=False,
                return_dict=True
            )
            ref_logits = ref_outputs.logits

        # 计算重要性采样比率
        candidate_probs = F.log_softmax(candidates_logits, dim=-1)
        with torch.no_grad():
            ref_probs = F.log_softmax(ref_logits, dim=-1)

        # 获取生成的token
        input_lens = []
        for i in range(batch_size * num_candidates):
            input_len = torch.where(candidate_ids[i] == self.tokenizer.eos_token_id)[0]
            if len(input_len) > 0:
                input_lens.append(input_len[0].item() + 1)
            else:
                input_lens.append(input_ids.shape[1])

        # 计算每个token的重要性采样比率
        ratios = []
        kl_penalties = []

        for i in range(batch_size * num_candidates):
            input_len = input_lens[i]
            gen_len = candidate_ids.shape[1] - input_len

            if gen_len <= 0:
                ratios.append(torch.tensor(0.0).to(candidate_ids.device))
                kl_penalties.append(torch.tensor(0.0).to(candidate_ids.device))
                continue
        
            # 获取生成部分的概率
            gen_candidate_probs = candidate_probs[i, input_len:input_len+gen_len]
            gen_ref_probs = ref_probs[i, input_len:input_len+gen_len]
            gen_tokens = candidate_ids[i, input_len:input_len+gen_len]
            
            # 计算重要性采样比率
            candidate_token_probs = torch.gather(
                gen_candidate_probs, -1, gen_tokens.unsqueeze(-1)
            ).squeeze(-1)
            ref_token_probs = torch.gather(
                gen_ref_probs, -1, gen_tokens.unsqueeze(-1)
            ).squeeze(-1)

            ratio = torch.exp(candidate_token_probs - ref_token_probs)
            ratios.append(ratio.mean())

            # 计算KL散度惩罚
            kl_penalty = F.kl_div(
                candidate_probs[i, input_len:],
                ref_probs[i, input_len:],
                reduction='batchmean',
                log_target=True
            )
            kl_penalties.append(kl_penalty)

        ratios = torch.stack(ratios)
        kl_penalties = torch.stack(kl_penalties)

        # 计算裁剪的目标函数
        advantages = advantages.to(ratios.device)
        surrogate1 = ratios * advantages
        surrogate2 = torch.clamp(ratios, 1 - self.config.clip_epsilon, 1 + self.config.clip_epsilon) * advantages

        # GRPG目标函数
        grpo_objective = torch.min(surrogate1, surrogate2) - self.config_kl_penalty * kl_penalties

        loss = -grpo_objective.mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        metrics = {
            'loss': loss.item(),
            'self_certainty_mean': self_certainty_scores.mean().item(),
            'self_certainty_std': self_certainty_scores.std().item(),
            'advantages_mean': advantages.mean().item(),
            'kl_penalty_mean': kl_penalties.mean().item(),
            'grpo_objective': grpo_objective.mean().item()
        }
        
        return metrics
    
class MathDataset(Dataset):
    def __init__(self, tokenizer, max_length=1024, num_samples=1000):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.num_samples = num_samples
        
        self.samples = self._generate_math_problems()
    
    def _generate_math_problems(self):
        samples = []

        templates = [
            "Solve the following math problem: {problem} Show your reasoning step by step.",
            "Calculate: {problem} Provide a detailed solution.",
            "Math problem: {problem} Think step by step and give the final answer.",
            "{problem} Explain your reasoning clearly."
        ]
        
        math_problems = [
            "What is 15 + 27?",
            "If a rectangle has length 8 and width 5, what is its area?",
            "Solve for x: 2x + 5 = 15",
            "What is 30% of 200?",
            "Calculate the sum of 12, 25, and 38",
            "If a train travels at 60 mph for 2.5 hours, how far does it go?",
            "What is the square root of 144?",
            "Simplify: (3 + 4) × 2 - 5",
            "Find the perimeter of a square with side length 6",
            "Convert 3.5 hours to minutes"
        ]
        
        for i in range(self.num_samples):
            template = templates[i % len(templates)]
            problem = math_problems[i % len(math_problems)]
            text = template.format(problem=problem)
            samples.append(text)
            
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        text = self.samples[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }
    
def setup_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    tokenizer.padding_side = 'left'

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto" if torch.cuda.is_available() else None
    )
    
    return model, tokenizer

def train_intuitor():
    config = IntuitorConfig(
        model_name="gpt2",
        batch_size=4,
        num_candidates=4,
        kl_penalty=0.005,
        lr=3e-5,
        max_length=512,
        num_epochs=2
    )
    
    print("Loading model and tokenizer...")
    model, tokenizer = setup_model_and_tokenizer(config.model_name)
    
    print("Creating dataset...")
    dataset = MathDataset(tokenizer, max_length=config.max_length, num_samples=100)
    
    print("Initializing GRPO trainer...")
    trainer = GRPOTrainer(model, tokenizer, config)
    
    print("Starting training...")
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    
    for epoch in range(config.num_epochs):
        print(f"\n=== Epoch {epoch + 1}/{config.num_epochs} ===")
        
        epoch_losses = []
        epoch_self_certainty = []
        
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= 5:
                break
                
            device = next(model.parameters()).device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            # 生成候选
            candidate_ids, candidate_masks = trainer.generate_candidates(input_ids, config.num_candidates)
            
            # 计算梯度并更新
            metrics = trainer.compute_gradients(input_ids, attention_mask, candidate_ids, candidate_masks)
            
            epoch_losses.append(metrics['loss'])
            epoch_self_certainty.append(metrics['self_certainty_mean'])
            
            if batch_idx % 1 == 0:
                print(f"Batch {batch_idx}: Loss={metrics['loss']:.4f}, "
                      f"SelfCertainty={metrics['self_certainty_mean']:.4f}, "
                      f"Advantage={metrics['advantages_mean']:.4f}")
        
        avg_loss = np.mean(epoch_losses)
        avg_self_certainty = np.mean(epoch_self_certainty)
        print(f"Epoch {epoch + 1} Average - Loss: {avg_loss:.4f}, SelfCertainty: {avg_self_certainty:.4f}")
    
    print("Training completed!")
    
    output_dir = "./intuitor_trained_model"
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")
    
    return model, tokenizer

def evaluate_model(model, tokenizer, test_questions):
    model.eval()
    
    print("\n=== Model Evaluation ===")
    
    for i, question in enumerate(test_questions):
        print(f"\nQuestion {i+1}: {question}")
        
        inputs = tokenizer(question, return_tensors="pt", truncation=True, max_length=512)
        input_ids = inputs.input_ids.to(device)
        
        # 生成多个候选回答
        with torch.no_grad():
            outputs = model.generate(
                inputs.input_ids,
                max_length=600,
                num_return_sequences=3,
                do_sample=True,
                temperature=0.7,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
        
        # 计算每个候选的自我确定性
        self_certainty_calculator = SelfCertaintyCalculator(len(tokenizer))
        
        for j, output in enumerate(outputs):
            generated_text = tokenizer.decode(output, skip_special_tokens=True)
            
            # 计算自我确定性
            with torch.no_grad():
                model_outputs = model(output.unsqueeze(0), output_attentions=False)
                logits = model_outputs.logits
                attention_mask = torch.ones_like(output.unsqueeze(0))
                
                self_certainty = self_certainty_calculator.compute_self_certainty(
                    logits, attention_mask
                ).item()
            
            print(f"\nCandidate {j+1} (Self-Certainty: {self_certainty:.4f}):")
            print(generated_text[len(question):])  # 只打印生成的部分

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    trained_model, trained_tokenizer = train_intuitor()
    
    test_questions = [
        "Solve the following math problem: What is 25 × 4 + 15? Show your reasoning step by step.",
        "Calculate: If a pizza has 8 slices and 3 people eat 2 slices each, how many slices are left? Provide a detailed solution.",
        "Math problem: A car travels at 55 mph for 3 hours. How far does it travel? Think step by step and give the final answer."
    ]
    
    evaluate_model(trained_model, trained_tokenizer, test_questions)