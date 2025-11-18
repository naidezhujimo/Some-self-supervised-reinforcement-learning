import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

class ParallelThoughtGenerator(nn.Module):
    def __init__(self, hidden_size, thought_vocab_size, max_thought_length):
        super().__init__()
        self.hidden_size = hidden_size
        self.thought_vocab_size = thought_vocab_size
        self.max_thought_length = max_thought_length

        self.thought_head = nn.Linear(hidden_size, thought_vocab_size)

    def forward(self, hidden_states, thought_mask=None):
        thought_logits = self.thought_head(hidden_states)
        return thought_logits
    
class MixingHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, base_hidden, thought_hidden):
        combined = base_hidden + thought_hidden
        mixing_weight = self.mlp(combined)
        return mixing_weight

class QuietSTaR(nn.Module):
    def __init__(self, model_name='gpt2', thought_length=4, n_thoughts=3, lookahead_steps=2, thought_vocab_size=None):
        super().__init__()

        self.lm = AutoModelForCausalLM.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # 添加特殊思考标记
        special_tokens = ['<startofthought>', '<endofthought>']
        self.tokenizer.add_special_tokens({'additional_special_tokens': special_tokens})
        self.lm.resize_token_embeddings(len(self.tokenizer))

        self.start_thought_id = self.tokenizer.convert_tokens_to_ids('<startofthought>')
        self.end_thought_id = self.tokenizer.convert_tokens_to_ids('<endofthought>')

        self.thought_length = thought_length
        self.n_thoughts = n_thoughts
        self.lookahead_steps = lookahead_steps

        self.config = self.lm.config
        self.hidden_size = self.config.n_embd

        self.thought_generator = ParallelThoughtGenerator(
            self.hidden_size,
            self.config.vocab_size,
            thought_length
        )

        self.mixing_head = MixingHead(self.hidden_size)

        self.thought_cache = {}

    def forward(self, input_ids, attention_mask, generate_thoughts, teacher_forcing_ids, return_thoughts):
        batch_size, seq_len = input_ids.shape

        # 基础前向传播
        base_outputs = self.lm(
            input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=True
        )
        base_logits = base_outputs.logits
        base_hidden_states = base_outputs.hidden_states[-1]
        past_key_values = base_outputs.past_key_values

        if not generate_thoughts:
            return {
                'logits': base_logits,
                'thought_logits': None,
                'thought_rewards': None,
                'mixing_weights': None
            }
        
        # 并行生成思考
        thought_outputs = self._parallel_generate_thoughts(input_ids, base_hidden_states, past_key_values, attention_mask)

        # 计算思考奖励和混合权重
        thought_results = self._compute_thought_rewards(input_ids, base_hidden_states, base_logits, thought_outputs, teacher_forcing_ids)

        # 混合预测
        mixed_logits = self._mix_predictions(base_logits, thought_results)

        output_dict = {
            'logits': mixed_logits,
            'base_logits': base_logits,
            'thought_logits': thought_results['thought_logits'],
            'thought_rewards': thought_results['rewards'],
            'mixing_weights': thought_results['mixing_weights']
        }
        
        if return_thoughts:
            output_dict['thoughts'] = thought_outputs['thought_sequences']
            
        return output_dict

    def _parallel_generate_thoughts(self, input_ids, base_hidden_states, past_key_values, attention_mask):
        batch_size, seq_len = input_ids.shape

        # 为每个位置准备思考生成
        all_thought_sequences = []
        all_thought_logits = []
        all_thought_hidden_states = []
        
        for pos in range(seq_len):
            pos_thoughts = []
            pos_logits = []
            pos_hidden_states = []

            # 为每个位置生成多个思考
            for thought_idx in range(self.n_thoughts):
                thought_seq, thought_logits, hidden_states = self._generate_single_thought(
                    input_ids, pos, base_hidden_states, past_key_values, attention_mask
                )

                if thought_seq is not None:
                    pos_thoughts.append(thought_seq)
                    pos_logits.append(thought_logits)
                    pos_hidden_states.append(hidden_states)
            
            all_thought_sequences.append(pos_thoughts)
            all_thought_logits.append(pos_logits)
            all_thought_hidden_states.append(pos_hidden_states)
        
        return {
            'thought_sequences': all_thought_sequences,
            'thought_logits': all_thought_logits,
            'thought_hidden_states': all_thought_hidden_states
        }
        
    def _generate_single_thought(self, input_ids, position, base_hidden_states, past_key_values, attention_mask):
        batch_size = input_ids.shape[0]
        
        thought_input = input_ids[:, :position+1]
        start_thought = torch.tensor([[self.start_thought_id]] * batch_size).to(input_ids.device)

        # 初始输入包含开始思考标记
        current_input = torch.cat([thought_input, start_thought], dim=1)

        thought_tokens = []
        thought_logits_list = []
        all_hidden_states = []

        # 生成思考序列
        for step in range(self.thought_length):
            current_seq_len = current_input.shape[1]
            current_attention_mask = torch.ones(batch_size, current_seq_len, device=input_ids.device)

            if step == 0 and past_key_values is not None:
                outputs = self.lm(
                    start_thought,
                    past_key_values=past_key_values,
                    use_cache=True,
                    attention_mask=current_attention_mask[:, -1:]  # 只关注最后一个token
                )
            else:
                outputs = self.lm(
                    current_input,
                    attention_mask=self._extend_attention_mask(attention_mask, current_input.shape[1]),
                    use_cache=True
                )
            next_token_logits = outputs.logits[:, -1, :]
            hidden_states = outputs.hidden_states[-1][:, -1:, :] if outputs.hidden_states else None

            # 采样下一个思考token
            temperature = 0.7
            top_p = 0.9
            next_token_logits = next_token_logits / temperature

            # Top-p采样
            sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # 移除累积概率超过top_p的token
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            next_token_logits[indices_to_remove] = -float('inf')

            next_token_probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(next_token_probs, num_samples=1)

            thought_tokens.append(next_token)
            thought_logits_list.append(next_token_logits)
            if hidden_states is not None:
                all_hidden_states.append(hidden_states)
            
            current_input = torch.cat([current_input, next_token], dim=1)

            if (next_token == self.end_thought_id).all():
                break
        
        if thought_tokens:
            thought_sequence = torch.cat(thought_tokens, dim=1)
            thought_logits = torch.stack(thought_logits_list, dim=1)
            thought_hidden_states = torch.cat(all_hidden_states, dim=1) if all_hidden_states else None
            
            return thought_sequence, thought_logits, thought_hidden_states
        
        return None, None, None

    def _compute_thought_rewards(self, input_ids, base_hidden_states, base_logits, thought_outputs, teacher_forcing_ids):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device

        all_rewards = []
        all_mixing_weights = []
        all_thought_logits = []

        for pos in range(seq_len - 1):
            pos_thoughts = thought_outputs['thought_sequences'][pos]
            pos_thought_hidden = thought_outputs['thought_hidden_states'][pos]
            
            if not pos_thoughts:
                continue

            pos_rewards = []
            pos_mixing_weights = []

            for thought_idx, thought_seq in enumerate(pos_thoughts):
                if thought_seq is None:
                    continue

                    
                # 计算思考后的预测
                thought_hidden = pos_thought_hidden[thought_idx]
                if thought_hidden is None:
                    continue

                thought_input = self._build_thought_sequence(input_ids, pos, thought_seq)

                thought_logits = self._compute_thought_logits(thought_input, thought_hidden)

                # 计算非短视奖励
                reward = self._compute_non_myopic_reward(
                    input_ids, pos, base_logits, thought_logits, teacher_forcing_ids
                )

                # 计算混合权重
                mixing_weight = self.mixing_head(
                    base_hidden_states[:, pos:pos+1],
                    thought_hidden[:, -1:]
                ).squeeze(-1)

                pos_rewards.append(reward)
                pos_mixing_weights.append(mixing_weight)
                all_thought_logits.append(thought_logits)

            if pos_rewards:
                all_rewards.append(torch.stack(pos_rewards).mean(dim=0))
                all_mixing_weights.append(torch.stack(pos_mixing_weights).mean(dim=0))

        return {
            'rewards': all_rewards,
            'mixing_weights': all_mixing_weights,
            'thought_logits': all_thought_logits
        }
    
    def _compute_non_myopic_reward(self, input_ids, position, base_logits, thought_logits, teacher_forcing_ids):
        batch_size = input_ids.shape[0]
        device = input_ids.device

        # 使用教师强制或真实token
        if teacher_forcing_ids is not None:
            target_tokens = teacher_forcing_ids[:, position+1:position+1+self.lookahead_steps]
        else:
            target_tokens = input_ids[:, position+1:position+1+self.lookahead_steps]
        
        actual_lookahead = min(self.lookahead_steps, target_tokens.shape[1])
        if actual_lookahead == 0:
            return torch.tensor(0.0, device=device)
        
        target_tokens = target_tokens[:, :actual_lookahead]

        # 计算基础预测的对数概率
        base_probs = F.log_softmax(base_logits[:, position:position+actual_lookahead], dim=-1)
        base_token_logprobs = torch.gather(base_probs, -1, target_tokens.unsqueeze(-1)).squeeze(-1)
        base_avg_logprob = base_token_logprobs.mean(dim=-1)

        # 计算思考预测的对数概率
        thought_probs = F.log_softmax(thought_logits[:, -actual_lookahead:], dim=-1)
        thought_token_logprobs = torch.gather(thought_probs, -1, target_tokens.unsqueeze(-1)).squeeze(-1)
        thought_avg_logprob = thought_token_logprobs.mean(dim=-1)

        reward = thought_avg_logprob - base_avg_logprob

        return reward.mean()

    def _mix_predictions(self, base_logits, thought_results):
        mixed_logits = base_logits.clone()
        mixing_weights = thought_results['mixing_weights']
        thought_logits_list = thought_results['thought_logits']
        
        if not mixing_weights or not thought_logits_list:
            return mixed_logits
        
        # 简化的混合策略：使用平均混合权重
        avg_mixing_weight = torch.stack(mixing_weights).mean() if mixing_weights else torch.tensor(0.5)
        
        # 在实际实现中，这里应该更精细地混合不同位置的预测
        # 这里简化处理
        return avg_mixing_weight

    def _build_thought_sequence(self, input_ids, position, thought_seq):
        batch_size = input_ids.shape[0]

        prefix = input_ids[:, :position+1]

        start_thought = torch.tensor([[self.start_thought_id]] * batch_size).to(input_ids.device)
        
        end_thought = torch.tensor([[self.end_thought_id]] * batch_size).to(input_ids.device)
        
        # 组合序列: [前缀] + <start> + [思考] + <end>
        thought_sequence = torch.cat([prefix, start_thought, thought_seq, end_thought], dim=1)
        
        return thought_sequence

    def _compute_thought_logits(self, thought_input, thought_hidden_states):
        # 使用思考后的隐藏状态计算logits
        thought_logits = self.lm.lm_head(thought_hidden_states)
        return thought_logits

    def _extend_attention_mask(self, attention_mask, new_seq_len):
        if attention_mask is None:
            return None
            
        batch_size = attention_mask.shape[0]
        device = attention_mask.device
        
        # 创建新的注意力掩码，全部为1（表示可以关注所有位置）
        extended_mask = torch.ones(batch_size, new_seq_len, device=device)
        
        # 如果原始掩码的长度小于新序列长度，只复制有效部分
        original_len = attention_mask.shape[1]
        if original_len <= new_seq_len:
            extended_mask[:, :original_len] = attention_mask
        else:
            # 如果原始掩码更长，只取前new_seq_len个位置
            extended_mask = attention_mask[:, :new_seq_len]
        
        return extended_mask

class QuietSTaRTrainer:
    def __init__(self, model, lr=1e-5, reinforce_lambda=0.1, thought_lambda=1.0):
        self.model = model
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        self.reinforce_lambda = reinforce_lambda
        self.thought_lambda = thought_lambda
    
    def compute_loss(self, input_ids, model_outputs, attention_mask=None):
        base_logits = model_outputs['base_logits']
        mixed_logits = model_outputs['logits']
        thought_rewards = model_outputs['thought_rewards']

        # 语言建模损失
        shift_labels = input_ids[:, 1:].contiguous()
        shift_logits = mixed_logits[:, :-1, :].contiguous()

        lm_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=self.model.tokenizer.pad_token_id
        )

        # REINFORCE 损失
        reinforce_loss = torch.tensor(0.0, device=input_ids.device)
        if thought_rewards and len(thought_rewards) > 0:
            rewards = torch.stack(thought_rewards)

           # 只使用正奖励（论文中的技巧）
            positive_rewards = rewards[rewards > 0]
            if len(positive_rewards) > 0:
                # 最大化正奖励
                reinforce_loss = -positive_rewards.mean()
        
        # 思考正则化损失（鼓励思考简洁）
        thought_regularization = torch.tensor(0.0, device=input_ids.device)
        
        total_loss = (lm_loss + 
                     self.reinforce_lambda * reinforce_loss + 
                     self.thought_lambda * thought_regularization)
        
        return {
            'total_loss': total_loss,
            'lm_loss': lm_loss,
            'reinforce_loss': reinforce_loss,
            'thought_regularization': thought_regularization,
            'avg_reward': rewards.mean() if thought_rewards else torch.tensor(0.0)
        }
    
    def train_step(self, input_ids, attention_mask=None):
        self.model.train()
        self.optimizer.zero_grad()

        outputs = self.model(
            input_ids, 
            attention_mask=attention_mask,
            generate_thoughts=True,
            teacher_forcing_ids=None,
            return_thoughts=False
        )

        loss_dict = self.compute_loss(input_ids, outputs, attention_mask)

        loss_dict['total_loss'].backward()
        self.optimizer.step()
    
        return loss_dict

def create_sample_data(tokenizer, num_samples=10, max_length=20):
    texts = [
        "The cat sat on the mat and looked out the window.",
        "In mathematics, the proof of the theorem requires careful reasoning.",
        "To solve this problem, we need to consider all possible solutions.",
        "The weather today is very pleasant for outdoor activities.",
        "Machine learning models can benefit from reasoning capabilities.",
        "The company reported increased profits for the last quarter.",
        "Scientific discoveries often come from unexpected observations.",
        "Programming requires logical thinking and attention to detail.",
        "The history of artificial intelligence spans several decades.",
        "Effective communication is essential for successful teamwork."
    ]
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    encodings = tokenizer(
        texts[:num_samples],
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    return encodings['input_ids'], encodings['attention_mask']

def evaluate_model(model, tokenizer, test_prompts, attention_mask=None):
    model.eval()
    results = []
    
    for prompt in test_prompts:
        inputs = tokenizer(prompt, return_tensors='pt')
        input_ids = inputs['input_ids']

        with torch.no_grad():
            # 不带思考的生成
            base_outputs = model(input_ids,
                                 attention_mask=attention_mask,
                                 generate_thoughts=False,
                                 teacher_forcing_ids=None,
                                 return_thoughts=False)
            base_logits = base_outputs['logits']
            
            # 带思考的生成
            thought_outputs = model(input_ids,
                                    attention_mask=attention_mask,
                                    generate_thoughts=True,
                                    return_thoughts=True,
                                    teacher_forcing_ids=None,)
            thought_logits = thought_outputs['logits']
            
            # 生成文本
            base_next_token = torch.argmax(base_logits[0, -1, :])
            thought_next_token = torch.argmax(thought_logits[0, -1, :])
            
            base_word = tokenizer.decode(base_next_token)
            thought_word = tokenizer.decode(thought_next_token)
            
            thoughts = thought_outputs.get('thoughts', [])
            
        results.append({
            'prompt': prompt,
            'base_prediction': base_word,
            'thought_prediction': thought_word,
            'thoughts': thoughts
        })
    
    return results

def main():
    model = QuietSTaR(
        model_name="gpt2",
        thought_length=3,
        n_thoughts=2,
        lookahead_steps=2
    )
    
    trainer = QuietSTaRTrainer(model, lr=1e-5)
    
    input_ids, attention_mask = create_sample_data(model.tokenizer)
    
    print("开始训练 Quiet-STaR...")
    
    for epoch in range(5):
        total_loss = 0
        total_reward = 0
        
        for i in range(len(input_ids)):
            batch_input = input_ids[i:i+1]
            batch_mask = attention_mask[i:i+1] if attention_mask is not None else None
            
            loss_dict = trainer.train_step(batch_input, batch_mask)
            
            total_loss += loss_dict['total_loss'].item()
            total_reward += loss_dict['avg_reward'].item()
            
            if i % 2 == 0:
                print(f"Epoch {epoch}, Batch {i}, Loss: {loss_dict['total_loss'].item():.4f}, "
                      f"Reward: {loss_dict['avg_reward'].item():.4f}")
        
        avg_loss = total_loss / len(input_ids)
        avg_reward = total_reward / len(input_ids)
        print(f"Epoch {epoch} 完成 - 平均损失: {avg_loss:.4f}, 平均奖励: {avg_reward:.4f}")
    
    test_prompts = [
        "The solution to the equation is",
        "To prove this theorem, we need to",
        "The most important factor is"
    ]
    
    print("\n评估模型...")
    results = evaluate_model(model, model.tokenizer, test_prompts)
    
    for result in results:
        print(f"\n提示: {result['prompt']}")
        print(f"基础预测: {result['base_prediction']}")
        print(f"思考预测: {result['thought_prediction']}")
        
        if result['thoughts']:
            print("思考内容:")
            for i, thought_list in enumerate(result['thoughts']):
                if thought_list:
                    for j, thought in enumerate(thought_list):
                        if thought is not None:
                            thought_text = model.tokenizer.decode(thought[0])
                            print(f"  位置 {i}, 思考 {j}: {thought_text}")

if __name__ == "__main__":
    main()