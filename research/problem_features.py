"""Features of the 7,500 MATH train problems under a model, for predicting each problem's success rate.

For each problem (in train_grpo.py's problem_index order) this computes:
- embedding: the mean of the model's last hidden states over the prompt tokens (d = hidden size)
- solution_loss: the model's mean per-token loss on the problem's reference solution (from MATH), given the prompt
- prompt_tokens, solution_tokens: lengths in tokens
Saved as one .npz file. Runs on a GPU:
    $SCRATCH/venvs/vllm_trl/bin/python research/problem_features.py --model $SCRATCH/pgm-tscl/models/<model> \
        --out results/success_rates/<model>_features.npz
"""
import argparse
import os
import sys

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data  # noqa: E402
from eval_vllm import MATH_SUBJECTS  # noqa: E402


def load_math_train_with_solutions():
    """Same order and filter as train_grpo.load_math_train, plus the reference solution."""
    rows = []
    for config_name, subject in MATH_SUBJECTS.items():
        for row in load_dataset("EleutherAI/hendrycks_math", config_name, split="train"):
            answer = data.last_boxed(row["solution"])
            level = row["level"].removeprefix("Level ").strip()
            if answer is None or not level.isdigit():
                continue
            rows.append(dict(problem=row["problem"], solution=row["solution"], level=int(level), subject=subject))
    return rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch_size", type=int, default=4)   # the float logits of 4 x 1,500 tokens x 151k vocabulary are 3.6 GB
    args = parser.parse_args()

    rows = load_math_train_with_solutions()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    embeddings, solution_losses, prompt_lengths, solution_lengths = [], [], [], []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        prompt_ids = [tokenizer(data.format_prompt(row["problem"]))["input_ids"] for row in batch]
        solution_ids = [tokenizer(row["solution"] + tokenizer.eos_token)["input_ids"][:1024] for row in batch]
        sequences = [prompt + solution for prompt, solution in zip(prompt_ids, solution_ids)]
        length = max(len(sequence) for sequence in sequences)
        input_ids = torch.full((len(batch), length), tokenizer.pad_token_id or 0, dtype=torch.long)     # (B, T)
        attention_mask = torch.zeros((len(batch), length), dtype=torch.long)                          # (B, T)
        prompt_mask = torch.zeros((len(batch), length), dtype=torch.bool)                             # (B, T)
        solution_mask = torch.zeros((len(batch), length), dtype=torch.bool)                           # (B, T) tokens to predict
        for row_index, (prompt, sequence) in enumerate(zip(prompt_ids, sequences)):
            input_ids[row_index, :len(sequence)] = torch.tensor(sequence)
            attention_mask[row_index, :len(sequence)] = 1
            prompt_mask[row_index, :len(prompt)] = True
            solution_mask[row_index, len(prompt):len(sequence)] = True
        input_ids, attention_mask = input_ids.cuda(), attention_mask.cuda()
        prompt_mask, solution_mask = prompt_mask.cuda(), solution_mask.cuda()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden = outputs.hidden_states[-1].float()                                                    # (B, T, d)
        embedding = (hidden * prompt_mask[..., None]).sum(1) / prompt_mask.sum(1, keepdim=True)       # (B, d)
        # Token t is predicted from position t - 1.
        log_probs = torch.log_softmax(outputs.logits[:, :-1].float(), dim=-1)                         # (B, T-1, V)
        token_losses = -log_probs.gather(-1, input_ids[:, 1:, None])[..., 0]                         # (B, T-1)
        target_mask = solution_mask[:, 1:]                                                            # (B, T-1)
        solution_loss = (token_losses * target_mask).sum(1) / target_mask.sum(1)                      # (B,)
        embeddings.append(embedding.cpu().numpy())
        solution_losses.append(solution_loss.cpu().numpy())
        prompt_lengths += [len(prompt) for prompt in prompt_ids]
        solution_lengths += [len(solution) for solution in solution_ids]
        if start % (50 * args.batch_size) == 0:
            print(f"{start}/{len(rows)}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, embedding=np.concatenate(embeddings).astype(np.float32),
             solution_loss=np.concatenate(solution_losses), prompt_tokens=np.array(prompt_lengths),
             solution_tokens=np.array(solution_lengths), level=np.array([row["level"] for row in rows]),
             subject=np.array([row["subject"] for row in rows]))
    print(f"saved features of {len(rows)} problems to {args.out}")


if __name__ == "__main__":
    main()
