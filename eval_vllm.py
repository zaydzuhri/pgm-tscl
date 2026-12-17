"""Final evaluation of saved models with vLLM, on the full MATH test set (5,000 problems).

MATH-500 has a standard error of about 2.2 points at 40% accuracy, which is as large as the differences
between teachers. The full test set brings it down to about 0.7 points. Prompt, greedy decoding,
max_new_tokens and answer checking are the same as in train.py (data.format_prompt, data.is_correct).
MATH-500 is a subset of the full test set, so its accuracy is reported too.

Runs in the separate vLLM environment (vLLM pins its own torch version):
    $SCRATCH/venvs/vllm/bin/python eval_vllm.py --models $SCRATCH/pgm-tscl/models/sft_s0 ... --out results/eval.jsonl
Each model gives one JSON line with overall, per-level, per-subject and MATH-500 accuracy.

With --split train --samples 8 --temperature 1.0 --per_problem_out x.jsonl it instead samples 8 answers for each of
the 7,500 MATH train problems (same order as train_grpo.py's problem_index), as GRPO does, and writes each
problem's number of correct answers: the success rates of the model before GRPO.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from datasets import load_dataset

import data

MATH_SUBJECTS = {"algebra": "Algebra", "counting_and_probability": "Counting & Probability", "geometry": "Geometry",
                 "intermediate_algebra": "Intermediate Algebra", "number_theory": "Number Theory",
                 "prealgebra": "Prealgebra", "precalculus": "Precalculus"}


def load_math_test():
    """The 5,000 MATH test problems, with the reference answer taken from the last \\boxed{} of the solution."""
    rows = []
    for config_name, subject in MATH_SUBJECTS.items():
        for row in load_dataset("EleutherAI/hendrycks_math", config_name, split="test"):
            level = row["level"].removeprefix("Level ").strip()
            rows.append(dict(problem=row["problem"], answer=data.last_boxed(row["solution"]),
                             level=int(level) if level.isdigit() else 0, subject=subject))
    math500_problems = {row["problem"] for row in load_dataset("HuggingFaceH4/MATH-500", split="test")}
    for row in rows:
        row["in_math500"] = row["problem"] in math500_problems
    return [row for row in rows if row["answer"] is not None]


def load_math_train():
    """The MATH train problems in the order and with the filter of train_grpo.load_math_train (so the position is
    train_grpo's problem_index)."""
    rows = []
    for config_name, subject in MATH_SUBJECTS.items():
        for row in load_dataset("EleutherAI/hendrycks_math", config_name, split="train"):
            answer = data.last_boxed(row["solution"])
            level = row["level"].removeprefix("Level ").strip()
            if answer is None or not level.isdigit():
                continue
            rows.append(dict(problem=row["problem"], answer=answer, level=int(level), subject=subject, in_math500=False))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True, help="saved model directories (HF format)")
    parser.add_argument("--out", required=True, help="JSONL file; one line per model is appended")
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=0, help="only the first N problems (for a quick test)")
    parser.add_argument("--split", default="test", choices=["test", "train"])
    parser.add_argument("--samples", type=int, default=1, help="answers per problem (accuracy averages over them)")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy decoding")
    parser.add_argument("--per_problem_out", default="", help="JSONL file for each problem's number of correct answers")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    examples = load_math_test() if args.split == "test" else load_math_train()
    if args.limit:
        examples = examples[:args.limit]
    prompts = [data.format_prompt(example["problem"]) for example in examples]
    print(f"{len(examples)} {args.split} problems, {sum(example['in_math500'] for example in examples)} of them in MATH-500")
    # bf16 needs compute capability 8.0 (A100, L40S); older GPUs (V100, RTX 8000) generate in fp16.
    dtype = "bfloat16" if torch.cuda.get_device_capability()[0] >= 8 else "float16"
    sampling_params = SamplingParams(n=args.samples, temperature=args.temperature, max_tokens=args.max_new_tokens)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    already_evaluated = set()
    if os.path.exists(args.out):   # a requeued job does not evaluate (and count) the same model twice
        already_evaluated = {json.loads(line)["model"] for line in open(args.out) if line.strip()}
    for model_path in args.models:
        if model_path in already_evaluated:
            print(f"{model_path} is already in {args.out}, skipping")
            continue
        start_time = time.time()
        llm = LLM(model=model_path, dtype=dtype, seed=0, gpu_memory_utilization=0.85, enable_prefix_caching=False)
        outputs = llm.generate(prompts, sampling_params)
        correct_counts = np.array([sum(data.is_correct(answer.text, example["answer"]) for answer in output.outputs)
                                   for output, example in zip(outputs, examples)])    # (num_examples,) correct answers
        correct = correct_counts / args.samples                                       # (num_examples,) success rate
        if args.per_problem_out:
            with open(args.per_problem_out, "w") as per_problem_file:
                for index, (example, count) in enumerate(zip(examples, correct_counts)):
                    per_problem_file.write(json.dumps(dict(problem_index=index, level=example["level"], subject=example["subject"],
                                                           correct=int(count), samples=args.samples)) + "\n")
        in_math500 = np.array([example["in_math500"] for example in examples])
        result = dict(model=model_path, name=os.path.basename(os.path.normpath(model_path)), num_problems=len(examples),
                      split=args.split, samples=args.samples, temperature=args.temperature,
                      accuracy=float(correct.mean()),
                      standard_error=float(correct.std() / np.sqrt(len(correct))),   # over problems
                      math500_accuracy=float(correct[in_math500].mean()) if in_math500.any() else None,
                      by_level={f"L{level}": float(correct[[example["level"] == level for example in examples]].mean())
                                for level in sorted({example["level"] for example in examples})},
                      by_subject={subject: float(correct[[example["subject"] == subject for example in examples]].mean())
                                  for subject in sorted({example["subject"] for example in examples})},
                      dtype=dtype, seconds=round(time.time() - start_time))
        print(json.dumps(result))
        with open(args.out, "a") as out_file:
            out_file.write(json.dumps(result) + "\n")
        del llm
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
