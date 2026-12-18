"""Data: loading datasets into difficulty buckets, tokenization, the bucket sampler, and answer checking.

A dataset loader returns a TaskData: training examples grouped into named buckets (the TSCL
"tasks"), a small held-out validation set per bucket (used only for the teacher's observations),
and a test set (used only for reporting). To add a dataset, write a loader and register it in DATASETS.
"""
import random
import re
from dataclasses import dataclass

import numpy as np
import torch
from datasets import load_dataset

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


@dataclass
class TaskData:
    names: list   # bucket names, length N
    train: list   # N lists of examples
    val: list     # N lists of examples, disjoint from train
    test: list    # flat list of examples


def bucket_key(example, bucket_by):
    if bucket_by == "level":
        return f"L{example['level']}"
    if bucket_by == "subject":
        return example["subject"]
    if bucket_by == "level_subject":
        return f"{example['subject']}/L{example['level']}"
    if bucket_by == "none":
        return "all"
    raise ValueError(f"unknown bucket_by={bucket_by}")


def split_into_buckets(train_rows, test_rows, bucket_by, n_val, data_seed=0):
    groups = {}
    for row in train_rows:
        groups.setdefault(bucket_key(row, bucket_by), []).append(row)
    names = sorted(groups)
    random_generator = random.Random(data_seed)
    train, val = [], []
    for name in names:
        group = groups[name][:]
        random_generator.shuffle(group)
        if len(group) <= n_val:   # nothing left to train on for this task; the sampler would fail on it mid-run
            raise ValueError(f"bucket {name!r} has only {len(group)} problems, not more than n_val={n_val}")
        val.append(group[:n_val])
        train.append(group[n_val:])
    return TaskData(names, train, val, test_rows)


# ----------------------------------------------------------------------------- datasets
# DART-Math's `domain` names -> the subject names MATH-500 uses (so bucket_by="subject" matches the test set)
DART_SUBJECTS = {"Algebra": "Algebra", "Counting&Probability": "Counting & Probability", "Geometry": "Geometry",
                 "IntermediateAlgebra": "Intermediate Algebra", "NumberTheory": "Number Theory",
                 "Prealgebra": "Prealgebra", "Precalculus": "Precalculus"}


def boxed_solution(response):
    """Most DART-Math responses end with "The answer is: X" and have no \\boxed{}. Rewrite that ending as
    "The answer is $\\boxed{X}$." so every training solution ends the way the prompt asks, and the way answers
    are graded (last_boxed). If the response already boxed its answer, the ending is redundant (and often
    mangled LaTeX), so it is dropped instead. Returns None if the response has no final answer in either form."""
    index = response.rfind("The answer is:")
    if index >= 0:
        before = response[:index]
        if last_boxed(before) is not None:
            response = before.rstrip()
        else:
            answer = response[index + len("The answer is:"):].strip().rstrip(".").strip().strip("$").strip()  # "$140$." -> "140"
            answer = answer.removeprefix("\\[").removesuffix("\\]").strip().rstrip(".").strip()           # "\\[27.\\]" -> "27"
            answer = last_boxed(answer) or answer                                                       # "\\boxed{x}" -> "x"
            if before and not before[-1].isspace():   # some responses glue it on: "...solutions.The answer is: 301"
                before += " "
            response = before + f"The answer is $\\boxed{{{answer}}}$."
    return response if last_boxed(response) is not None else None


def load_math(bucket_by="level", n_val=32, data_seed=0, subject=None, mismatched_ratio=0.0, mismatched_buckets=1):
    """MATH problems bucketed by level and/or subject; MATH-500 as test set.

    Training solutions come from the DART-Math pool (hkust-nlp/dart-math-pool-math): ~1.6M correct solutions
    sampled from DeepSeekMath-7B-RL for the 7.5k MATH train problems, about 200 per problem. The val split is
    made per problem, so no solution of a val problem is ever trained on; each val problem keeps one of its
    solutions as the target for the validation loss.

    subject: if given (a MATH-500 subject name, e.g. "Number Theory"), keep only that subject's problems, for
    training, val and test alike.

    mismatched_ratio: if > 0, add one more bucket, "mismatched", of corrupted examples (label noise): training
    problems paired with the solution of a random other training problem, mismatched_ratio examples per clean
    training example (1.0 = as many as all clean buckets together). Its val examples are val problems paired with
    another val problem's solution. mismatched_buckets > 1 splits the corrupted examples into that many buckets
    ("mismatched1", "mismatched2", ...) of equal size, each with its own val examples."""
    pool = load_dataset("hkust-nlp/dart-math-pool-math", split="train")
    columns = {name: pool[name] for name in ("query_id", "query", "resp", "gt_ans", "query_metadata", "domain")}
    solutions_by_problem, problem_rows = {}, {}
    for query_id, problem, response, answer, metadata, domain in zip(*columns.values()):
        solution = boxed_solution(response)
        if solution is None or metadata is None or metadata["level"] is None:
            continue
        row = dict(problem=problem, solution=solution, answer=answer, level=metadata["level"], subject=DART_SUBJECTS[domain])
        solutions_by_problem.setdefault(query_id, []).append(row)
        problem_rows.setdefault(query_id, dict(row, query_id=query_id))   # one row per problem, for the split
    test_rows = [dict(problem=row["problem"], solution=row["solution"], answer=row["answer"],
                      level=int(row["level"]), subject=row["subject"])
                 for row in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    if subject is not None:   # keep only the selected subject (train, val and test)
        if subject not in DART_SUBJECTS.values():
            raise ValueError(f"unknown subject {subject!r}; available: {sorted(DART_SUBJECTS.values())}")
        problem_rows = {query_id: row for query_id, row in problem_rows.items() if row["subject"] == subject}
        test_rows = [row for row in test_rows if row["subject"] == subject]
    task_data = split_into_buckets(list(problem_rows.values()), test_rows, bucket_by, n_val, data_seed)
    # Replace each training problem by all of its solutions, shuffled (so the first examples of a bucket
    # are a random subset, which train.py uses for train accuracy).
    random_generator = random.Random(data_seed)
    for task_id, bucket in enumerate(task_data.train):
        task_data.train[task_id] = [row for problem in bucket for row in solutions_by_problem[problem["query_id"]]]
        random_generator.shuffle(task_data.train[task_id])
    if mismatched_ratio > 0:
        clean_rows = [row for bucket in task_data.train for row in bucket]
        size = int(round(mismatched_ratio * len(clean_rows)))
        problems = [clean_rows[random_generator.randrange(len(clean_rows))] for _ in range(size)]
        solutions = [clean_rows[random_generator.randrange(len(clean_rows))] for _ in range(size)]
        corrupted = [dict(problem, solution=solution["solution"], answer=solution["answer"])
                     for problem, solution in zip(problems, solutions)]
        clean_val_rows = [row for bucket in task_data.val for row in bucket]
        for bucket in range(mismatched_buckets):
            task_data.names.append("mismatched" if mismatched_buckets == 1 else f"mismatched{bucket + 1}")
            task_data.train.append(corrupted[bucket::mismatched_buckets])
            val_rows = clean_val_rows[:]
            random_generator.shuffle(val_rows)
            val_rows = val_rows[:n_val]
            task_data.val.append([dict(row, solution=val_rows[(k + 1) % len(val_rows)]["solution"],
                                       answer=val_rows[(k + 1) % len(val_rows)]["answer"]) for k, row in enumerate(val_rows)])
    return task_data


def load_addition(bucket_by="level", n_val=32, data_seed=0, subject=None, digits=(4, 8, 12, 16, 20, 24, 28, 32),
                  train_per_bucket=40000, test_per_bucket=250, operation="+"):
    """Long addition, the task of the TSCL paper, for an LLM: "What is a + b?" with a and b both n digits long,
    answered directly ($\\boxed{a + b}$, no reasoning). One bucket per n in `digits` (its "level" is n). The test
    set has test_per_bucket problems per n. operation="*" gives multiplication instead ("What is a * b?").
    For small n the same pair can appear in train and test; for n >= 3 this is rare."""
    assert operation in ("+", "*")
    random_generator = random.Random(data_seed)
    def example(n):
        a, b = (random_generator.randint(10 ** (n - 1), 10 ** n - 1) for _ in range(2))
        result = a + b if operation == "+" else a * b
        return dict(problem=f"What is {a} {operation} {b}?", solution=f"$\\boxed{{{result}}}$", answer=str(result), level=n,
                    subject="Addition" if operation == "+" else "Multiplication")
    names = [f"L{n}" for n in digits]
    train = [[example(n) for _ in range(train_per_bucket)] for n in digits]
    val = [[example(n) for _ in range(n_val)] for n in digits]
    test = [example(n) for n in digits for _ in range(test_per_bucket)]
    random_generator.shuffle(test)
    return TaskData(names, train, val, test)


DATASETS = {"math": load_math, "addition": load_addition}


def load_task_data(name, **kwargs) -> TaskData:
    return DATASETS[name](**kwargs)


# ----------------------------------------------------------------------------- tokenization
def format_prompt(problem):
    """Plain-text prompt for a base model; the model continues with the solution."""
    return f"Problem: {problem}{PROMPT_SUFFIX}\nSolution: "


def encode(tokenizer, example, max_len, bucket):
    """Prompt tokens are masked out of the loss (-100); only the solution is trained on."""
    prompt_ids = tokenizer(format_prompt(example["problem"]), add_special_tokens=False).input_ids
    solution_ids = tokenizer(example["solution"] + tokenizer.eos_token, add_special_tokens=False).input_ids
    return dict(input_ids=(prompt_ids + solution_ids)[:max_len],
                labels=([-100] * len(prompt_ids) + solution_ids)[:max_len],
                bucket=bucket)


def collate(examples, pad_token_id):
    """Right-pad a list of encoded examples into a batch of tensors.

    Shapes: B = len(examples), L = length of the longest example in the batch.
    Output: input_ids, labels, attention_mask: (B, L) long;  bucket: (B,) long (task id of each example)
    """
    max_length = max(len(example["input_ids"]) for example in examples)                   # L
    input_ids = torch.full((len(examples), max_length), pad_token_id, dtype=torch.long)  # (B, L)
    labels = torch.full((len(examples), max_length), -100, dtype=torch.long)             # (B, L)
    attention_mask = torch.zeros((len(examples), max_length), dtype=torch.long)          # (B, L)
    for row, example in enumerate(examples):
        length = len(example["input_ids"])
        input_ids[row, :length] = torch.tensor(example["input_ids"])
        labels[row, :length] = torch.tensor(example["labels"])
        attention_mask[row, :length] = 1
    return dict(input_ids=input_ids, labels=labels, attention_mask=attention_mask,
                bucket=torch.tensor([example["bucket"] for example in examples]))


class BucketSampler:
    """Draws training examples given the teacher's distribution over buckets.

    Each bucket is its own shuffled queue (sampling without replacement, reshuffled when it runs
    out), so with the `proportional` teacher this matches ordinary shuffled finetuning.
    `encode(example, bucket)`, if given, is applied to each example when it is drawn (so a large
    dataset doesn't have to be tokenized up front).
    """

    def __init__(self, buckets, seed=0, encode=None):
        self.buckets = buckets
        self.encode = encode
        self.random_generator = np.random.default_rng(seed)
        self.queues = [[] for _ in buckets]
        self.drawn = np.zeros(len(buckets), dtype=np.int64)    # total draws per bucket
        self.seen = [set() for _ in buckets]                   # unique examples seen per bucket
        self.refills = np.zeros(len(buckets), dtype=np.int64)  # times each bucket ran out and started repeating

    def _next_example(self, bucket):
        if not self.queues[bucket]:  # queue empty: fill it with a fresh shuffled ordering of the bucket
            if self.seen[bucket]:    # not the first fill, so every example has been used once: repetition starts
                self.refills[bucket] += 1
            self.queues[bucket] = self.random_generator.permutation(len(self.buckets[bucket])).tolist()
        index = self.queues[bucket].pop()
        self.seen[bucket].add(index)
        example = self.buckets[bucket][index]
        return self.encode(example, bucket) if self.encode else example

    def sample(self, probs, batch_size):
        """Choose a bucket for each example according to `probs`, then take examples from those buckets."""
        probs = np.asarray(probs, dtype=np.float64)                                  # (N,)
        counts = self.random_generator.multinomial(batch_size, probs / probs.sum())  # (N,) examples per bucket, sums to batch_size
        batch = [self._next_example(bucket) for bucket, count in enumerate(counts) for _ in range(count)]
        self.random_generator.shuffle(batch)
        self.drawn += counts
        return batch


# ----------------------------------------------------------------------------- answer checking
def last_boxed(text):
    """Return the contents of the last \\boxed{...} (or \\fbox{...}) in text, or None."""
    box_start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if box_start < 0:
        return None
    open_brace = text.find("{", box_start)
    if open_brace < 0:
        return None
    depth = 0
    for position in range(open_brace, len(text)):
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        if depth == 0:
            return text[open_brace + 1:position]
    return None


def _normalize_answer(answer):
    for old, new in [("\\left", ""), ("\\right", ""), ("\\!", ""), ("\\,", ""), ("\\;", ""),
                     ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", ""),
                     ("\\$", ""), ("$", ""), ("\\%", ""), ("%", "")]:
        answer = answer.replace(old, new)
    answer = re.sub(r"\\(?:text|mbox|mathrm)\{(.*?)\}", r"\1", answer)
    answer = answer.replace(" ", "").rstrip(".")
    return re.sub(r"^[a-zA-Z]=", "", answer)


def is_correct(completion, gold_answer):
    """Exact match after normalization, falling back to math_verify's symbolic equivalence check."""
    predicted_answer = last_boxed(completion)
    if predicted_answer is None:
        return False
    if _normalize_answer(predicted_answer) == _normalize_answer(gold_answer):
        return True
    try:
        from math_verify import parse, verify
        return bool(verify(parse("\\boxed{" + gold_answer + "}"), parse("\\boxed{" + predicted_answer + "}")))
    except Exception:
        return False
