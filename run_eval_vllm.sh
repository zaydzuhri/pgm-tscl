#!/bin/bash
# Evaluate saved models on the full MATH test set with vLLM (see eval_vllm.py), one model per process
# (a fresh process frees the GPU memory vLLM holds).
#   sbatch run_eval_vllm.sh results/eval.jsonl $SCRATCH/pgm-tscl/models/sft_s0 $SCRATCH/pgm-tscl/models/tscl_online_s0
# Extra flags for eval_vllm.py go in EVAL_ARGS, e.g. EVAL_ARGS="--limit 200".
#SBATCH --job-name=eval-vllm
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|lovelace
#SBATCH --time=03:00:00

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HOME="${HF_HOME:-$SCRATCH/cache/huggingface}"
export PYTHONUNBUFFERED=1
out=$1; shift
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for model in "$@"; do
    echo "=== $model"
    for attempt in 1 2 3 4 5; do   # retries: see run_grpo.sh
        $SCRATCH/venvs/vllm_trl/bin/python eval_vllm.py --models "$model" --out "$out" $EVAL_ARGS && break
        echo "evaluation attempt $attempt failed"; sleep 30
    done
done
