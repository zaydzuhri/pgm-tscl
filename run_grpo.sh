#!/bin/bash
# GRPO run (train_grpo.py) followed by the full MATH test evaluation of the final model (eval_vllm.py).
#   sbatch -J grpo_uniform_s0 run_grpo.sh configs/grpo/uniform.json 0 [extra train_grpo.py flags]
# Run in runs/grpo/<config name>_s<seed>, model in $SCRATCH/pgm-tscl/models/grpo_<config name>_s<seed>, evaluation
# appended to results/grpo_eval.jsonl. Runs on A100s (40 or 80 GB), about 1.4x faster than L40S for this workload; to
# also allow L40S, submit with --constraint="ampere|lovelace".
#SBATCH --job-name=grpo
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=40gb|80gb
#SBATCH --time=10:00:00

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HOME="${HF_HOME:-$SCRATCH/cache/huggingface}"
if [ -f .env ]; then set -a; source .env; set +a; fi
export PYTHONUNBUFFERED=1
# vLLM's colocated mode opens a torch.distributed port; a port per job avoids clashes between jobs on one node.
export MASTER_ADDR=127.0.0.1 MASTER_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 40000))
config=$1; seed=$2; shift 2
name="$(basename "$config" .json)_s$seed"
echo "job $SLURM_JOB_ID on $(hostname), $(date): $config seed $seed $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Preempted jobs are requeued with the same arguments: train_grpo.py resumes from its checkpoint, and a run
# that already finished is not trained again.
# Up to 5 attempts, in case a start fails for a passing reason (a retry resumes from the checkpoint). The venv
# must not hard-link its files to uv's cache: on the BeeGFS scratch filesystem, reading hard-linked files often
# fails with "No such file or directory" (install with UV_LINK_MODE=copy).
for attempt in 1 2 3 4 5; do
    [ -f "runs/grpo/$name/finished" ] && break
    $SCRATCH/venvs/vllm_trl/bin/python train_grpo.py --config "$config" --seed "$seed" --out_dir "runs/grpo/$name" "$@"
    [ -f "runs/grpo/$name/finished" ] || { echo "training attempt $attempt failed"; sleep 30; }
done
[ -f "runs/grpo/$name/finished" ] || exit 1
# The final model, then the snapshots saved during training (with --snapshot_every), one process per model.
for model in "$SCRATCH/pgm-tscl/models/grpo_$name" $(ls -d "$SCRATCH/pgm-tscl/models/grpo_${name}_step"* 2>/dev/null | sort -V); do
    for attempt in 1 2 3 4 5; do
        $SCRATCH/venvs/vllm_trl/bin/python eval_vllm.py --models "$model" --out results/grpo_eval.jsonl && break
        echo "evaluation attempt $attempt failed"; sleep 30
    done
done
