#!/bin/bash
# Train one config, then evaluate the saved model on the full MATH test set with vLLM (eval_vllm.py).
#   sbatch -J kalman_full_loss_s0 run_train_eval.sh configs/pgm/kalman_full_loss.json 0 [extra train.py flags]
# The run goes to runs/pgm/<config name>_s<seed>, the model to $SCRATCH/pgm-tscl/models/<config name>_s<seed>,
# and the evaluation result is appended to results/pgm_eval.jsonl.
#SBATCH --job-name=pgm-tscl
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --partition=long
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=ampere|lovelace
#SBATCH --time=06:00:00

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HOME="${HF_HOME:-$SCRATCH/cache/huggingface}"
if [ -f .env ]; then set -a; source .env; set +a; fi
export PYTHONUNBUFFERED=1

config=$1; seed=$2; shift 2
name="$(basename "$config" .json)_s$seed"
echo "job $SLURM_JOB_ID on $(hostname), $(date): $config seed $seed $*"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# Micro-batches of at most 32 examples x 2048 tokens fit on 80GB GPUs, and of at most 8 on 40-48GB GPUs.
# The batch size is read from the config (default 32), or from a --batch_size flag if one is given.
memory=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
batch_size=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('batch_size', 32))" "$config")
extra=("$@"); for i in "${!extra[@]}"; do [ "${extra[$i]}" = --batch_size ] && batch_size=${extra[$((i + 1))]}; done
max_micro_batch=32; [ "$memory" -lt 70000 ] && max_micro_batch=8
accumulation=$(( (batch_size + max_micro_batch - 1) / max_micro_batch ))
# Preempted jobs are requeued with the same arguments: train.py resumes from its checkpoint, and a run that
# already finished is not trained again.
# Up to 5 attempts, in case a start fails for a passing reason (a retry resumes from the checkpoint). The venv
# must not hard-link its files to uv's cache: on the BeeGFS scratch filesystem, reading hard-linked files often
# fails with "No such file or directory" (install with UV_LINK_MODE=copy).
for attempt in 1 2 3 4 5; do
    [ -f "runs/pgm/$name/finished" ] && break
    uv run train.py --config "$config" --seed "$seed" --out_dir "runs/pgm/$name" --grad_accum_steps $accumulation "$@"
    [ -f "runs/pgm/$name/finished" ] || { echo "training attempt $attempt failed"; sleep 30; }
done
[ -f "runs/pgm/$name/finished" ] || exit 1
# Runs on other datasets (e.g. addition) are evaluated inside train.py, not on MATH.
[ "${SKIP_MATH_EVAL:-0}" = 1 ] && exit 0
for attempt in 1 2 3 4 5; do
    $SCRATCH/venvs/vllm_trl/bin/python eval_vllm.py --models "$SCRATCH/pgm-tscl/models/$name" --out results/pgm_eval.jsonl && break
    echo "evaluation attempt $attempt failed"; sleep 30
done
