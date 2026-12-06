#!/bin/bash
# Run several configs and seeds at the same time on one GPU (the model is small; the GPU is shared).
#   ./run_many.sh "0 1 2" sampling uniform combined                  # 3 seeds x 3 configs = 9 runs in parallel
#   MAX_PARALLEL=8 ./run_many.sh "1 2" sampling online_greedy_abs    # queue: at most 8 runs on this machine at once
# Each run writes runs/<config>_s<seed>/{config.json,log.jsonl,stdout.txt}. Extra train.py flags can go
# in the TRAIN_ARGS environment variable, e.g. TRAIN_ARGS="--amp false". Turn wandb off with
# --wandb_project "" when calling train.py directly.
# One run nearly saturates an RTX 8000; running more at once adds only ~30% total throughput, so
# MAX_PARALLEL mostly decides which runs finish first.
cd "$(dirname "$0")"
# wandb key: `wandb login` (~/.netrc), or WANDB_API_KEY from ../.env as in ../run_job.sh
if [ -f ../.env ]; then set -a; source ../.env; set +a; fi
max_parallel=${MAX_PARALLEL:-1000}
seeds=$1; shift
for seed in $seeds; do
    for name in "$@"; do
        # Counts every run on this machine, including ones started by another run_many.sh.
        while [ "$(pgrep -u "$USER" -fc '^uv run python train.py')" -ge "$max_parallel" ]; do sleep 10; done
        mkdir -p "runs/${name}_s${seed}"
        PYTHONUNBUFFERED=1 uv run python train.py --config "configs/${name}.json" --seed "$seed" $TRAIN_ARGS \
            > "runs/${name}_s${seed}/stdout.txt" 2>&1 &
        sleep 2   # let the run's process appear before counting again
    done
done
wait
