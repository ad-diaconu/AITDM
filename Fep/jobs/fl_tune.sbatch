#!/usr/bin/env bash
#SBATCH --job-name=aitdm-fl_tune
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=01:30:00
# ---------------------------------------------------------------------------
# Hyperparameter tuning for Stage 2 strategies: like fl_array, one array task = one line of a
# run list, but only fold 0 (seeds 1, 2, 3), written to outputs/wisdm_fl_tune/ so the tuning
# variants never mix with the reported runs in outputs/wisdm_fl/. The value is then chosen on
# fold 0's VALIDATION users with experiments/summarize_tuning.py (test users decide nothing).
#
#   bash Fep/submit.sh --array=0-37%2 fl_tune experiments/runs/e8_tune.txt
#
# Finished (fold, seed) runs are skipped, so failed tasks can simply be resubmitted.
# ---------------------------------------------------------------------------
source Fep/jobs/_job_common.sh run_seeds.py "$@"

JOBS_FILE=${1:?usage: bash Fep/submit.sh --array=... fl_tune <run list>}
TASK=${SLURM_ARRAY_TASK_ID:-0}
ARGS=$(grep -v -E '^\s*(#|$)' "$JOBS_FILE" | sed -n "$((TASK + 1))p")
[ -n "$ARGS" ] || { echo "no line $TASK in $JOBS_FILE" >&2; exit 1; }
# a line is parsed like a shell command line, so quoted --config "k='v' ..." values work
eval "ARGV=($ARGS)"
echo "    args: $ARGS | GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader || true

"${PY[@]}" -u experiments/run_seeds.py "${ARGV[@]}" --out outputs/wisdm_fl_tune \
    --folds 0 --seeds 1 2 3 --gpus 1 --cpus "${SLURM_CPUS_PER_TASK:-10}"
echo "=== done $(date)"
