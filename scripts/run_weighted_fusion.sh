#!/usr/bin/env bash
# Train the weighted-fusion distillation runs, then commit and push their results.
#
# The main grid fuses the teachers' logits with equal weights, zF = (1/n) sum_i z_i. This trains the same
# distillations under two other weightings (section 9 of kd/KD_MultiTeacher_Distillation.ipynb):
#
#   val_f1      w_i proportional to each teacher's macro F1 on the validation subset, fixed for the run
#   confidence  w_i(x) = softmax over teachers of -CE(y, z_i(x)), recomputed for every training image
#
# Nothing is derived from the test subset. Everything already in kd/results_v2 - the teachers, the 36
# equal-weight runs, the sweep - is loaded from disk, not retrained.
#
#   bash scripts/run_weighted_fusion.sh                                # both modes, EfficientNetB0,
#                                                                      # the 7 multi-teacher configurations
#   bash scripts/run_weighted_fusion.sh all                            # every combination of the four
#                                                                      # teachers, all three students
#   OSTEO_FUSION_CONFIGS=ENB5+D201 bash scripts/run_weighted_fusion.sh # just the deployed pair
#   OSTEO_FUSION_MODES=val_f1 bash scripts/run_weighted_fusion.sh      # one weighting
#   bash scripts/run_weighted_fusion.sh all nopush                     # leave the commit to you
#
# 'all' first trains, with equal weights, the four combinations sets A and B never contained
# (R50+D201, ENB5+R50+D201, IRV2+R50+D201 and all four teachers) for every student, then runs both
# weightings on all 11 combinations with two or more teachers for every student: 12 + 66 runs, less any
# already finished. At ~55 minutes a run on one RTX 4090 that is roughly three days; with
# OSTEO_FUSION_MODES=val_f1 it is about 40 hours. Resumable: a run is finished once its metrics.json
# exists, so starting the script again continues from the first unfinished run.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${OSTEO_VENV:-/mnt/d/FA011/tf_gpu_env}"
RESULTS_NAME="${OSTEO_RESULTS_NAME:-results_v2}"
LOGS="$REPO/_rerun_logs"
PUSH=1
ALL=0
for arg in "$@"; do
  case "$arg" in
    nopush) PUSH=0 ;;
    all) ALL=1 ;;
    *) echo "unknown argument: $arg (expected: all, nopush)" >&2; exit 1 ;;
  esac
done
if [ "$ALL" = 1 ]; then
  export OSTEO_ALL_COMBOS=1
  export OSTEO_FUSION_STUDENTS="${OSTEO_FUSION_STUDENTS:-MobileNetV2,EfficientNetB0,EfficientNetB2}"
fi

export OSTEO_DATA_DIR="${OSTEO_SPLIT_DIR:-$REPO/SplittedDatasetV2}"
export OSTEO_OUTPUT_DIR="$RESULTS_NAME"
export OSTEO_TUNING_DIR="$REPO/tuning/$RESULTS_NAME"
export OSTEO_JIT="${OSTEO_JIT:-auto}"     # OSTEO_JIT=0 if the cuDNN autotuner segfaults again
export OSTEO_RUN_FUSION=1
export OSTEO_FUSION_MODES="${OSTEO_FUSION_MODES:-val_f1,confidence}"
export OSTEO_FUSION_STUDENTS="${OSTEO_FUSION_STUDENTS:-EfficientNetB0}"
# OSTEO_FUSION_CONFIGS passes through when set; unset means every configuration with two or more teachers
# The temperature sweep is already done for the deployed pair. If a newly added combination came out on
# top, the notebook would sweep around it too (8 more runs); that is off unless asked for.
export OSTEO_RUN_SWEEP="${OSTEO_RUN_SWEEP:-0}"

mkdir -p "$LOGS"
say() { printf '\n\033[1m== %s\033[0m  %s\n' "$1" "$(date '+%H:%M:%S')"; }

# ── preflight ───────────────────────────────────────────────────────────────
say "preflight"
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  echo "environment : $VENV"
else
  echo "WARNING: $VENV not found, using whatever python is on PATH" >&2
fi
python -c "import tensorflow as tf; print('tensorflow  :', tf.__version__); \
print('gpus        :', tf.config.list_physical_devices('GPU'))" || {
  echo "TensorFlow is not importable in this environment" >&2; exit 1; }
python -c "import jupyter_core" 2>/dev/null || { echo "jupyter is missing: pip install jupyter" >&2; exit 1; }
[ -d "$OSTEO_DATA_DIR/train" ] || { echo "no dataset at $OSTEO_DATA_DIR" >&2; exit 1; }
for teacher in Custom-ENB5 InceptionResNetV2 ResNet50 DenseNet201; do
  [ -f "$REPO/kd/$RESULTS_NAME/teachers/$teacher/teacher.keras" ] || {
    echo "missing kd/$RESULTS_NAME/teachers/$teacher/teacher.keras" >&2
    echo "the distillation stage has to have run first: ./scripts/rerun_reported.sh kd" >&2
    exit 1; }
done
echo "data        : $OSTEO_DATA_DIR"
echo "results     : kd/$RESULTS_NAME/_fusion"
echo "modes       : $OSTEO_FUSION_MODES"
echo "students    : $OSTEO_FUSION_STUDENTS"
echo "combinations: $([ "${OSTEO_ALL_COMBOS:-0}" = 1 ] && echo 'all 15 of the four teachers' || echo 'subsets of sets A and B')"
echo "configs     : ${OSTEO_FUSION_CONFIGS:-every configuration with two or more teachers}"

# ── the runs ────────────────────────────────────────────────────────────────
say "weighted fusion"
if ! ( cd "$REPO/kd" && jupyter nbconvert --to notebook --execute \
         --ExecutePreprocessor.kernel_name=python3 \
         --ExecutePreprocessor.timeout=-1 \
         --output-dir "$LOGS" --output executed_weighted_fusion.ipynb \
         KD_MultiTeacher_Distillation.ipynb ) 2>&1 | tee "$LOGS/weighted_fusion.log"; then
  echo "the notebook stopped with an error - see $LOGS/weighted_fusion.log" >&2
  echo "finished runs are kept; run this script again to continue" >&2
  exit 1
fi

SUMMARY="$REPO/kd/$RESULTS_NAME/_fusion/summary.csv"
if [ -f "$SUMMARY" ]; then
  say "summary"
  python - "$SUMMARY" <<'PY'
import sys
import pandas as pd
t = pd.read_csv(sys.argv[1])
cols = [c for c in t.columns if c in ("student", "config", "equal_f1", "val_f1_f1", "confidence_f1",
                                      "val_f1_gain_points", "confidence_gain_points")]
print(t[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
PY
fi

# ── commit and push ─────────────────────────────────────────────────────────
if [ "$PUSH" = 1 ]; then
  say "committing and pushing"
  cd "$REPO"
  # the weighted runs, any new equal-weight runs, the regenerated summaries and the teachers' validation
  # scores; model weights stay out through .gitignore
  git add -A "kd/$RESULTS_NAME"
  if git diff --cached --quiet; then
    echo "nothing to commit"
  else
    git commit -q -F - <<'MSG'
Weighted-fusion distillation results

The same distillations as the main grid, with the teachers' logits weighted by
each teacher's validation macro F1 (val_f1) and by a per-image, label-aware
confidence (confidence) instead of equally, together with any equal-weight runs
of teacher combinations added to the grid. kd/results_v2/_fusion/summary.csv
sets every weighted run beside its equal-weight counterpart.
MSG
    git push origin HEAD
    echo "pushed: $(git log --oneline -1)"
  fi
fi

say "done"
echo "log: $LOGS/weighted_fusion.log"
