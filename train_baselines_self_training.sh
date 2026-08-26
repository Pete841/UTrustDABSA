#!/bin/bash
# Follow-up sweep: self-training for the 2 baselines (SemEval-2014,
# UEHmultitask), swept across the same 3 backbones (PhoBERT/ViSoBERT/
# BamiBERT) as train.sh. UTrustDABSA already has self-training from the
# first sweep -- not re-run here. llm-zeroshot is unaffected -- not here
# either.
#
# Why a SEPARATE script instead of editing train.sh: train.sh is the exact
# command sequence that already produced the completed first sweep's
# results (outputs_from_server/) -- it must stay an unmodified
# reproducibility artifact of that run. This script is the fairness
# follow-up: self-training was originally UTrustDABSA-only by design
# (models/cli_args.py's add_self_training_args docstring, before this
# change), extended to both baselines after a deliberate decision that
# comparing 3 architectures needs the same semi-supervised axis for all 3,
# not just the proposed method -- see models/README.md's "Khác biệt có chủ
# đích so với s5.tex" section for the full rationale and algorithm summary.
#
# Same --max-length/--batch-size table as train.sh (unchanged rationale:
# PhoBERT hard-capped at 256 by its own architecture; ViSoBERT/BamiBERT use
# 512/batch=32 to keep VRAM comparable under bf16 autocast). Same
# self-training hyperparameters as UTrustDABSA's loop in train.sh
# (--self-training-rounds/--self-training-patience default to 15/2,
# --tau-thresh 0.5, --mc-dropout-passes 5, --uncertainty-thresh 0.1) --
# matching them exactly is the whole point of "cùng đặt lên một bàn cân".
#
# New checkpoint/output/log paths (semeval_st_*/uehmt_st_*), distinct from
# the first sweep's semeval_*/uehmt_* -- avoids clobbering the completed
# run's artifacts, and sidesteps metrics_ate.csv/metrics_classifier.csv/
# metrics.csv's append_metrics_row header-write-once footgun (the first
# sweep's CSVs don't have the new "round" column self-training adds; a
# fresh checkpoint-dir means a fresh CSV with the right header from row 1).
#
# train-classifier --self-training requires train-ate to have already
# produced ate.pt in the SAME --checkpoint-dir (classifier self-training
# uses the fully-trained ATE model as a fixed span source for unlabeled
# rows, since ClassifierDataset always needs a span and unlabeled rows have
# no gold one) -- this script always runs train-ate before train-classifier
# per backbone, satisfying that dependency by construction.
#
# Usage:
#   bash src/train_baselines_self_training.sh              # all 3 backbones, in order
#   bash src/train_baselines_self_training.sh phobert       # just one backbone
#
# Override PY/ROOT for a non-default python/working dir, e.g. on the rented server:
#   PY=/venv/py13/bin/python3 ROOT=/workspace/ueh_absa/src bash src/train_baselines_self_training.sh
#
# Known quirk (same as train.sh): on the rented GPU an `evaluate` step has
# transiently crashed after sustained GPU load with a CUDA
# "vectorized_gather_kernel index out of bounds" / "device-side assert
# triggered" assertion. If it recurs, re-run the same `evaluate` command by
# hand -- no code change needed, checkpoint is unaffected.
set -uo pipefail

PY="${PY:-python3}"
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
cd "$ROOT"
mkdir -p logs outputs checkpoints

log() { echo "[$(date +%H:%M:%S)] $*"; }

# run_backbone <name> <hf_model_id> <max_length> <batch_size> <epochs>
run_backbone() {
  local NAME="$1" MODEL_ID="$2" MAXLEN="$3" BATCH="$4" EPOCHS="${5:-3}"
  local ST_FLAGS=(--self-training --self-training-epochs "$EPOCHS" --tau-thresh 0.5 --mc-dropout-passes 5 --uncertainty-thresh 0.1)

  log "=== Backbone: $NAME ($MODEL_ID) max_length=$MAXLEN batch_size=$BATCH epochs=$EPOCHS (self-training baselines) ==="

  log "-- SemEval-2014: train-ate (self-training) --"
  $PY main.py cold_start baseline semeval train-ate --model-name "$MODEL_ID" \
    --max-length "$MAXLEN" --batch-size "$BATCH" --epochs "$EPOCHS" --epoch-patience 2 \
    "${ST_FLAGS[@]}" \
    --checkpoint-dir "checkpoints/semeval_st_${NAME}" \
    > "logs/semeval_st_${NAME}_train.log" 2>&1
  log "-- SemEval-2014: train-classifier (self-training, needs ate.pt from the step above) --"
  $PY main.py cold_start baseline semeval train-classifier --model-name "$MODEL_ID" \
    --max-length "$MAXLEN" --batch-size "$BATCH" --epochs "$EPOCHS" --epoch-patience 2 \
    "${ST_FLAGS[@]}" \
    --checkpoint-dir "checkpoints/semeval_st_${NAME}" \
    >> "logs/semeval_st_${NAME}_train.log" 2>&1
  log "-- SemEval-2014: evaluate --"
  $PY main.py cold_start baseline semeval evaluate --max-length "$MAXLEN" --checkpoint-dir "checkpoints/semeval_st_${NAME}" \
    --output-dir "outputs/semeval_st_${NAME}" \
    >> "logs/semeval_st_${NAME}_train.log" 2>&1
  log "semeval_st_${NAME}: $(cat "outputs/semeval_st_${NAME}/evaluate.json" 2>/dev/null | tr -d '\n')"

  log "-- UEHmultitask: train (self-training) --"
  $PY main.py cold_start baseline ueh-multitask train --model-name "$MODEL_ID" \
    --max-length "$MAXLEN" --batch-size "$BATCH" --epochs "$EPOCHS" --epoch-patience 2 \
    "${ST_FLAGS[@]}" \
    --checkpoint-dir "checkpoints/uehmt_st_${NAME}" \
    > "logs/uehmt_st_${NAME}_train.log" 2>&1
  log "-- UEHmultitask: evaluate --"
  $PY main.py cold_start baseline ueh-multitask evaluate --max-length "$MAXLEN" --checkpoint-dir "checkpoints/uehmt_st_${NAME}" \
    --output-dir "outputs/uehmt_st_${NAME}" \
    >> "logs/uehmt_st_${NAME}_train.log" 2>&1
  log "uehmt_st_${NAME}: $(cat "outputs/uehmt_st_${NAME}/evaluate.json" 2>/dev/null | tr -d '\n')"

  log "=== Backbone $NAME complete (self-training baselines) ==="
}

BACKBONES=(
  "phobert vinai/phobert-base 256 64 10"
  "visobert uitnlp/visobert 512 32 10"
  "bamibert Qualcomm-AI-Research/BamiBERT 512 32 10"
)

TARGET="${1:-}"

for spec in "${BACKBONES[@]}"; do
  read -r NAME MODEL_ID MAXLEN BATCH EPOCHS <<< "$spec"
  if [ -z "$TARGET" ] || [ "$TARGET" = "$NAME" ]; then
    run_backbone "$NAME" "$MODEL_ID" "$MAXLEN" "$BATCH" "$EPOCHS"
  fi
done
