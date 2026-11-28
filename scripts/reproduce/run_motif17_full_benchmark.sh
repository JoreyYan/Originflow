#!/usr/bin/env bash
# Task-by-task Full 17-Motif Scaffolding Benchmark Re-run (100 samples/task)
# + Motif-Fixed ProteinMPNN (8 seqs) + ESMFold v1 + Kabsch Motif RMSD & Full-Scaffold scTM/scRMSD.
#
# Runs one motif task at a time (generate -> MPNN+ESMFold -> incremental summary),
# so every completed task is safely checkpointed and immediately available.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GEN_PY="${GEN_PY:-/home/junyu/mambaforge/bin/python}"
EVAL_PY="${EVAL_PY:-/home/junyu/mambaforge/envs/esmfold/bin/python}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/output/motif17_full_rerun}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
NUM_SEQS="${NUM_SEQS:-8}"
NUM_STEPS="${NUM_STEPS:-500}"

GEN_DIR="$OUT_BASE/gen"
EVAL_ROOT="$OUT_BASE/eval_esmfold"
TMP_CSV_DIR="$OUT_BASE/task_csvs"
MOTIF_RUN_DIR="$GEN_DIR/motif/motif17_rerun"
mkdir -p "$GEN_DIR" "$EVAL_ROOT" "$TMP_CSV_DIR"

HEADER="$(head -n 1 examples/motif_17_unique.csv)"

# Process tasks ordered by fastest/most informative first (including non-overlapping 1BCF, 5WN9, 1QJG, 5TRV)
tail -n +2 examples/motif_17_unique.csv | while IFS= read -r LINE; do
  [ -z "$LINE" ] && continue
  TASK_NAME="$(echo "$LINE" | cut -d',' -f1)"
  DOMAIN="$(echo "$TASK_NAME" | tr '[:upper:]' '[:lower:]')"
  CASE_DIR="$MOTIF_RUN_DIR/${DOMAIN}__motif_scaffolding"
  OUT_EVAL="$EVAL_ROOT/$DOMAIN"

  if [ -f "$OUT_EVAL/info.csv" ]; then
    echo "=== [SKIP] $TASK_NAME already generated & evaluated ==="
    continue
  fi

  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] Motif task: $TASK_NAME (n=$NUM_SAMPLES, steps=$NUM_STEPS)"
  echo "============================================================"

  TASK_CSV="$TMP_CSV_DIR/${DOMAIN}.csv"
  printf '%s\n%s\n' "$HEADER" "$LINE" > "$TASK_CSV"

  N_EXISTING=0
  if [ -d "$CASE_DIR" ]; then
    N_EXISTING=$(find "$CASE_DIR" -maxdepth 1 -name "${DOMAIN}_motif_*.pdb" 2>/dev/null | wc -l)
  fi
  if [ "$N_EXISTING" -lt "$NUM_SAMPLES" ]; then
    for ATTEMPT in 1 2 3; do
      if OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$GEN_PY" experiments/Originflow_Motif.py \
        inference.seed=42 \
        inference.name="motif17_rerun" \
        inference.csv_path="$TASK_CSV" \
        inference.pkl_folder_path="../examples/rf_pdb_pkl/" \
        inference.interpolant.sampling.num_timesteps="$NUM_STEPS" \
        inference.samples.samples_per_length="$NUM_SAMPLES" \
        inference.output_dir="$GEN_DIR"; then
        break
      fi
      echo "[WARN] Motif gen failed on attempt $ATTEMPT for $TASK_NAME, retrying..."
      sleep 5
    done
  else
    echo "  Generation already complete ($N_EXISTING PDBs in $CASE_DIR)."
  fi

  echo "[$(date '+%H:%M:%S')] Evaluating $TASK_NAME (motif-fixed ProteinMPNN n=$NUM_SEQS + ESMFold v1)..."
  for ATTEMPT in 1 2 3; do
    rm -rf "$OUT_EVAL"
    mkdir -p "$OUT_EVAL"
    if OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$EVAL_PY" evaluations/pipeline/evaluate_pdb.py \
      --input_dir "$CASE_DIR" \
      --output_dir "$OUT_EVAL" \
      --num_samples "$NUM_SEQS" \
      --mode motif; then
      break
    fi
    echo "[WARN] Motif eval failed on attempt $ATTEMPT for $TASK_NAME, retrying..."
    sleep 5
  done
  test -f "$OUT_EVAL/info.csv"

  # Update incremental summary table after each completed task
  "$GEN_PY" scripts/reproduce/analyze_motif17_full.py \
    --motif_run_dir "$MOTIF_RUN_DIR" \
    --eval_root "$EVAL_ROOT"
done

echo "[$(date '+%H:%M:%S')] ALL 17-MOTIF TASKS COMPLETE!"
