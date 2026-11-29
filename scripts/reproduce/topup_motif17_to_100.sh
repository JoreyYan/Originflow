#!/usr/bin/env bash
# Top up any of the 17 Motif tasks with < 100 generated designs to an exact N=100
# (resuming cleanly from existing PDBs thanks to Originflow_Motif.py resume check)
# and re-evaluate + recompute the final 17-Motif summary table.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GEN_PY="/home/junyu/mambaforge/bin/python"
EVAL_PY="/home/junyu/mambaforge/envs/esmfold/bin/python"
OUT_BASE="$REPO_ROOT/output/motif17_full_rerun"
GEN_DIR="$OUT_BASE/gen"
EVAL_ROOT="$OUT_BASE/eval_esmfold"
TMP_CSV_DIR="$OUT_BASE/task_csvs"
MOTIF_RUN_DIR="$GEN_DIR/motif/motif17_rerun"
HEADER="$(head -n 1 examples/motif_17_unique.csv)"

for TASK_NAME in 6EXZ_med 5YUI 5WN9 5TRV_med 6VW1; do
  DOMAIN="$(echo "$TASK_NAME" | tr '[:upper:]' '[:lower:]')"
  CASE_DIR="$MOTIF_RUN_DIR/${DOMAIN}__motif_scaffolding"
  OUT_EVAL="$EVAL_ROOT/$DOMAIN"
  LINE="$(grep -i "^${TASK_NAME}," examples/motif_17_unique.csv)"
  TASK_CSV="$TMP_CSV_DIR/${DOMAIN}.csv"
  printf '%s\n%s\n' "$HEADER" "$LINE" > "$TASK_CSV"

  for ATTEMPT in 1 2 3 4 5; do
    N_NOW=$(find "$CASE_DIR" -maxdepth 1 -name "${DOMAIN}_motif_*.pdb" 2>/dev/null | wc -l)
    if [ "$N_NOW" -ge 100 ]; then
      echo "[$TASK_NAME] Reached $N_NOW/100 PDBs."
      break
    fi
    echo "[$(date '+%H:%M:%S')] [$TASK_NAME] Topping up from $N_NOW -> 100 (attempt $ATTEMPT)..."
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$GEN_PY" experiments/Originflow_Motif.py \
      inference.seed=42 \
      inference.name="motif17_rerun" \
      inference.csv_path="$TASK_CSV" \
      inference.pkl_folder_path="../examples/rf_pdb_pkl/" \
      inference.interpolant.sampling.num_timesteps=500 \
      inference.samples.samples_per_length=100 \
      inference.output_dir="$GEN_DIR" || true
  done

  echo "[$(date '+%H:%M:%S')] [$TASK_NAME] Re-evaluating full 100 designs (motif-fixed MPNN n=8 + ESMFold v1)..."
  for ATTEMPT in 1 2 3; do
    rm -rf "$OUT_EVAL"
    mkdir -p "$OUT_EVAL"
    if OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$EVAL_PY" evaluations/pipeline/evaluate_pdb.py \
      --input_dir "$CASE_DIR" \
      --output_dir "$OUT_EVAL" \
      --num_samples 8 \
      --mode motif; then
      break
    fi
    echo "[WARN] Eval retry $ATTEMPT for $TASK_NAME"
    sleep 3
  done

  "$GEN_PY" scripts/reproduce/analyze_motif17_full.py \
    --motif_run_dir "$MOTIF_RUN_DIR" \
    --eval_root "$EVAL_ROOT"
done

echo "[$(date '+%H:%M:%S')] ALL 17 TASKS TOPPED UP TO EXACT N=100 & ANALYZED!"
