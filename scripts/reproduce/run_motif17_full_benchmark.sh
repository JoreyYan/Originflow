#!/usr/bin/env bash
# Full 17-Motif Scaffolding Benchmark Re-run (100 samples/task) + Motif-Fixed ProteinMPNN + ESMFold v1.
# Addresses Reviewer 1 Major Comment #2:
#   Computes BOTH motif RMSD (<1.0 A) AND full-scaffold self-consistency (scTM, scRMSD, pLDDT, pAE)
#   across all 17 benchmark motifs (1,700 designs total).
#
# Run AFTER run_sampler_ablation_2x2.sh finishes to avoid RTX 4090 VRAM contention.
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
mkdir -p "$GEN_DIR" "$EVAL_ROOT"

echo "============================================================"
echo "[$(date '+%H:%M:%S')] Step 1: Generating 17-Motif scaffolds (n=$NUM_SAMPLES/task, steps=$NUM_STEPS)"
echo "============================================================"
if [ ! -f "$OUT_BASE/gen_done.flag" ]; then
  "$GEN_PY" experiments/Originflow_Motif.py \
    inference.seed=42 \
    inference.name="motif17_rerun" \
    inference.csv_path="../examples/motif_17_unique.csv" \
    inference.pkl_folder_path="../examples/rf_pdb_pkl/" \
    inference.interpolant.sampling.num_timesteps="$NUM_STEPS" \
    inference.samples.samples_per_length="$NUM_SAMPLES" \
    inference.output_dir="$GEN_DIR"
  touch "$OUT_BASE/gen_done.flag"
else
  echo "Generation already done ($OUT_BASE/gen_done.flag)."
fi

MOTIF_RUN_DIR="$GEN_DIR/motif/motif17_rerun"
echo "============================================================"
echo "[$(date '+%H:%M:%S')] Step 2: Motif-fixed ProteinMPNN (n=$NUM_SEQS) + ESMFold v1 on all 17 tasks"
echo "============================================================"
for CASE_DIR in "$MOTIF_RUN_DIR"/*__motif_scaffolding; do
  [ -d "$CASE_DIR" ] || continue
  DOMAIN="$(basename "$CASE_DIR" | sed 's/__motif_scaffolding$//')"
  OUT_EVAL="$EVAL_ROOT/$DOMAIN"
  if [ -f "$OUT_EVAL/info.csv" ]; then
    echo "  [SKIP] $DOMAIN already evaluated."
    continue
  fi
  echo "[$(date '+%H:%M:%S')] Evaluating motif task: $DOMAIN"
  mkdir -p "$OUT_EVAL"
  "$EVAL_PY" evaluations/pipeline/evaluate_pdb.py \
    --input_dir "$CASE_DIR" \
    --output_dir "$OUT_EVAL" \
    --num_samples "$NUM_SEQS" \
    --mode motif
done

echo "============================================================"
echo "[$(date '+%H:%M:%S')] Step 3: Computing Kabsch Motif RMSD + Full-Scaffold scTM/scRMSD summary"
echo "============================================================"
"$GEN_PY" scripts/reproduce/analyze_motif17_full.py \
  --motif_run_dir "$MOTIF_RUN_DIR" \
  --eval_root "$EVAL_ROOT"

echo "[$(date '+%H:%M:%S')] ALL 17-MOTIF BENCHMARK RE-RUN & EVALUATION COMPLETE!"
