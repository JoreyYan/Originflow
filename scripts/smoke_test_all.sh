#!/usr/bin/env bash
# End-to-end smoke test verifying all 6 OriginFlow generation modes + ProteinMPNN/ESMFold evaluation.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GEN_PY="${GEN_PY:-python}"
EVAL_PY="${EVAL_PY:-python}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/output/smoke_test_all}"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "=== [1/7] Unconditional Monomer (CVODE, 10 steps, 60 aa) ==="
"$GEN_PY" experiments/Originflow_un.py --design_task monomer --model motif \
  inference.interpolant.sampling.methods=cvode \
  inference.interpolant.sampling.num_timesteps=10 \
  inference.samples.min_length=60 inference.samples.max_length=60 \
  inference.samples.samples_per_length=1 \
  inference.output_dir="$OUT_DIR/uncond_cvode"

echo "=== [2/7] Unconditional Monomer (PFODE-Heun, 10 steps, 60 aa) ==="
"$GEN_PY" experiments/Originflow_un.py --design_task monomer --model motif \
  inference.interpolant.sampling.methods=heun_pfode \
  inference.interpolant.sampling.num_timesteps=10 \
  inference.samples.min_length=60 inference.samples.max_length=60 \
  inference.samples.samples_per_length=1 \
  inference.output_dir="$OUT_DIR/uncond_heun"

echo "=== [3/7] Secondary-Structure-Conditioned Monomer (10 steps) ==="
head -n 1 data/alphabeta.txt > "$OUT_DIR/ss_1row.txt"
"$GEN_PY" experiments/Originflow_un.py --design_task monomer_ss --model motif_base_ss \
  inference.ss_file_path="$OUT_DIR/ss_1row.txt" \
  inference.interpolant.sampling.num_timesteps=10 \
  inference.samples.min_length=120 inference.samples.max_length=120 \
  inference.samples.samples_per_length=1 \
  inference.output_dir="$OUT_DIR/monomer_ss"

echo "=== [4/7] Functional-Motif Scaffolding (1PRW, 10 steps, 1 sample) ==="
head -n 2 examples/motif_PDB_Input_Data.csv > "$OUT_DIR/motif_1row.csv"
"$GEN_PY" experiments/Originflow_Motif.py \
  inference.csv_path="$OUT_DIR/motif_1row.csv" \
  inference.interpolant.sampling.num_timesteps=10 \
  inference.samples.samples_per_length=1 \
  inference.output_dir="$OUT_DIR/motif"

echo "=== [5/7] Joint Motif + SS Conditioning (1YCR, 10 steps, 1 sample) ==="
head -n 2 examples/1ycr_motifSS_PDB_Input_Data.csv > "$OUT_DIR/motifss_1row.csv"
"$GEN_PY" experiments/Originflow_Motifss.py \
  inference.csv_path="$OUT_DIR/motifss_1row.csv" \
  inference.interpolant.sampling.num_timesteps=10 \
  inference.samples.samples_per_length=1 \
  inference.output_dir="$OUT_DIR/motif_ss"

echo "=== [6/7] Point-Group Symmetry (C4, 240 aa, 10 steps, 1 sample) ==="
"$GEN_PY" experiments/Originflow_sym.py \
  inference.sym=C4 \
  inference.interpolant.sampling.num_timesteps=10 \
  inference.samples.min_length=240 inference.samples.max_length=240 \
  inference.samples.samples_per_length=1 \
  inference.output_dir="$OUT_DIR/sym"

echo "=== [7/7] Target-Conditioned Binder Design (PD-L1 5O45, 10 steps, 1 sample) ==="
"$GEN_PY" experiments/Originflow_binder.py \
  inference.interpolant.sampling.num_timesteps=10 \
  inference.num_samples=1 \
  inference.min_length=50 inference.max_length=60 \
  inference.output_dir="$OUT_DIR/binder" \
  inference.base_path="$OUT_DIR/binder/pdl1_5o45"

echo "=== [BONUS] ProteinMPNN + ESMFold Evaluation (1 seq on CVODE smoke PDB) ==="
SAMPLE_DIR="$(dirname "$(find "$OUT_DIR/uncond_cvode" -name 'sample_*.pdb' | head -n 1)")"
"$EVAL_PY" evaluations/pipeline/evaluate_pdb.py \
  --input_dir "$SAMPLE_DIR" \
  --output_dir "$OUT_DIR/eval_esmfold" \
  --num_samples 1

echo "=== ALL 7 GENERATION MODES + ESMFOLD EVALUATION PASSED! ==="
find "$OUT_DIR" -name "*.pdb" -o -name "timing.csv" -o -name "info.csv" | sort
