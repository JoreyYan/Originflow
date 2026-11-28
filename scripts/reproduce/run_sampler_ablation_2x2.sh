#!/usr/bin/env bash
# Controlled 2x2 + Matched-NFE Sampler Ablation on RTX 4090.
# Addresses Reviewer 1 Major Comment #3:
#   Disentangles solver choice (CVODE vs PFODE-Heun) from step/NFE budget
#   using identical checkpoint (weight/motif.ckpt), seed (42), and length grid
#   (40..390 aa, step 50 => 8 lengths x 10 samples = 80 backbones per arm).
#
# Arms:
#   1) cvode_50       : CVODE, 50 steps  (50 NFE)
#   2) heun_pfode_25  : PFODE-Heun, 25 steps (~50 NFE, compute/NFE-matched to cvode_50)
#   3) heun_pfode_50  : PFODE-Heun, 50 steps (~100 NFE, step-matched to cvode_50)
#   4) cvode_500      : CVODE, 500 steps (500 NFE)
#   5) heun_pfode_500 : PFODE-Heun, 500 steps (~1000 NFE, step-matched to cvode_500)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

GEN_PY="${GEN_PY:-/home/junyu/mambaforge/bin/python}"
EVAL_PY="${EVAL_PY:-/home/junyu/mambaforge/envs/esmfold/bin/python}"
OUT_BASE="${OUT_BASE:-$REPO_ROOT/output/sampler_ablation_2x2}"
NUM_SEQS="${NUM_SEQS:-8}"
SAMPLES_PER_LEN="${SAMPLES_PER_LEN:-5}"

mkdir -p "$OUT_BASE"

run_arm() {
  local ARM_NAME="$1"
  local METHOD="$2"
  local STEPS="$3"
  local ARM_DIR="$OUT_BASE/$ARM_NAME"
  local GEN_DIR="$ARM_DIR/gen"
  local FLAT_DIR="$ARM_DIR/pdbs"
  local EVAL_DIR="$ARM_DIR/eval_esmfold"

  echo "============================================================"
  echo "[$(date '+%H:%M:%S')] Running arm: $ARM_NAME (method=$METHOD, steps=$STEPS)"
  echo "============================================================"

  if [ ! -f "$ARM_DIR/gen_done.flag" ]; then
    mkdir -p "$GEN_DIR" "$FLAT_DIR"
    local TOTAL_ELAPSED=0
    for LEN in 40 90 140 190 240 290 340 390; do
      local LEN_DIR="$GEN_DIR/len_${LEN}"
      local LEN_FLAG="$LEN_DIR/done.flag"
      if [ ! -f "$LEN_FLAG" ]; then
        for ATTEMPT in 1 2 3 4; do
          rm -rf "$LEN_DIR"
          mkdir -p "$LEN_DIR"
          local T0
          T0=$(date +%s.%N)
          if OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$GEN_PY" experiments/Originflow_un.py --design_task monomer --model motif \
            inference.seed=42 \
            inference.interpolant.sampling.methods="$METHOD" \
            inference.interpolant.sampling.num_timesteps="$STEPS" \
            inference.samples.min_length="$LEN" \
            inference.samples.max_length="$LEN" \
            inference.samples.length_step=50 \
            inference.samples.samples_per_length="$SAMPLES_PER_LEN" \
            inference.output_dir="$LEN_DIR"; then
            local T1
            T1=$(date +%s.%N)
            "$GEN_PY" - "$T0" "$T1" "$LEN_DIR/elapsed.txt" <<'PYEOF'
import sys
with open(sys.argv[3], "w") as f:
    f.write(f"{float(sys.argv[2]) - float(sys.argv[1]):.3f}\n")
PYEOF
            touch "$LEN_FLAG"
            break
          fi
          echo "[WARN] Gen len=$LEN failed on attempt $ATTEMPT for $ARM_NAME, retrying..."
          sleep 3
        done
        test -f "$LEN_FLAG"
      fi
    done

    "$GEN_PY" - "$GEN_DIR" "$ARM_NAME" "$METHOD" "$STEPS" "$ARM_DIR/wallclock.txt" <<'PYEOF'
import sys, glob, os
gen_dir, arm, method, steps, outp = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
tot = sum(float(open(p).read().strip()) for p in glob.glob(os.path.join(gen_dir, "len_*", "elapsed.txt")))
with open(outp, "w") as f:
    f.write(f"arm={arm}\nmethod={method}\nsteps={steps}\nelapsed_sec={tot:.3f}\n")
print(f"Total generation elapsed ({arm}): {tot:.2f} s")
PYEOF

    # Collect all generated sample PDBs into a flat directory with unique names
    "$GEN_PY" - "$GEN_DIR" "$FLAT_DIR" <<'PYEOF'
import os, glob, shutil, sys
gen_dir, flat_dir = sys.argv[1], sys.argv[2]
pdbs = sorted(glob.glob(os.path.join(gen_dir, "**", "sample_*.pdb"), recursive=True))
if not pdbs:
    pdbs = sorted(glob.glob(os.path.join(gen_dir, "**", "*.pdb"), recursive=True))
assert len(pdbs) > 0, f"No PDBs found in {gen_dir}"
for idx, p in enumerate(pdbs):
    # Preserve length info if present in path
    base = os.path.basename(p)
    parent = os.path.basename(os.path.dirname(p))
    if "len_" in base:
        dst = os.path.join(flat_dir, f"{idx:03d}_{base}")
    else:
        dst = os.path.join(flat_dir, f"{idx:03d}_{parent}_{base}")
    shutil.copy2(p, dst)
print(f"Collected {len(pdbs)} PDBs -> {flat_dir}")
PYEOF
    touch "$ARM_DIR/gen_done.flag"
  else
    echo "Generation already completed for $ARM_NAME, skipping."
  fi

  if [ ! -f "$EVAL_DIR/info.csv" ]; then
    echo "[$(date '+%H:%M:%S')] Evaluating $ARM_NAME with ProteinMPNN (n=$NUM_SEQS) + ESMFold v1..."
    for ATTEMPT in 1 2 3; do
      rm -rf "$EVAL_DIR"
      mkdir -p "$EVAL_DIR"
      if OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 "$EVAL_PY" evaluations/pipeline/evaluate_pdb.py \
        --input_dir "$FLAT_DIR" \
        --output_dir "$EVAL_DIR" \
        --num_samples "$NUM_SEQS"; then
        break
      fi
      echo "[WARN] evaluate_pdb.py failed on attempt $ATTEMPT for $ARM_NAME, retrying..."
      sleep 3
    done
    test -f "$EVAL_DIR/info.csv"
  else
    echo "Evaluation already completed for $ARM_NAME ($EVAL_DIR/info.csv)."
  fi
}

run_arm "cvode_50"       "cvode"      50
run_arm "heun_pfode_25"  "heun_pfode" 25
run_arm "heun_pfode_50"  "heun_pfode" 50
run_arm "cvode_500"      "cvode"      500
run_arm "heun_pfode_500" "heun_pfode" 500

echo "============================================================"
echo "[$(date '+%H:%M:%S')] Running summary, diversity & plotting..."
echo "============================================================"
"$GEN_PY" scripts/reproduce/analyze_sampler_ablation.py --ablation_dir "$OUT_BASE"
"$GEN_PY" scripts/reproduce/plot_si_sampler_ablation.py
echo "[$(date '+%H:%M:%S')] ALL SAMPLER ABLATION ARMS COMPLETE!"
