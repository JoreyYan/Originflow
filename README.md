# OriginFlow

Official implementation and data release for:

> **OriginFlow Enables Controllable *de novo* Protein Generation with Structural and Biophysical Validation**  
> Junyu Yan\*, Zibo Cui\*, Shanquan Song, Wenqing Yan, Lianlian Cui, Yuhang Chen, Mengchen Pu, Shen Ge, Zichen Yang, Shuai Li, Weixin Si, Jinyan Li, Sheng Ye, Aimin Hao, Qinping Zhao  
> *Bioinformatics* (2026) | Preprint: [bioRxiv 2025.04.29.651154](https://www.biorxiv.org/content/10.1101/2025.04.29.651154v1)  
> Archival Snapshot (Zenodo DOI): *Pending release tag — to be added upon revision submission*

---

## Overview

**OriginFlow** is an SE(3) optimal-transport flow-matching framework that combines structural-attention Transformers (IPA) with local GNN refinement. A unified backbone generator supports:

- **Unconditional backbone generation** (CVODE and synchronized $\mathbb{R}^3 \times \mathrm{SO}(3)$ PFODE–Heun sampling)
- **Functional-motif scaffolding** (single-chain, multi-motif, and multi-chain motifs)
- **Secondary-structure-conditioned generation** and **joint motif + secondary-structure design**
- **Point-group symmetry-constrained oligomeric generation** ($C_n$, $D_n$, $T$)
- **Target-conditioned protein binder design**

---

## Repository Structure

```text
.
├── configs/                  # Training and task-specific inference YAML configurations
├── data/                     # SE(3) flow-matching interpolants (CVODE, PFODE-Heun), loaders, SS utilities
├── data_release/             # Organized manuscript data: C42 crystal/design, 20 binders, CD/TM/SPR, benchmarks
├── evaluations/              # ProteinMPNN + ESMFold refolding evaluation pipeline (base, motif, binder modes)
├── examples/                 # Example motif CSVs, preprocessed .pkl files, binder 5O45, and motif+SS inputs
├── experiments/              # Training and inference entry scripts (Originflow_*.py)
├── figures_revised/          # Publication-grade redrawn figures (vector PDF + 300 DPI PNG)
├── models/                   # FlowModel, FlowModule, IPA Transformer, local GNN, SymGen
├── scripts/reproduce/        # Clean reproducible audit, benchmark, and figure-plotting scripts
├── scripts/reproduce_legacy/ # Archived original figure-generation scripts
├── utils/                    # Structure conversion, motif/symmetry summary, and AF3 helpers
├── weight/                   # Place downloaded checkpoints here (see Checkpoints below)
├── Originflows.yml           # Conda environment for OriginFlow generation (PyTorch 2.3 / CUDA 12.1)
└── esmfold_env.yml           # Conda environment for ProteinMPNN + ESMFold evaluation (PyTorch 1.12 / CUDA 11.3)
```

---

## Installation

Two Conda environments are used (generation uses modern PyTorch 2.3+; refolding evaluation uses original ESMFold `esmfold_v1` with PyTorch 1.12 / OpenFold):

1. **OriginFlow generation environment**:
   ```bash
   conda env create -f Originflows.yml
   conda activate proflow
   ```
2. **Sequence design & refolding evaluation environment** (ProteinMPNN + ESMFold `esmfold_v1`):
   ```bash
   conda env create -f esmfold_env.yml
   conda activate esmfold
   ```
   > Precompiled `TMscore` and `TMalign` Linux binaries are bundled under `evaluations/TMscore/`. On first run, `esmfold_v1` automatically downloads its pretrained weights via `torch.hub`.

---

## Trained Checkpoints

Download the trained model weights from [Google Drive](https://drive.google.com/file/d/1saiYp4K0HKeXYzcedB7f_TbB0l4A3iH3/view?usp=sharing) (and the archival Zenodo release) and place them under `weight/`:

| Task | Checkpoint File | Config |
| :--- | :--- | :--- |
| Unconditional (Base / Motif-pretrained) | `weight/baselast.ckpt` or `weight/motif.ckpt` | `configs/inference_unbase.yaml` / `configs/inference_unmotif.yaml` |
| Secondary Structure / Motif + SS | `weight/motif_forbase_sscondition.ckpt` | `configs/inference_base_ss.yaml` / `configs/inference_motif_ss.yaml` |
| Functional-Motif Scaffolding | `weight/motif.ckpt` | `configs/inference_motif.yaml` |
| Point-Group Symmetry ($C_n, D_n, T$) | `weight/sym.ckpt` | `configs/inference_sym.yaml` |
| Target-Conditioned Binder Design | `weight/binder/binder.ckpt` | `configs/inference_binder.yaml` |

---

## Quick Start

All inference scripts can be run from the repository root and support Hydra CLI overrides.

### 1. Unconditional Generation (CVODE vs. PFODE–Heun)
```bash
# Baseline CVODE (500 steps)
python experiments/Originflow_un.py --design_task monomer --model base \
    inference.interpolant.sampling.methods=cvode \
    inference.interpolant.sampling.num_timesteps=500 \
    inference.samples.min_length=100 inference.samples.max_length=300 \
    inference.samples.samples_per_length=10

# Synchronized R3 x SO(3) PFODE-Heun (50 steps)
python experiments/Originflow_un.py --design_task monomer --model motif \
    inference.interpolant.sampling.methods=heun_pfode \
    inference.interpolant.sampling.num_timesteps=50 \
    inference.samples.min_length=100 inference.samples.max_length=300 \
    inference.samples.samples_per_length=10
```
Each run automatically logs per-design wall-clock inference time to `timing.csv` in the output folder.

### 2. Functional-Motif Scaffolding
```bash
python experiments/Originflow_Motif.py \
    inference.samples.samples_per_length=100 \
    inference.csv_path=../examples/motif_PDB_Input_Data.csv
```

### 3. Joint Motif + Secondary-Structure Conditioning
```bash
python experiments/Originflow_Motifss.py \
    inference.csv_path=../examples/motifSS_PDB_Input_Data.csv \
    inference.samples.samples_per_length=100
```

### 4. Secondary-Structure-Conditioned Monomer Generation
```bash
python experiments/Originflow_un.py --design_task monomer_ss --model motif_base_ss \
    inference.ss_file_path=../data/alphabeta.txt
```

### 5. Point-Group Symmetry Generation ($C_n, D_n, T$)
```bash
python experiments/Originflow_sym.py \
    inference.sym=C4 \
    inference.samples.min_length=240 inference.samples.max_length=360
```

### 6. Target-Conditioned Binder Design
A ready-to-run PD-L1 (`5O45`) target example is included in `examples/binder_5o45/`:
```bash
python experiments/Originflow_binder.py inference.num_samples=10
```
To design against a custom target PDB, preprocess it with `data/process_pdb_files.py` and `data/prepare_binder_data.py`, then update `configs/inference_binder.yaml`.

### 7. Sequence Design & Refolding Evaluation (ProteinMPNN + ESMFold)
```bash
# Monomer / Motif evaluation
python evaluations/pipeline/evaluate_pdb.py \
    --input_dir output/unconditional/motif/... \
    --output_dir output/eval_monomer \
    --num_samples 8

# Target-conditioned binder evaluation (fix target chain A)
python evaluations/pipeline/evaluate_binder_pdb.py \
    --input_dir output/binder/pdl1_5o45 \
    --output_dir output/eval_binder \
    --fixed_chains A \
    --num_samples 8
```

### Quick Verification (All 7 Modes + Evaluation)
```bash
GEN_PY=/path/to/proflow/bin/python \
EVAL_PY=/path/to/esmfold/bin/python \
bash scripts/smoke_test_all.sh
```

---

## Reproducing Manuscript Figures & Revision Benchmarks

All figure-plotting and biophysical audit scripts read relative paths under `data_release/` and run on CPU in seconds:

```bash
# Re-generate all revised main & SI figures into figures_revised/
python scripts/reproduce/plot_fig2_unconditional.py
python scripts/reproduce/plot_fig3_controllable.py
python scripts/reproduce/plot_fig4_ss_and_sym.py
python scripts/reproduce/plot_fig5_biophysical.py
python scripts/reproduce/plot_si_sampler_ablation.py
python scripts/reproduce/plot_si_motif17_scaffold.py

# Re-run biophysical and benchmark audits
python scripts/reproduce/analyze_tm_rigorous.py
python scripts/reproduce/export_spr_and_plot_all19.py
python scripts/reproduce/analyze_motif_ss_denominators.py
python scripts/reproduce/analyze_fig2d_matched240.py
```

To re-run the full GPU revision benchmarks (5-arm controlled CVODE vs. PFODE–Heun sampler ablation, and 17-Motif independent reproduction with full-scaffold self-consistency):

```bash
GEN_PY=/path/to/proflow/bin/python EVAL_PY=/path/to/esmfold/bin/python \
bash scripts/reproduce/run_sampler_ablation_2x2.sh

GEN_PY=/path/to/proflow/bin/python EVAL_PY=/path/to/esmfold/bin/python \
bash scripts/reproduce/run_motif17_full_benchmark.sh
```

---

## Released Data & Crystallographic Coordinates

See [`data_release/README.md`](data_release/README.md) for the complete manifest of:
- Experimental 2.70 Å X-ray coordinates & structure factors (`OriFlow-C42_refine_31.pdb/.cif/.mtz`) and design model (`c4_2_design.cif`)
- All 20 experimentally tested target-conditioned designs (PDBs, sequences, AF3 scores)
- Raw Far-UV CD spectra, thermal denaturation curves, and SPR sensorgram exports
- Computational benchmark tables and serpentine supercoil MD summaries

---

## Contact & Acknowledgments

For questions, collaborations, or binder design requests, please contact **joreyyan@buaa.edu.cn** or **lishuai@buaa.edu.cn**.

We gratefully acknowledge [AlphaFold2/3](https://github.com/google-deepmind/alphafold), [OpenFold](https://github.com/aqlaboratory/openfold), [Chroma](https://github.com/generatebio/chroma), [FrameFlow](https://github.com/microsoft/protein-frame-flow), [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion), [ProteinMPNN](https://github.com/dauparas/ProteinMPNN), [ESMFold](https://github.com/facebookresearch/esm), and [Genie](https://github.com/aqlaboratory/genie).
