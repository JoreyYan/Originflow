# OriginFlow Data Release

Structured benchmark outputs, designed coordinates, crystallographic data, and biophysical measurements accompanying:

> **OriginFlow Enables Controllable *de novo* Protein Generation with Structural and Biophysical Validation** (*Bioinformatics*, 2026)

## Directory Manifest

| Directory | Contents | Corresponding Manuscript Section |
| :--- | :--- | :--- |
| `crystal_C42/` | Experimental 2.70 Å X-ray coordinates (`OriFlow-C42_refine_31.pdb`, `.cif`), diffraction data (`.mtz`), and designed $D_2$ homotetramer model (`c4_2_design.cif`) | Fig. 4B, SI §J.9 (Tables 9–11) |
| `binders_20/` | Complete 20-construct experimental panel (`binder_panel_20_manifest.csv` with sequences, target sequences, AF3 scores, and solubility) plus all 20 complex PDBs (`pdl1_5o45/`, `rbd_7rby/`, `vegf_1bj1/`) | Fig. 5, SI §J (Tables 7–8) |
| `wetlab/cd_raw/` | Raw Chirascan Far-UV CD spectra (200–260 nm) for all 20 constructs (`*.csv`) and `combined_cd_long.csv` | Fig. 5A–B, SI §J.10.2 |
| `wetlab/tm_raw/` | Raw Chirascan thermal-denaturation traces (20–90 °C, 222 nm) for all 19 soluble constructs (`*.csv`) and author summary (`Tm_CD_author_summary.xlsx`) | Fig. 5D, SI §J.10.2 |
| `wetlab/spr_raw/` | Complete Biacore T200 sensorgram exports (`SPR_all_sensorgrams_raw.xlsx`) and steady-state apparent $K_D$ summaries (`SPR_KD_*.csv`) | Fig. 5D–E, SI §J.10.3 |
| `unconditional_benchmark/` | Unconditional refolding (`success_rate_vs_threshold_sctm_600aa.csv`), diversity (`diversity_success_curve_all.csv`), Foldseek+CATH novelty summaries, and the serpentine supercoil structure + MD statistics (`serpentine_supercoil/`) | Fig. 2D–I, SI §F |
| `motif_and_ss/` | 17-motif benchmark summary (`motif_17_summary.csv`), 25 variable-length results (`motif_25_varlen_summary.csv`), 1,600-design joint motif+SS table (`motif_ss_all_designs_summary.csv`), 27-architecture CATH SS results, and symmetric oligomeric models (`symmetry_designs/`) | Fig. 3, Fig. 4A/C–G, SI §G–I |
| `mmpbsa/` | MM/PBSA & MM/GBSA binding-energy summary tables | SI Table 6 & Table 8 |
