# Revised Figure Legends & Bioinformatics Accessibility Alt-Text

> **Editorial Office Requirement**: *Bioinformatics* requires a short alternative-text (alt-text) description placed under each figure legend for accessibility. All model names (`OriginFlow`, `RFdiffusion`, `FoldFlow2`, `FrameFlow2`, `Genie2`, `Chroma`, `ProteinMPNN`, `ESMFold`, `AlphaFold3`), target names (`PD-L1`, `SARS-CoV-2 RBD`, `VEGF-A`), and units (`Å`, `°C`, `°C min⁻¹`, `µM`, `mdeg`, `RU`) are standardized below.

---

## Figure 2 (Panels D–G): Unconditional *de novo* Protein Generation Benchmarks
**Source files**: `figures_revised/Fig2_DEFG_unconditional_benchmarks.{pdf,png}`

**Revised Legend (Panels D–G)**:
**(D)** Designability rate (percentage of designs with ESMFold `pLDDT ≥ 70` and self-consistency `scTM ≥ τ`) across thresholds `τ ∈ [0.50, 0.90]` for backbones of 40–590 residues evaluated using identical ProteinMPNN (8 sequences/backbone) and ESMFold (`esmfold_v1`) protocols. Sample sizes are indicated in the legend (`OriginFlow CVODE`: `n = 360`; `OriginFlow PFODE-Heun`: `n = 240`; `RFdiffusion`, `Genie2`, `FoldFlow2`, `FrameFlow2`: `n = 240` each; `Chroma`: `n = 260`). At `scTM ≥ 0.50`, `FoldFlow2` (79.2%) and `RFdiffusion` (77.9%) exceed `OriginFlow` (70.8%), whereas at stricter fidelity thresholds (`scTM ≥ 0.65–0.90`), `OriginFlow` substantially outperforms `FoldFlow2` and `FrameFlow2` (e.g., at `scTM ≥ 0.80`: 57.8% vs. 18.3% and 6.3%).
**(E)** Structural diversity (ratio of unique single-linkage structural clusters to total designs, matched `n = 240` per model; `Chroma n = 260`) across pairwise TM-score thresholds (`0.50–0.90`).
**(F)** Length-stratified unconditional designability (`pLDDT ≥ 70` and `scTM ≥ 0.50`) from 40 to 590 residues; shaded region highlights the long-chain regime (490–590 aa), where `OriginFlow` retains 40.0% designability at 590 aa compared with 15.0% for `RFdiffusion` and `Chroma` and 2.3% for `Genie2`.
**(G)** Structural novelty against CATH-S40 (fraction of designable structures without a close Foldseek match, matched `n = 240` per model) across minimum query-coverage cutoffs (`40–75%`), where `OriginFlow` achieves the highest novel-fold rate across all cutoffs (29.2% at 50% query coverage).

**Alt-text**:
Four-panel line chart comparing OriginFlow against RFdiffusion, Genie2, FoldFlow2, FrameFlow2, and Chroma on unconditional protein generation across 40 to 590 residues. Panel D shows designability versus scTM threshold with OriginFlow crossing above FoldFlow2 at scTM 0.65; Panel E shows comparable structural diversity across pairwise TM thresholds; Panel F shows designability across sequence lengths with OriginFlow retaining 40% designability at 590 residues; Panel G shows OriginFlow achieving the highest novel-fold rate against CATH-S40 across all Foldseek query-coverage cutoffs.

---

## Figure 3 (Panels A–C): Functional-Motif Scaffolding and Joint Motif + Secondary-Structure Conditioning
**Source files**: `figures_revised/Fig3_motif_and_motifss.{pdf,png}`

**Revised Legend (Panels A–C)**:
**(A)** Functional-motif scaffolding success rate (percentage of 100 generated scaffolds satisfying `pLDDT > 70` and motif backbone `RMSD < 1.0 Å`) across the 17 unique benchmark targets from Watson et al. (2023), comparing `OriginFlow` (16/17 targets solved; mean 29.9%), `RFdiffusion` (13/17; mean 35.1%), and `EvoDiff` (12/17; mean 34.9%).
**(B)** Joint motif and secondary-structure conditioning across four targets with exact pooled denominators (100 samples per secondary-structure specification): `1CLL` (3 specifications, `n = 300`, 59/300 = 19.7% at `RMSD < 2.0 Å`, 56/300 = 18.7% at `RMSD < 1.0 Å`), `1YCR` (6 specifications, `n = 600`, 75/600 = 12.5%), `1MM9` (2 specifications, `n = 200`, 2/200 = 1.0%), and `1FNA` (5 specifications, `n = 500`, 0/500 = 0.0%). Black dots show individual per-specification success rates (`n = 100` each).
**(C)** Joint distribution of motif backbone RMSD versus ESMFold pLDDT across all 1,600 jointly conditioned designs, with the shaded region denoting `pLDDT > 70` and motif `RMSD < 2.0 Å`.

**Alt-text**:
Three-panel figure evaluating motif scaffolding and joint motif plus secondary-structure conditioning. Panel A is a grouped bar chart showing OriginFlow solving 16 of 17 motif benchmarks compared with 13 for RFdiffusion and 12 for EvoDiff. Panel B shows pooled and per-specification success rates with exact denominators for 1CLL (59/300), 1YCR (75/600), 1MM9 (2/200), and 1FNA (0/500). Panel C is a scatter plot of motif RMSD versus ESMFold pLDDT for all 1,600 designs highlighting the success region.

---

## Figure 4 (Panels A, C): Secondary-Structure Conditioning and CATH Hierarchy Preservation
**Source files**: `figures_revised/Fig4_AC_ss_conditioning.{pdf,png}`

**Revised Legend (Panels A, C)**:
**(A)** Residue-level secondary-structure fidelity across 27 representative CATH targets grouped by structural class: Mainly α (`n = 80`, mean `93.8% ± 4.2%`), α/β (`n = 118`, mean `83.8% ± 4.7%`), and Mainly β (`n = 100`, mean `81.1% ± 5.1%`). Boxes indicate interquartile range and median; points represent individual designs.
**(C)** CATH structural hierarchy match rates among designable Foldseek hits across Class (C: 81.7% prefix / 60.6% exact highest), Architecture (A: 21.1% / 16.9%), Topology (T: 4.2% / 1.4%), and Homologous Superfamily (H: 2.8% / 2.8%).

**Alt-text**:
Two-panel chart showing secondary-structure conditioning accuracy across 27 CATH targets. Panel A displays box-and-scatter plots of residue-level accuracy averaging 93.8% for mainly alpha, 83.8% for alpha/beta, and 81.1% for mainly beta designs. Panel C is a paired bar chart showing Foldseek CATH match rates decreasing from 81.7% at the Class level to 2.8% at the Homologous Superfamily level.

---

## Figure 5 (Panels D–F): Biophysical Characterization of Target-Conditioned *de novo* Binders
**Source files**: `figures_revised/Fig5_DEF_biophysical_validation.{pdf,png}`

**Revised Legend (Panels D–F)**:
**(D)** Far-UV circular dichroism (CD) spectra (200–260 nm) of soluble *de novo* designs targeting `PD-L1` (`5O45`, `n = 3`), `SARS-CoV-2 RBD` (`7RBY`, `n = 5`), and representative α-helical (solid lines) and β-sheet (dashed lines) designs targeting `VEGF-A` (`1BJ1`).
**(E)** Thermal denaturation monitored by CD ellipticity change at 222 nm (`ΔCD` relative to 20 °C) from 20 to 90 °C at a verified smooth ramp rate of `1 °C min⁻¹`. Solid curves with vertical dotted midpoints show four-parameter two-state logistic fits for constructs with bounded cooperative transitions (`7RBY-75`: `Tm = 64.7 ± 0.1 °C`; `7RBY-94`: `Tm = 73.8 ± 1.3 °C`; `7RBY-40`: `Tm = 81.3 ± 0.6 °C`; 95% CI). Dashed curves illustrate high-thermal-stability constructs showing incomplete high-temperature unfolding onset (`>85–90 °C`: `5O45-28`, `VE12`) or linear pre-transition retention without cooperative unfolding up to 90 °C (`>90 °C`: `5O45-50`).
**(F)** Summary of conservative steady-state apparent `K_D` values (µM, log scale) across all 19 soluble constructs grouped by target (`PD-L1`, `SARS-CoV-2 RBD`, `VEGF-A`); circles indicate `≤10 µM` fitting regime and squares indicate `≤50 µM` fitting regime.

**Alt-text**:
Multi-panel biophysical validation figure for designed binders against PD-L1, SARS-CoV-2 RBD, and VEGF-A. Panel D shows far-UV CD spectra from 200 to 260 nm confirming expected alpha-helical and beta-sheet folds. Panel E plots thermal denaturation at 222 nm from 20 to 90 degrees Celsius at 1 degree per minute, distinguishing three bounded cooperative melting transitions (64.7, 73.8, and 81.3 degrees Celsius) from high-stability constructs that remain folded or incompletely unfolded at 90 degrees Celsius. Panel F is a log-scale lollipop plot summarizing apparent steady-state SPR dissociation constants across all 19 soluble constructs.
