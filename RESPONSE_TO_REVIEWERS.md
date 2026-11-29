# Response to Reviewers — Manuscript `BIOINF-2026-3013`

**Manuscript Title**: *OriginFlow Enables Controllable de novo Protein Generation with Structural and Biophysical Validation*  
**Journal**: *Bioinformatics*

We sincerely thank the Associate Editor (Prof. Daisuke Kihara) and both Reviewers for their thorough, constructive, and scientifically rigorous evaluation of our manuscript. Every point raised by the reviewers has been investigated directly against our underlying code, training corpora, and raw experimental records. In response, we have:

1. Reorganized and verified the complete public code and data repository (`https://github.com/JoreyYan/Originflow`, archived via Zenodo DOI `[INSERT_ZENODO_DOI]`), including all trained weights, configurations, reproduction scripts, 20 binder designs/sequences, 2.70 Å `C42` crystal coordinates and structure factors, raw CD/Tm curves, and clean CSV exports of all 19 SPR sensorgrams;
2. Conducted new controlled GPU experiments disentangling solver choice (`CVODE` vs. `PFODE-Heun`) from integration step/NFE budget (`25`, `50`, `500` steps) with RTX 4090 wall-clock latency, refoldability, diversity, and secondary-structure balance, as well as a complete 17-motif benchmark audit reporting both motif RMSD and full-scaffold refolding self-consistency (`scTM`, `scRMSD`);
3. Performed a rigorous four-parameter logistic vs. linear-drift reanalysis of all 19 raw thermal denaturation curves, separating bounded cooperative melting transitions (with 95% confidence intervals) from incomplete high-temperature transitions and thermally stable α-helices;
4. Corrected every discrepancy in text, equations, denominators, tables, references, and figure labels, and redrew all main and supplementary data figures at publication quality with accessibility alt-text.

Below is our detailed point-by-point response.

---

## Response to Reviewer 1

### Major Comment 1: Clarify training–benchmark separation and comparison settings.
> *The manuscript states that the 17 motif-scaffolding benchmarks were released after the base-model training cutoff, while separate datasets were used for motif and target-conditioned fine-tuning. Please report the cutoff dates and structural or sequence-overlap checks for both the base-training and fine-tuning datasets. Please also provide the sampling budgets, model versions, parameter settings, and sequence-design and refolding procedures used for each comparator so that the fairness of the benchmark can be assessed.*

**Response**:  
We thank the reviewer for catching this critical error. Upon auditing our local RCSB mmCIF mirror and serialized training manifests, we found that our original claim of temporal separation for the 17 motif benchmarks was **incorrect**, and we have removed that claim from both the Introduction and Methods (§2.2).

Specifically, we now report the exact training corpus cutoff dates and direct sequence-overlap checks in **SI Table S_Overlap** (reproducible via `scripts/reproduce/check_training_cutoff_overlap.py`):
- **Training snapshot cutoff**: All structural training corpora were built from an RCSB PDB mmCIF mirror synced on **2023-06-29** (latest structure deposition date: **2023-06-11**, PDB `8jpa`). The filtered master metadata (`metadata.csv`, resolution `< 2.6 Å`) contains 73,767 chains, the homomer subset (`metadata_homoer.csv`) contains 29,899 chains, and the PDBbind complex fine-tuning corpus (`pdbbind.csv`) contains 2,852 complexes. The serialized training sets comprise 17,078 clustered structures for the base model (cropped to ≤384 residues), 5,376 single-chain clusters for motif training, and 7,349 complexes for binder fine-tuning.
- **Motif-17 benchmark overlap**: The 17 unique-PDB tasks are the standard benchmark compiled by Watson et al. (*Nature*, 2023; deposition dates 1993–2021). Consistent with RFdiffusion (whose RoseTTAFold2 base cutoff was August 2, 2021), these classic PDB entries are not temporally held out. Scanning all 17,078 sequences in the base training set (`≥30%` exact 12-mer coverage) shows that 13/17 benchmark proteins have homologous or identical sequences present in the base corpus (5/17 exact PDB IDs in `metadata.csv`), while **4/17 (`1BCF`, `5TRV`, `5WN9`, `1QJG`) have no sequence overlap in the base training set** (and `5TRV`, `5WN9`, `1QJG` are also absent from the 5,376-entry motif training corpus). Importantly, OriginFlow solves all four strictly non-overlapping targets (`1BCF`: 99/100, `5TRV`: 10/100, `5WN9`: 5/100 where RFdiffusion and EvoDiff obtain 0/100, and `1QJG`: 4/100 where RFdiffusion obtains 0/100), demonstrating genuine *de novo* scaffolding rather than training-set memorization.
- **Binder target overlap**: Native target structures for PD-L1 (`5O45`), SARS-CoV-2 RBD (`7RBY`), and VEGF-A (`1BJ1`) are well-characterized pre-2023 targets whose target chains occur in the PDB (and are provided explicitly as conditioning inputs at inference); however, all 20 experimentally tested binder scaffolds are completely *de novo* folds generated conditioned on target hotspots.
- **Comparator fairness & unified evaluation**: We have added **SI Table S_Comparators** listing the exact software versions, sampling settings, and sample counts for all comparators (`OriginFlow CVODE`: `n = 360`; `OriginFlow PFODE-Heun`: `n = 240`; `RFdiffusion`, `Genie2`, `FoldFlow2`, `FrameFlow2`: `n = 240` each across lengths 40–590 aa; `Chroma`: `n = 260`; matched `n = 240` presampling for diversity and CATH-S40 novelty). To preserve strict cross-baseline comparability, all unconditional backbones across all methods were evaluated with the exact same **ProteinMPNN** (8 sequences per backbone, temperature 0.1) and original **ESMFold** (`esmfold_v1`, Lin et al., 2023) pipeline, rather than upgrading any single method to a newer folding model.

---

### Major Comment 2: Strengthen the motif-scaffolding evaluation.
> *A task is considered solved when at least one of 100 samples meets the motif RMSD and pLDDT thresholds. Please report the number or fraction of successful designs for every task, together with a measure of agreement between the generated scaffold and its sequence-based refold. In addition, the text reports values of 19.7%, 12.5%, and 2.0% across 100 samples for three joint-conditioning cases; please clarify the denominator and aggregation procedure used to obtain these percentages.*

**Response**:  
We have resolved both parts of this comment completely:
1. **Exact Motif+SS denominators and typographical correction**: Each secondary-structure specification generated exactly `100` samples, and different motifs were tested across multiple secondary-structure specifications (1,600 total designs; audited via `scripts/reproduce/analyze_motif_ss_denominators.py` and released in `data_release/motif_and_ss/motif_ss_all_designs_summary.csv` and `motif_ss_exact_domain_summary.csv`):
   - `1CLL`: 3 SS specifications × 100 = **`300` samples** → `59/300 = 19.7%` (`pLDDT > 70 & RMSD < 2.0 Å`; `56/300 = 18.7%` at `RMSD < 1.0 Å`; per-specification counts: `21/100, 16/100, 22/100`);
   - `1YCR`: 6 SS specifications × 100 = **`600` samples** → `75/600 = 12.5%` (`pLDDT > 70 & RMSD < 2.0 Å`; `7/600 = 1.2%` at `RMSD < 1.0 Å`; per-specification counts: `17, 15, 15, 11, 9, 8` per 100);
   - `1MM9`: 2 SS specifications × 100 = **`200` samples** → **`2/200 = 1.0%`** (per-specification counts: `1/100, 1/100`). We apologize for the error in the original text, which erroneously divided 2 successes by 100 (`2.0%`) and omitted the pooled multi-specification denominator;
   - `1FNA` (challenging β-sandwich control): 5 SS specifications × 100 = **`500` samples** → `0/500 = 0.0%`.
   These exact denominators and per-specification replicate points are now explicitly displayed in the redrawn **Figure 3B–C**.
2. **Per-task 17-motif counts and full-scaffold refold self-consistency**: We performed a complete independent reproduction of all 17 benchmark motifs (`scripts/reproduce/run_motif17_full_benchmark.sh` + `scripts/reproduce/analyze_motif17_full.py`, motif-fixed ProteinMPNN with 8 sequences per scaffold + ESMFold `esmfold_v1`; `n = 100` per task, `n = 65` for the two-chain complex `6VW1`; **1,665** total designs and **13,320** refolded structures), evaluating each refold strictly on its **own paired** `(pLDDT, motif Cα RMSD, full-scaffold scTM, full-scaffold scRMSD)` tuple without mixing metrics across sequences (`data_release/motif_and_ss/motif17_full_rerun/motif17_full_summary_with_scaffold_sc.csv` and **SI Fig. S_Motif17**):
   - **Standard motif criterion (`pLDDT > 70 & motif Cα RMSD < 1.0 Å`)**: **`16/17` targets solved** (mean per-task success rate **`34.9%`** across all 17 targets, matching the original paper's `16/17` solved count and exceeding RFdiffusion `13/17` and EvoDiff `12/17`).
   - **Joint motif + full-scaffold consistency (`+ full-scaffold scTM ≥ 0.50`)**: **`16/17` targets remain solved** (`1BCF`: 100%, mean scaffold `scTM = 0.951`, `scRMSD = 1.09 Å`; `1PRW`: 99%, `scTM = 0.847`; `2KL8`: 95%, `scTM = 0.934`, `scRMSD = 0.90 Å`; `3IXT`: 62%, `scTM = 0.702`; `6EXZ`: 61%, `scTM = 0.686`; `1YCR`: 40%, `scTM = 0.558`; `6VW1`: 29.2% [19/65], `scTM = 0.846`; `5IUS`: 21%, `scTM = 0.855`; `4ZYP`: 14%, `scTM = 0.641`; `5TRV`: 11%, `scTM = 0.842`; `6E6R`: 8%, `scTM = 0.656`; `5YUI`: 5%, `scTM = 0.681`; `1QJG`: 3%, `scTM = 0.748`; `5WN9`: 1%, `scTM = 0.565`; `7MRX`: 1%, `scTM = 0.668`; `5TPN`: 1%, `scTM = 0.798`; `4JHW`: 0%).
   - **Strict joint motif + full-scaffold `scRMSD ≤ 2.0 Å`**: **`14/17` targets remain solved**, confirming that OriginFlow faithfully recovers the surrounding generated scaffold alongside the constrained functional motif. All 1,665 per-design metrics are released in `data_release/motif_and_ss/motif17_full_rerun/motif17_all_1700_designs.csv`.

---

### Major Comment 3: Separate the effects of the sampler and the number of integration steps.
> *The PFODE–Heun sampler is evaluated at 50 steps, whereas the baseline uses 500 steps. This comparison does not by itself distinguish effects of the solver from effects of the step budget. Please provide matched-step comparisons or other suitable ablations and report computational cost alongside refoldability and diversity.*

**Response**:  
We performed a strictly controlled 2×2 + low-step factorial ablation using the identical checkpoint (`weight/motif.ckpt`), random seed (`42`), length grid (`40, 90, 140, 190, 240, 290, 340, 390` aa; matched `n = 40` backbones per arm, 5 per length), and unified ProteinMPNN (8 sequences/backbone) + ESMFold (`esmfold_v1`) evaluation pipeline on a single NVIDIA RTX 4090 GPU (`scripts/reproduce/run_sampler_ablation_2x2.sh`, `data_release/unconditional_benchmark/sampler_ablation_2x2/sampler_ablation_summary.csv`, and **SI Fig. S_Sampler**). Note that our quasi-Heun `PFODE-Heun` step (`data/interpolant.py`, `heun_sample`) evaluates the neural network once per timestep (**1 NFE/step**), matching `CVODE` in both NFE and wall-clock cost per step:

| Arm (Matched `n = 40`) | Solver | Steps / NFE | RTX 4090 Latency (s/backbone) | `pLDDT≥70 & scTM≥0.50` | `≥0.70` | `scRMSD≤2.0 Å` | Complete-Linkage Diversity (TM≥0.50) | Mean α-Helix / β-Strand |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CVODE-50` | CVODE | 50 / 50 | **3.09 s** | **75.0%** | **65.0%** | **50.0%** | 86.7% (26/30) | 87.6% / 12.0% |
| `PFODE-Heun-25` | PFODE-Heun | 25 / 25 | 1.64 s | 7.5% | 2.5% | 5.0% | 100.0% (3/3) | 65.0% / 34.2% |
| `PFODE-Heun-50` | PFODE-Heun | 50 / 50 | 3.13 s | 25.0% | 15.0% | 7.5% | 90.0% (9/10) | 74.2% / 25.4% |
| `CVODE-500` | CVODE | 500 / 500 | 28.84 s | **70.0%** | **67.5%** | **52.5%** | **96.4%** (27/28) | 81.3% / 18.2% |
| `PFODE-Heun-500` | PFODE-Heun | 500 / 500 | 30.53 s | 60.0% | 55.0% | 40.0% | 95.8% (23/24) | **77.3% / 22.3%** |

These controlled results clearly disentangle **step budget** from **solver choice**:
1. **Effect of step budget**: Moving from 50 to 500 steps increases structural diversity (`86.7% → 96.4%` for `CVODE`) and β-strand representation (`12.0% → 18.2%` for `CVODE`). For `PFODE-Heun`, increasing steps from 25–50 to 500 is critical (`7.5% / 25.0% → 60.0%` at `scTM ≥ 0.50`; `5.0% / 7.5% → 40.0%` at `scRMSD ≤ 2.0 Å`) because the released `heun_step_SO3` implementation applies a conservative per-step rotational trust-region cap (`theta_max = 6.5°/step`), which bottlenecks $\mathrm{SO}(3)$ convergence at ≤50 steps.
2. **Effect of solver at matched compute (500 steps, ~29–31 s/backbone)**: `CVODE-500` achieves higher refoldability than `PFODE-Heun-500` (`70.0%` vs. `60.0%` at `scTM ≥ 0.50`; `52.5%` vs. `40.0%` at `scRMSD ≤ 2.0 Å`) at nearly identical cluster diversity (`96.4%` vs. `95.8%`), whereas `PFODE-Heun-500` shifts secondary-structure balance toward higher β-strand content (`22.3%` vs. `18.2%`) and reduced α-helical bias (`77.3%` vs. `81.3%`).
3. **Compute–quality Pareto frontier**: When fast inference is prioritized, `CVODE-50` (`3.09 s/backbone`, **9.3× faster** than 500 steps) retains high refoldability (`75.0%` at `scTM ≥ 0.50`, `50.0%` at `scRMSD ≤ 2.0 Å`), outperforming `PFODE-Heun-50` at the exact same wall-clock budget.

We have revised §3.1 and Discussion accordingly so that all claims regarding `PFODE-Heun` vs. `CVODE` strictly reflect these matched-step and matched-NFE findings.

---

### Major Comment 4: Strengthen the interpretation of the SPR measurements.
> *Please provide the available raw reference and sample-channel data and, where feasible, include appropriate reference-surface and off-target controls or an orthogonal binding assay. Please retain the distinction between concentration-dependent responses, bounded apparent fits, and confirmed target-specific binding.*

**Response**:  
We have exported all 19 soluble constructs' multi-concentration time-series SPR sensorgrams from the original instrument workbook into clean, open-format UTF-8 CSV files (`data_release/wetlab/spr_raw/sensorgrams_csv/*.csv`), alongside the three-window stability audit tables (`SPR_KD_summary_three_windows_{10,50}um.csv`, `SPR_KD_final_by_construct.csv`) and a complete 19-panel supplementary figure (**SI Fig. S_SPR19**).

We state transparently in both the main text (§3.4, Discussion) and figure captions that raw unsubtracted Fc1 reference-surface and off-target negative-control channels were not archived in the exported experimental records. Accordingly, we strictly preserve the three-tier distinction requested by the reviewer throughout the revised manuscript: (i) observed concentration-dependent SPR sensorgram responses, (ii) conservative steady-state **apparent** $K_\mathrm{D}$ fits (graded High/Medium/Low confidence across concentration-window sensitivity checks), and (iii) confirmed target-specific binding, which we explicitly identify as a limitation requiring orthogonal solution-phase or negative-control assays in future work.

---

### Major Comment 5: Clarify the thermal-denaturation analysis.
> *Please explain the fitting criteria and uncertainty for the reported values and indicate which curves support a bounded melting temperature. Where the transition is incomplete within the measured range, please report the result accordingly rather than presenting a precise value without qualification.*

**Response**:  
We reanalyzed all 19 raw Chirascan 222 nm thermal denaturation CSV files (20–90 °C; `scripts/reproduce/analyze_tm_rigorous.py`) and also corrected a protocol typo in **SI §J.10.2** where the temperature ramp rate was stated as `2 °C min⁻¹` whereas all 19 instrument file headers record **`1 °C min⁻¹`** (351 temperatures from 20 to 90 °C).

Each curve was evaluated with both a linear thermal-drift null model and an unconstrained four-parameter two-state logistic model, reporting 95% confidence intervals (from the fit covariance matrix), $R^2_{\text{logistic}}$ vs. $R^2_{\text{linear}}$, transition amplitude ($\Delta\mathrm{CD}_{222}$), and fraction of native 222 nm ellipticity retained at 90 °C (`data_release/wetlab/tm_rigorous_analysis.csv` and **SI Fig. S_Tm19**). A **bounded cooperative $T_m$** is reported only when $30 \le T_m \le 83\,^\circ\mathrm{C}$, $R^2_{\text{logistic}} \ge 0.90$, $R^2_{\text{logistic}} - R^2_{\text{linear}} \ge 0.08$, 95% CI half-width $\le 5.0\,^\circ\mathrm{C}$, $\Delta\mathrm{CD} \ge 1.5\ \mathrm{mdeg}$, and $\ge 85\%$ of the fitted transition completes by 90 °C:
1. **Bounded cooperative $T_m$ (3 constructs)**: `7RBY-75` ($64.7 \pm 0.1\,^\circ\mathrm{C}$, $R^2 = 0.9992$), `7RBY-94` ($73.8 \pm 1.3\,^\circ\mathrm{C}$, $R^2 = 0.9706$), and `7RBY-40` ($81.3 \pm 0.6\,^\circ\mathrm{C}$, $R^2 = 0.9588$).
2. **Incomplete high-temperature unfolding onset (`>85–90 °C`, 4 constructs)**: `5O45-28` (previously listed as `83.2 °C`; unconstrained fit diverges above 150 °C due to absence of an upper plateau), `VE1`, `VE4`, and `VE12`.
3. **Thermally stable α-helices (`>90 °C`, no cooperative unfolding observed $\le 90\,^\circ\mathrm{C}$, 5 constructs)**: `5O45-18` (86.6% retained at 90 °C), `5O45-50` (85.7%), `7RBY-34` (77.3%), `7RBY-81` (82.6%, $R^2_{\text{linear}} = 0.9869$; previously listed without qualification as `78.9 °C`), and `VE9` (89.2%).
4. **Not detected at 222 nm (β-sheet constructs, 7 constructs)**: `VE3`, `VE5`, `VE6`, `VE7`, `VE8`, `VE10`, and `VE11`.

**Figure 5E** and **SI Fig. S_Tm19** have been completely redrawn to reflect this rigorous classification.

---

### Major Comment 6: Provide the materials needed to reproduce the central results.
> *Please make the relevant code, trained weights, configurations, benchmark outputs, sequences, and processed experimental data accessible for review. Please also provide the crystallographic deposition information and coordinates needed to reproduce the complete-assembly comparison, or state their availability and release status clearly.*

**Response**:  
All code, configurations, reproduction scripts, and processed experimental datasets have been cleaned, verified end-to-end across all seven generation modes plus ProteinMPNN/ESMFold evaluation (`scripts/smoke_test_all.sh`), and published on GitHub (`https://github.com/JoreyYan/Originflow`) with an archival snapshot and trained model weights (`weight/*.ckpt`) deposited on Zenodo (DOI: `[INSERT_ZENODO_DOI]`). Specifically, `data_release/` now contains:
- `crystal_C42/`: Complete 2.70 Å crystallographic coordinates, mmCIF, and reflection data (`OriFlow-C42_refine_31.{pdb,cif,mtz}`, matching SI Table 9 exactly: $P\,2_1\,2_1\,2$, $a=77.292$, $b=41.332$, $c=47.930\ \text{Å}$, 96.08% completeness, $R_{\text{work}}/R_{\text{free}} = 0.2417/0.3429$) alongside the design model `c4_2_design.cif` (`[INSERT_PDB_ACCESSION_OR_RELEASE_NOTE]`);
- `binders_20/`: All 20 binder design PDBs (including `7rby_94.pdb`) and a complete manifest (`binder_panel_20_manifest.csv`) with sequences, target sequences, corrected residue lengths (fixing swapped `5O45-28`/`5O45-50` lengths and `7RBY-94` length in SI Table 7), and AlphaFold3 scores;
- `wetlab/`: All 20 raw CD spectra, 19 raw Tm CSVs + rigorous refitting summary, and all 19 clean SPR sensorgram CSVs + affinity tables;
- `unconditional_benchmark/`, `motif_and_ss/`, and `mmpbsa/`: Complete benchmark CSVs and plotting scripts (`scripts/reproduce/`).

---

### Minor Comments 7–10
- **Minor #7**: Corrected `"SARC-CoV-2 RBD"` to **`"SARS-CoV-2 RBD"`** in the redrawn **Figure 5D**, **SI Fig. S_SPR19**, and throughout the text.
- **Minor #8**: Standardized all software and model names (`OriginFlow`, `RFdiffusion`, `FoldFlow2`, `FrameFlow2`, `Genie2`, `Chroma`, `ProteinMPNN`, `ESMFold`, `AlphaFold3`) across the manuscript, SI, and all redrawn figures.
- **Minor #9**: Audited and updated the entire reference list (`references_cleaned.bib`) for consistent capitalization (e.g., `{AlphaFold} 3`, `{ProteinMPNN}`, `{RFdiffusion}`, `{SE(3)}`), complete journal/conference venues (e.g., *Nature* 630:493–500 for AlphaFold 3; ICML 2024 for FoldFlow2; ICLR 2023 for Flow Matching; ICML 2023 for FrameDiff; TMLR 2024 for Yim et al. 2024), and uniform formatting.
- **Minor #10**: Redrew all data figures with uniform legible fonts, standardized units (`Å`, `°C`, `°C min⁻¹`, `µM`, `mdeg`, `RU`), consistent abbreviations (`scTM`, `scRMSD`, `pLDDT`, `RMSD`, `apparent K_D`), and accessibility alt-text beneath each figure legend.

---

## Response to Reviewer 2

### Comment 1: Interface compatibility in binder and symmetry design, and exact symmetry sampling equations.
> *Can the model generate compatible protein interfaces? What part of the protein interface universe has the model learned, and what part can it generate? After predicting sequence according to the designed binder or symmetry protein, how many of them interact as expected? Additional equations would help clarify how symmetry constraints are incorporated into the sampling process.*

**Response**:  
We thank Reviewer 2 for this insightful question and have expanded **Methods §2.1**, **Results §3.3**, and **SI Section D** to address both interface compatibility and the exact symmetry formulation:

1. **Interface universe learned and quantitative sequence-to-complex compatibility**:
   - OriginFlow learns oligomeric subunit–subunit interfaces from 29,899 high-resolution homomeric assemblies (`metadata_homoer.csv`, spanning $C_n$ and $D_n$ point groups) and heteromeric protein–protein binding interfaces from 7,349 curated multi-chain complexes (`merged_binder_file.pkl`, including 2,852 PDBbind complexes).
   - **Symmetric oligomers**: Across our ProteinMPNN sequence-designed cyclic/dihedral oligomer panel (`C3/C4/C6/C8`, `data_release/motif_and_ss/symmetry_designs/`), AlphaFold3 multi-chain refolding yields **`21/21` (100%)** complexes with `ipTM ≥ 0.80` (mean `ipTM = 0.883`, mean `pTM = 0.889`), confirming that the generated subunit geometries form self-complementary interfaces upon sequence design. Experimentally, the 2.70 Å crystal structure of the $D_2$ homotetramer `C42` confirms atomic-accuracy assembly (`0.63 Å` complete-assembly Cα RMSD).
   - **Target-conditioned binders**: Across the three structurally diverse targets (`PD-L1`, `SARS-CoV-2 RBD`, `VEGF-A`), OriginFlow generates compatible interfaces spanning pure α-helical bundles, β-sheet sandwiches/barrels, and mixed α/β folds; the 20 experimentally tested designs achieve AlphaFold3 complex `ipTM = 0.71–0.91` (`pTM = 0.80–0.91`), with 19/20 expressing solubly and displaying concentration-dependent SPR responses.

2. **Exact mathematical formulation of symmetry-constrained sampling (correcting §2.1)**:  
   In our original §2.1, the phrase *"deviation ... provides a guidance term"* was imprecise. In the actual implementation (`data/interpolant.py`, `hybrid_Complex_sym_sample`, lines 2473–2620; `models/symmetry.py`, `SymGen.apply_symmetry`), OriginFlow enforces point-group symmetry via an **explicit hard group-symmetrization projection** $\mathcal{S}_G$ applied at every integration step.

   Specifically, for a target point group $G = \{g_1, \dots, g_K\} \subset \mathrm{SO}(3)$ ($g_1 = I$, $K = |G|$ subunits, asymmetric unit length $L_{\text{asu}}$), let $X^{\mathrm{bb}} = [X^{(1)}, \dots, X^{(K)}] \in \mathbb{R}^{(K L_{\text{asu}}) \times 3 \times 3}$ denote the $(N, C_\alpha, C)$ backbone coordinates reconstructed from rigid frames $(x, R)$ via $\mathcal{A}(x, R)$. The hard symmetrization operator replicates the centered first asymmetric unit across all group elements:
   $$\mathcal{S}_G(X^{\mathrm{bb}}) = \left[g_1 \tilde{X}^{(1)},\; g_2 \tilde{X}^{(1)},\; \dots,\; g_K \tilde{X}^{(1)}\right], \qquad \tilde{X}^{(1)} = X^{(1)} - \bar{x}_G.$$
   At each step $t_m \to t_{m+1} = t_m + \Delta t$:
   1. Predict clean frames: $(\hat{x}_1, \hat{R}_1) = f_\theta(x_{t_m}, R_{t_m}, t_m)$;
   2. Symmetrize the predicted endpoint: $\tilde{X}_1^{\mathrm{bb}} = \mathcal{S}_G(\mathcal{A}(\hat{x}_1, \hat{R}_1))$, $(\tilde{x}_1, \tilde{R}_1) = \mathcal{A}^{-1}(\tilde{X}_1^{\mathrm{bb}})$;
   3. Integrate on $\mathrm{SE}(3)$:
      $$x'_{t_{m+1}} = x_{t_m} + \Delta t \frac{\tilde{x}_1 - x_{t_m}}{1 - t_m}, \qquad R'_{t_{m+1}} = \exp_{R_{t_m}}\!\left(\Delta t\, c(t_m)\,\log_{R_{t_m}}(\tilde{R}_1)\right);$$
   4. Re-project the updated state onto the symmetric manifold:
      $$(x_{t_{m+1}}, R_{t_{m+1}}) = \mathcal{A}^{-1}\!\left(\mathcal{S}_G\!\left(\mathcal{A}(x'_{t_{m+1}}, R'_{t_{m+1}})\right)\right).$$
   These equations have been added directly to **Methods §2.1** and **SI Section D**.

---

### Comment 2: Figures and presentation.
> *(1) The description of Fig. 2D appears to differ slightly from the plotted results.*  
> *(2) There appears to be a minor labeling error in Fig. 3A. Proflow should be OriginFlow?*  
> *(3) Supplementary Page 4: sentence below SDE starts with ","; f_t = d ln(α_t)/dt with α_t = t gives +1/t whereas subsequent derivation uses -1/t.*

**Response**:  
We thank Reviewer 2 for spotting all three issues; each has been verified and corrected:
1. **Fig. 2D text–plot alignment**: Verified against `data_release/unconditional_benchmark/fig2d_verified_comparison.csv`: at `scTM ≥ 0.50`, `FoldFlow2` (79.2%) and `RFdiffusion` (77.9%) indeed exceed `OriginFlow` (CVODE: 70.8%; PFODE-Heun: 61.7%). OriginFlow surpasses `FoldFlow2` and `FrameFlow2` at stricter fidelity thresholds (`scTM ≥ 0.65–0.90`, e.g., 57.8% vs. 18.3% and 6.3% at `scTM ≥ 0.80`). We have rewritten §3.1 accordingly and redrawn **Figure 2D–G** with explicit sample sizes and the `scTM ≥ 0.65` crossover indicated.
2. **Fig. 3A label**: Fixed `"Proflow"` → **`"OriginFlow"`** (and also fixed the PDB ID typo `"6ezx"` → **`"6EXZ"`**) in both the underlying table (`motif_17_summary.csv`) and the redrawn **Figure 3A**.
3. **SI Page 4 formatting and $f_t$ sign error**: We removed the stray leading comma `", If a..."` and corrected the sign error from $f_t = -1/t$ to **$f_t = +1/t$**. Verification against our codebase (`data/interpolant.py`, line 1270: `f = trans_t / t`) confirms that the implementation already used the correct $+1/t$ drift (giving negative increment $(+x_t/t)\Delta t$ under reverse-time integration $\Delta t < 0$, with $g_t^2 = -2\alpha_t\sigma_t\frac{d}{dt}(\sigma_t/\alpha_t) = \frac{2(1-t)}{t} > 0$). We have clarified the forward ($t: 0 \to 1$) vs. reverse-time ($\Delta t < 0$) sign conventions explicitly in SI Page 4.
