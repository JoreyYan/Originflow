# Manuscript & Supplementary Information Revision Checklist (`BIOINF-2026-3013`)

Every item below maps a verified audit finding or reviewer comment directly to the exact manuscript/SI location and concrete replacement text.

---

## Part A: Main Manuscript Edits (Submit WITH Track Changes / Red Highlighting)

1. **Introduction (p. 2, line ~202) & Methods §2.2 (p. 3, lines ~418–420) — Remove erroneous temporal-separation claim (Reviewer 1 Major #1)**
   - **Delete**: *"test motif scaffolding on a temporally separated benchmark"* and *"Motif scaffolding used 17 benchmark structures released after the training-data cutoff, providing temporal separation from the base training set."*
   - **Replace with**: *"Motif scaffolding was evaluated on the standard 17 unique-PDB benchmark compiled from Watson et al. (2023) (deposition dates 1993–2021). Because OriginFlow's training corpus uses an RCSB PDB snapshot cut off in June 2023 (latest deposition 2023-06-11), these classic motif structures are not temporally held out; we therefore report complete PDB- and sequence-level overlap checks in SI Table S_Overlap and highlight performance on strictly non-overlapping targets (`5TRV`, `5WN9`, `1QJG`, and `1BCF` in the base set), following Watson et al. (2023)."*

2. **Methods §2.1 (p. 2, lines ~274–278) — Replace imprecise symmetry wording with exact hard-projection equations (Reviewer 2 Comment 1)**
   - **Delete**: *"deviation between the current prediction and the surrogate provides a guidance term for the next update."*
   - **Replace with**: Explicit hard group-symmetrization projection operator $\mathcal{S}_G$ applied twice per Euler step: first to the predicted clean backbone $\tilde{X}_1^{\mathrm{bb}} = \mathcal{S}_G(\hat{X}_1^{\mathrm{bb}})$ before computing the $\mathrm{SE}(3)$ update, and again to the updated state $X_{t+\Delta t}^{\mathrm{bb}} = \mathcal{S}_G(X'^{\mathrm{bb}}_{t+\Delta t})$ (exact equations provided in `RESPONSE_TO_REVIEWERS.md` under Reviewer 2 Comment 1).

3. **Methods §2.2 (Unconditional benchmark settings) — Disclose exact sample sizes & unified evaluation protocol (Reviewer 1 Major #1 & Reviewer 2 Comment 2(1))**
   - Clarify exact sample counts in Fig. 2D (`OriginFlow CVODE`: `n = 360`; `OriginFlow PFODE-Heun`: `n = 240`; `RFdiffusion`, `Genie2`, `FoldFlow2`, `FrameFlow2`: `n = 240` each; `Chroma`: `n = 260`) and matched `n = 240` presampling for diversity (Fig. 2E) and CATH-S40 novelty (Fig. 2G), all evaluated with identical `ProteinMPNN` (8 sequences/backbone) and original `ESMFold` (`esmfold_v1`, Lin et al., 2023).

4. **Results §3.1 (Fig. 2D description) — Align text strictly with plotted Fig. 2D curves (Reviewer 2 Comment 2(1))**
   - **Delete** the inaccurate claim that at `scTM ≥ 0.50` OriginFlow outperforms `FoldFlow2`.
   - **Replace with**: *"At the permissive `scTM ≥ 0.50` threshold (`pLDDT ≥ 70`, 40–590 aa), `FoldFlow2` (79.2%) and `RFdiffusion` (77.9%) achieve higher overall designability than `OriginFlow` (CVODE: 70.8%; PFODE-Heun: 61.7%), whereas `OriginFlow` exceeds `FrameFlow2` (66.7%) and `Chroma` (58.1%). Notably, as structural fidelity requirements tighten (`scTM ≥ 0.65–0.90`), `OriginFlow` surpasses `FoldFlow2` and `FrameFlow2` by large margins (e.g., at `scTM ≥ 0.80`: 57.8% vs. 18.3% and 6.3%; at `scTM ≥ 0.90`: 38.9% vs. 0.0% and 0.0%), retains higher designability at 590 aa (40.0% vs. 15.0% for `RFdiffusion`/`Chroma` and 2.3% for `Genie2`), and yields the highest novel-fold ratio against CATH-S40 across all coverage cutoffs (29.2% at 50% query coverage, matched `n = 240`)."*

5. **Results §3.1 (Sampler vs. Step Budget) — Incorporate controlled 2×2 + Matched-NFE ablation results (Reviewer 1 Major #3)**
   - Insert exact table/summary from `data_release/unconditional_benchmark/sampler_ablation_2x2/sampler_ablation_summary.csv` and reference new `SI Fig. S_Sampler`.

6. **Results §3.2 (Motif Scaffolding & Joint Motif+SS) — Fix denominators & `1MM9` rate (Reviewer 1 Major #2)**
   - **Delete**: *"Across 100 samples per motif ... 19.7%, 12.5%, and 2.0%"*.
   - **Replace with**: *"Joint motif and secondary-structure conditioning was evaluated across 100 samples per secondary-structure specification (1,600 total designs), yielding pooled success rates (`pLDDT > 70` and motif backbone `RMSD < 2.0 Å`) of `19.7%` for `1CLL` (`59/300` across 3 specifications; `56/300 = 18.7%` at `RMSD < 1.0 Å`), `12.5%` for `1YCR` (`75/600` across 6 specifications), `1.0%` for `1MM9` (`2/200` across 2 specifications; correcting a typographical error of `2.0%` in the original submission), and `0.0%` for the challenging β-sandwich control `1FNA` (`0/500` across 5 specifications)."*
   - Reference full 17-motif per-task counts + full-scaffold `scTM`/`scRMSD` consistency table (`motif17_full_summary_with_scaffold_sc.csv`).

7. **Results §3.3 (Symmetry & Binder Interface Compatibility) — Add quantitative interface recovery metrics (Reviewer 2 Comment 1)**
   - Report AlphaFold3 oligomer interface compatibility (`21/21` designed C3/C4/C6/C8 oligomers reach `ipTM ≥ 0.80`, mean `ipTM = 0.883`, `pTM = 0.889`) and designed binder complex confidence (`ipTM = 0.71–0.91` across the 20 experimentally tested constructs spanning α-helical, β-sheet, and mixed α/β folds).

8. **Results §3.4 (Biophysical Validation: Tm & SPR) — Rigorous Tm classification & conservative SPR framing (Reviewer 1 Major #4 & #5)**
   - Replace unqualified `Tm` point estimates (such as `5O45-28: 83.2 °C` and `7RBY-81: 78.9 °C`) with the 4-category classification (`tm_rigorous_analysis.csv`):
     - **3 bounded cooperative transitions** (4-parameter logistic fit with 95% CI): `7RBY-75` (`64.7 ± 0.1 °C`), `7RBY-94` (`73.8 ± 1.3 °C`), `7RBY-40` (`81.3 ± 0.6 °C`);
     - **4 incomplete high-temperature unfolding onsets (`>85–90 °C`)**: `5O45-28`, `VE1`, `VE4`, `VE12`;
     - **5 thermally stable α-helices (`>90 °C`, 77–89% 222 nm ellipticity retained at 90 °C with near-linear drift)**: `5O45-18`, `5O45-50`, `7RBY-34`, `7RBY-81`, `VE9`;
     - **7 β-sheet constructs (`Not detected at 222 nm`)**: `VE3, VE5, VE6, VE7, VE8, VE10, VE11`.
   - Maintain strict three-tier SPR wording: concentration-dependent responses → bounded apparent steady-state $K_\mathrm{D}$ fits → unverified target specificity (due to unarchived Fc1 reference/off-target channels; all 19 sensorgrams released as open CSVs).

9. **Figures, Captions, Alt-Text, Nomenclature, References (Reviewer 1 Minor #7–#10, Reviewer 2 #2(2), Editorial Office)**
   - Replace main figures with `figures_revised/Fig2_DEFG`, `Fig3`, `Fig4_AC`, `Fig5_DEF` (all fixing `"Proflow"` → `"OriginFlow"`, `"6ezx"` → `"6EXZ"`, `"SARC-CoV-2 RBD"` → `"SARS-CoV-2 RBD"`, and CD 200–260 nm scaling).
   - Add **Alt-text** under every figure legend (copied verbatim from `FIGURE_CAPTIONS_AND_ALTTEXT.md`).
   - Standardize all software names (`OriginFlow`, `RFdiffusion`, `FoldFlow2`, `FrameFlow2`, `Genie2`, `Chroma`, `ProteinMPNN`, `ESMFold`, `AlphaFold3`).
   - Replace bibliography with `references_cleaned.bib`.
   - Update **Availability and implementation** with both `https://github.com/JoreyYan/Originflow` AND the minted **Zenodo Archival DOI** (plus crystallographic PDB accession code or Zenodo release status for `OriFlow-C42_refine_31.{pdb,cif,mtz}`).

---

## Part B: Supplementary Information Edits (Submit CLEAN PDF/Word WITHOUT Track Changes)

1. **SI Page 4 (SDE / PF-ODE derivation — Reviewer 2 Comment 2(3))**:
   - Remove stray leading comma `", If a..."` → `"If $p(x_t \mid x_1) = \mathcal{N}(x_t; \alpha_t x_1, \sigma_t^2 I)$..."`.
   - Fix sign error: with forward interpolation $x_t = t x_1 + (1-t) x_0$ ($\alpha_t = t$, $\sigma_t = 1 - t$, $t \in [0,1]$), $f_t = \frac{d}{dt}\ln \alpha_t = +\frac{1}{t}$ (matching `data/interpolant.py` line 1270 `f = trans_t / t`), and for reverse-time integration ($dt < 0$) the diffusion coefficient satisfies $g_t^2 = -2\alpha_t\sigma_t \frac{d}{dt}(\sigma_t/\alpha_t) = \frac{2(1-t)}{t} > 0$.
2. **SI Section §J.10.2 (CD thermal melt protocol)**:
   - Fix thermal ramp rate from `2 °C min⁻¹` to **`1 °C min⁻¹`** (verified across all 19 Chirascan raw CSV headers: `351 temperatures, from 20 to 90 degrees Celsius in smooth ramp mode at ramp-rate of 1 degrees C per min`).
3. **SI Table 7 (20 experimentally tested binder constructs)**:
   - Fix swapped lengths between `5O45-28` (**61 aa**) and `5O45-50` (**97 aa**), and fix `7RBY-94` length (**32 aa**, not 20 aa) per `data_release/binders_20/binder_panel_20_manifest.csv`.
4. **Add New SI Tables & Figures**:
   - **SI Table S_Overlap**: Training corpus cutoff (June 2023) and exact PDB + sequence overlap audit (`training_cutoff_and_overlap_audit.csv` + 3-pickle 12-mer sequence scan).
   - **SI Table S_Comparators**: Baseline model versions, checkpoints, sample budgets, and unified ProteinMPNN/ESMFold evaluation settings.
   - **SI Fig. S_Sampler & Table S_Sampler**: Controlled 2×2 + Matched-NFE sampler ablation (`SI_Fig_sampler_ablation_2x2.{pdf,png}`).
   - **SI Table S_Motif17 & S_MotifSS**: Per-task 17-motif counts + full-scaffold `scTM`/`scRMSD` consistency + Motif+SS per-specification denominators.
   - **SI Fig. S_Tm19 & Table S_Tm19**: Complete 19-construct thermal melt audit (`SI_Fig_Tm_all19_rigorous.{pdf,png}` + `tm_rigorous_analysis.csv`).
   - **SI Fig. S_SPR19**: Complete 19-construct multi-concentration SPR sensorgrams (`SI_Fig_SPR_all19_sensorgrams.{pdf,png}`).
