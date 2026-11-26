# PeptiDIA paper: analysis scripts (revised manuscript)

These are the scripts that produced the results of the revised PeptiDIA manuscript
(November 2026). They are kept as they were run, so
they contain the paths of our analysis machine (`/home/jordano/...`) and expect the
DIA-NN outputs described below. They document exactly what was done; the PeptiDIA tool
itself (`src/peptidia/`) implements the same protocol for users (see the main README).

Data: raw files and DIA-NN outputs for the six tissues are in ProteomeXchange
**PXD079315**; the Orbitrap Astral HeLa dilution series is **PXD064564**. DIA-NN 2.2.0
was used for all searches (exact commands: Supporting Information, Table S1).

## What changed in this revision

All results now use the **separation of training and test peptides**: each test
peptide is scored by a model whose training data contain no peptide with the same
sequence, protein group, gene or UniProt accession, and no peptide containing it or
contained in it (modifications removed, I = L). In practice the peptide families of each
held-out sample are dealt into five folds, and each fold is scored by a model trained
without any of its families. The score threshold for each target reference-discordance
rate (RDR) is chosen from the training samples' candidates scored the same way, as the
largest top-ranked set whose RDR is at or below the target. PeptiDIA is applied in the
same way to library-free, match-between-runs (MBR) and empirical-library searches.

## Scripts and the results they produce

| Manuscript item | Scripts (in `scripts/`) |
|---|---|
| Main grid: all searches, within- and cross-tissue models, 20%/50% FDR candidates, targets 1/2/5/10% (Table 1, Figure 3, Tables S6-S8, Figure S2, Figure S4) | `strict_final_runner.py` (run by `strict_v3_queue.sh`), with `strict_model_eval.py` (model), `validated_calibration.py` (threshold rule, sequence containment), `gene_disjoint_test.py` (peptide families), `final_standard_routes.py` (search plan), `paper_tables.py`, `reproducible_model_api.py`, `stable_api.py`; collected by `strict_aggregate.py` and `r2/r2_common.py`, `r2/r2_tables.py`, `r2/r2_numbers.py` |
| MBR searches | `run_mbr_tissue.sh` |
| Empirical-library searches (library from the other donors' long-gradient runs, per held-out donor) | `final_standard_routes.py` |
| Figure 2 (maximum recovery potential) | `r2/draft_figures.py`, `r2/r2_fig_inputs.py` |
| Figure 3 | `r2/draft_figure3_portrait.py` |
| Figure 4, Table S19 (feature importance) | `r2/draft_figure4_importance_bars_grid.py`, `r2/r2_importance_by_search.py`, `r2/r2_plot_figure5.py` |
| Tables 1-3 (images) | `r2/r2_main_tables_latex.py` |
| Figure S1 (four classifiers) | `r2/classifier_comparison_strict.py`, `r2/plot_figure_s2_classifiers.py` |
| Figure S2 (per tissue, paired t-tests) | `r2/draft_figureS2_three_searches.py` |
| Supplementary tables from the grid and the derived results (Tables S4, S6-S8, S10, S12, S13, S16, S17, S19, S20) | `r2/r2_tables.py` |
| Figure S3 and per-tissue recovery potential | `r2/draft_figureS3_potential_per_tissue.py` |
| Figure S4 (measured vs target RDR) | `r2/draft_figureS_calibration_combined.py` |
| Table S5 (with and without the separation) | `r2/r2_noseparation_table.py`, `r2/r2_si_extra_tables.py` |
| Table S9, Table S18 (searches combined) | `r2/r2_combined_searches_peptides.py`, `r2/protein_groups_combined_searches.py` |
| Table S10 (raising the DIA-NN q-value threshold), Tables S16-S17 (protein-group evidence), Table 2 left / Table S13 (peptide quantities): computed by | `strict_derived.py`, `r2/r2_quant_incremental.py` |
| Table 2 right (protein quantification) | `r2/strict_protein_quant.py` |
| Table S11 (entrapment) | `run_entrapment.sh`, `run_entrapment_tissue.sh`, `run_entrapment_mbr.sh`, `strict_followup.py`, `entrapment_validated.py`, `entrapment_annotation_policy.py`, `fix_entrap_headers.py` |
| Table S12 (DIA-NN decoys) | `decoy_route_searches.sh`, `decoy_route_commands.py`, `strict_decoy_consistent.py`, `strict_decoy_routes.py`, `strict_decoy_routes_summary.py` |
| Figure S5, Table S14 (abundance of added peptides) | `r2/r2_quant_three_searches.py` |
| Figure S6, Table S15 (Quantity.Quality) | `r2/r2_qq_qvalue.py` |
| Figure S7 (SHAP) | `r2/r2_plot_figure_s7_searches.py` |
| Table 3, Table S20 (Orbitrap Astral dilution series) | `strict_dilution.py` |
| Table S21 (MSFragger-DIA adapter) | `strict_msfragger.py`, `strict_msfragger_fdr_pool.py`, `strict_msfragger_standalone.py`, `strict_msfragger_beyond_diann.py`, `msfragger_loo.py` |
| Platt scaling and isotonic regression (Methods, Model Score) | `strict_platt_check.py`, `strict_isotonic_compare.py` |

Other helpers imported by these scripts: `master_results.py`, `paper_protocol_gene_disjoint.py`,
`pooled_oof_validated.py`.

## Environment

Python 3.10, XGBoost 3.0.2, scikit-learn 1.6.1, pandas, NumPy, SHAP; NVIDIA A100 GPU.
XGBoost parameters: Table S3 (600 trees, depth 8, learning rate 0.1, subsample 0.8,
colsample_bytree 0.6, reg_lambda 1.5, min_child_weight 3). GPU training is not bit-for-bit
deterministic, so reruns can differ slightly from the published numbers.
