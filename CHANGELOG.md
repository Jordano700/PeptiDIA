# Changelog

## 1.1 (November 2026): second revision of the PeptiDIA paper

The tool now follows the validation protocol of the revised manuscript.

- **Threshold choice.** The score threshold for each target reference-discordance rate
  (RDR) is chosen from the training samples' candidates only (peptides beyond each
  training sample's own 1% FDR list). Each candidate is scored by a model trained without
  its peptide family: no peptide with the same sequence, protein group, gene or UniProt
  accession, and no peptide containing it or contained in it (five folds over families).
  The threshold is the lowest score of the largest top-ranked set whose RDR is at or below
  the target. Previously, thresholds came from three random folds of all training rows
  (including the 1% lists) and were the ones closest to the target.
- **Benchmarking on a held-out sample.** In the training mode, the test sample's
  candidates are now scored the same way (`separate_test_peptides=True`), so the reported
  gains do not rely on peptides or proteins seen in training. The saved model is still
  trained on all training rows, for use on new data.
- **Scores.** Raw XGBoost scores are converted with Platt scaling (previously isotonic
  regression). The conversion keeps the ranking, so it does not change which peptides are
  accepted.
- **Features.** `Precursor.Lib.Index` is always excluded (86 features).
- **CLI.** Uses the published XGBoost parameters (Table S3), like the web app.
- **Training RDR level.** By default the model is trained on the same candidate pool
  (20% or 50% FDR) as the test data.
- **Pre-trained cross-tissue model.** Retrained on all six tissues (50% FDR candidates)
  with the rules above; it now ships with its thresholds for the 1%, 2%, 5% and 10% targets.
- **Paper scripts.** `paper/R2/` contains the analysis scripts of the revised manuscript.
