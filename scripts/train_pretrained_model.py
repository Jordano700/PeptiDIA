#!/usr/bin/env python3
"""Retrain the bundled cross-tissue model (models/cross_tissue_all).

Trains on all runs listed in models/cross_tissue_all/config.json (six tissues, 50% FDR
candidates) and chooses the thresholds for the 1%, 2%, 5% and 10% target RDR from the
training candidates scored by models trained without their peptide family, as in the
paper. Run from a PeptiDIA folder whose data/ holds the six tissue datasets:

    python scripts/train_pretrained_model.py [--out models/cross_tissue_all]
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.peptidia.core.peptide_validator_api import PeptideValidatorAPI  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(ROOT / 'models' / 'cross_tissue_all'))
    ap.add_argument('--fdr', type=int, default=50, choices=[20, 50])
    a = ap.parse_args()
    out = Path(a.out).resolve()
    config = json.loads((out / 'config.json').read_text())
    targets = [1.0, 2.0, 5.0, 10.0]
    api = PeptideValidatorAPI()
    summary = api.train_for_inference(config['train_methods'], train_fdr=a.fdr,
                                      target_fdr_levels=targets, results_dir=str(out))
    import sklearn
    import xgboost
    config.update({
        'train_fdr_levels': [a.fdr], 'test_fdr': a.fdr, 'target_fdr_levels': targets,
        'feature_selection': dict(api.feature_selection, excluded_features=sorted(api._leakage_guard_columns)),
        'calibration_method': 'sigmoid (Platt)',
        'threshold_rule': 'training candidates beyond each run\'s own 1% list, 5-fold separation by '
                          'peptide family; largest top-ranked set with RDR <= target',
        'thresholds': {str(k): v for k, v in summary['thresholds'].items()},
        'sklearn_version': sklearn.__version__, 'xgboost_version': xgboost.__version__,
    })
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    # keep the metadata free of machine-specific absolute paths
    meta_path = out / 'saved_models' / 'model_metadata.json'
    meta = json.loads(meta_path.read_text())
    meta['model_path'] = 'saved_models/trained_model.joblib'
    meta['features_path'] = 'saved_models/training_features.joblib'
    meta_path.write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    main()
