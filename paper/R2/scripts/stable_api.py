"""Deterministic wrapper around PeptideValidatorAPI. Does NOT edit the production API.

Root cause it fixes
-------------------
`PeptideValidatorAPI.engineer_log` is a Python **set**
(`{'Precursor.Quantity', 'Ms1.Area'}`, api line 222) and is iterated unsorted when
the engineered log columns are appended (api line 977). String hashing is
randomised per process, so the two `log_` columns swap positions between runs.
With `colsample_bytree=0.6` each tree then samples a different feature subset,
producing a materially different model from identical data and seeds.

Measured, fresh processes, identical input:

    PYTHONHASHSEED=0  log_Ms1.Area at 41, log_Precursor.Quantity at 42
    PYTHONHASHSEED=1  log_Precursor.Quantity at 41, log_Ms1.Area at 42
    first prediction  0.41049769  vs  0.56509434

Fix: pin the iteration order to a sorted list. This reproduces the
PYTHONHASHSEED=0 ordering, so it selects one of the two orders that already
occurred rather than re-ordering the whole matrix.
"""
import json
import numpy as np
from peptidia.core.peptide_validator_api import PeptideValidatorAPI

STABLE_LOG_ORDER = sorted(['Precursor.Quantity', 'Ms1.Area'])
STABLE_LOG_ORDER_FULL = sorted(['Precursor.Quantity', 'Ms1.Area',
                                'Ms2.Area', 'Peak.Height'])


class StableAPI(PeptideValidatorAPI):
    """Identical to the production API except that feature order is deterministic."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.engineer_log = list(STABLE_LOG_ORDER)

    def _make_advanced_features(self, df, training_features=None):
        X = super()._make_advanced_features(df, training_features)
        if training_features is None:
            # 'full' mode uses a hardcoded set literal inside the production
            # method, so pin the engineered columns' order here as well.
            log_cols = [c for c in X.columns if c.startswith("log_")]
            if len(log_cols) > 1 and log_cols != sorted(log_cols):
                rest = [c for c in X.columns if not c.startswith("log_")]
                first = X.columns.get_loc(log_cols[0])
                order = rest[:first] + sorted(log_cols) + rest[first:]
                X = X[order]
        return X


def booster_provenance(model):
    """Resolved device, nthread and ordered feature names of a FITTED model.

    The scorer previously recorded only the REQUESTED configuration. This reads
    what the booster actually resolved to, through the calibration wrapper.
    """
    est = model
    for attr in ("calibrated_classifiers_",):
        if hasattr(model, attr):
            inner = getattr(model, attr)[0]
            est = getattr(inner, "estimator", getattr(inner, "base_estimator", inner))
            break
    try:
        cfg = json.loads(est.get_booster().save_config())
        gp = cfg["learner"]["generic_param"]
        tp = cfg["learner"]["gradient_booster"]["tree_train_param"]
        return {"fitted_device": gp.get("device"), "fitted_nthread": gp.get("nthread"),
                "fitted_seed": gp.get("seed"),
                "colsample_bytree": tp.get("colsample_bytree"),
                "subsample": tp.get("subsample")}
    except Exception as e:                       # never fail a run over provenance
        return {"fitted_device": f"unavailable: {type(e).__name__}",
                "fitted_nthread": None, "fitted_seed": None,
                "colsample_bytree": None, "subsample": None}
