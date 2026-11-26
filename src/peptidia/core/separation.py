"""Separation of training and test peptides, threshold selection and score calibration.

These helpers implement the validation protocol described in the PeptiDIA paper:

* Peptides that share a gene, a protein group or a UniProt accession are joined
  into one peptide family.
* Peptides are dealt into folds by family. A peptide is scored by a model whose
  training rows contain no peptide of its family, and no peptide that contains it
  or is contained in it (modifications removed, I and L treated as identical).
* The score threshold for a target reference-discordance rate (RDR) is the
  lowest score of the largest top-ranked set whose RDR is at or below the target.
* Raw XGBoost scores are converted to probabilities with Platt scaling, fitted on
  the separated scores of the training candidates. The conversion preserves the
  ranking, so it does not change which peptides are accepted.
"""
import re
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

FAMILY_COLUMNS = ("Genes", "Protein.Group", "Protein.Ids")


def bare_sequence(sequence) -> str:
    """Peptide sequence without modifications, with I and L treated as identical."""
    s = re.sub(r"\([^)]*\)|\[[^]]*\]", "", str(sequence))
    return re.sub("[^A-Z]", "", s).replace("I", "L")


def peptide_families(frame: pd.DataFrame) -> Dict[str, str]:
    """Map each Modified.Sequence to a family id.

    Peptides sharing a gene (case-insensitive), a protein group or an accession are
    joined. Peptides without any annotation form their own family. The family id is
    the smallest peptide sequence of the family, so it does not depend on row order.
    """
    parent: Dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    cols = [c for c in FAMILY_COLUMNS if c in frame.columns]
    pairs = frame[["Modified.Sequence"] + cols].drop_duplicates()
    for row in pairs.itertuples(index=False):
        pep = f"P::{row[0]}"
        find(pep)
        for col, val in zip(cols, row[1:]):
            if not isinstance(val, str) or not val.strip():
                continue
            if col == "Genes":
                val = val.upper()
            for token in val.replace(",", ";").split(";"):
                token = token.strip()
                if token:
                    union(pep, f"G::{token}")

    members: Dict[str, str] = {}
    for pep in frame["Modified.Sequence"].unique():
        root = find(f"P::{pep}")
        if root not in members or pep < members[root]:
            members[root] = pep
    return {pep: members[find(f"P::{pep}")] for pep in frame["Modified.Sequence"].unique()}


def family_folds(families: pd.Series, n_folds: int, seed: int) -> np.ndarray:
    """Deal families into n_folds folds at random (fixed seed); returns a fold per row."""
    names = sorted(families.unique())
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[i]: j % n_folds for j, i in enumerate(order)}
    return families.map(fold_of).values


def substring_overlap(candidates: Iterable[str], others: Iterable[str]) -> np.ndarray:
    """For each sequence in `candidates`, whether it contains or is contained in any
    sequence of `others` (modifications removed, I/L merged)."""
    tests = [bare_sequence(s) for s in candidates]
    other = {bare_sequence(s) for s in others}
    test_lengths = {len(s) for s in tests}
    other_lengths = {len(s) for s in other}
    fragments = set()
    for s in other:
        for k in test_lengths:
            if k <= len(s):
                fragments.update(s[i:i + k] for i in range(len(s) - k + 1))
    return np.array([
        s in fragments or any(s[i:i + k] in other
                              for k in other_lengths if k <= len(s)
                              for i in range(len(s) - k + 1))
        for s in tests], dtype=bool)


def select_thresholds(labels, scores, targets: List[float]) -> Dict[float, float]:
    """Largest top-ranked set whose RDR (% unconfirmed) is <= target; returns its lowest
    score. Candidates tied at that score are kept. np.inf if no set qualifies."""
    y = np.asarray(labels, dtype=int)
    p = np.asarray(scores, dtype=float)
    if not len(y):
        return {t: np.inf for t in targets}
    order = np.argsort(-p, kind="stable")
    p, y = p[order], y[order]
    ends = np.r_[p[:-1] != p[1:], True]
    n = np.arange(1, len(y) + 1)
    rdr = 100.0 * (n - np.cumsum(y)) / n
    out = {}
    for t in targets:
        valid = np.flatnonzero(ends & (rdr <= t))
        out[t] = float(p[valid[-1]]) if len(valid) else np.inf
    return out


def peptide_level(frame: pd.DataFrame, scores, labels, sample_col: str = "source_method") -> pd.DataFrame:
    """One row per sample and peptide: maximum score over its precursors."""
    d = pd.DataFrame({
        "sample": frame[sample_col].values if sample_col in frame.columns else "sample",
        "peptide": frame["Modified.Sequence"].values,
        "score": np.asarray(scores, dtype=float),
        "label": np.asarray(labels, dtype=int),
    })
    return d.groupby(["sample", "peptide"], sort=True, as_index=False).agg(
        score=("score", "max"), label=("label", "max"))


def fit_score_calibrator(raw_scores, labels, method: str = "sigmoid"):
    """Fit Platt (sigmoid) or isotonic calibration on separated raw scores."""
    raw_scores = np.asarray(raw_scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if method == "isotonic":
        from sklearn.isotonic import IsotonicRegression
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        cal.fit(raw_scores, labels)
        return cal
    from sklearn.calibration import _SigmoidCalibration
    cal = _SigmoidCalibration()
    cal.fit(raw_scores, labels)
    return cal


def wrap_calibrated(xgb_model, calibrator, X_small, y_small):
    """Return a fitted sklearn CalibratedClassifierCV that applies `calibrator` to the
    raw scores of the already-fitted `xgb_model`.

    Only standard sklearn/xgboost classes are pickled, so saved models load in the
    web app and the CLI like earlier PeptiDIA models.
    """
    import warnings
    from sklearn.calibration import CalibratedClassifierCV
    try:
        # cv="prefit" keeps the saved model loadable with every scikit-learn version the
        # installer allows (1.5-1.7); it is deprecated from 1.6 and removed in 1.8.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            wrapped = CalibratedClassifierCV(xgb_model, method="sigmoid", cv="prefit")
            wrapped.fit(X_small, y_small)
    except (ValueError, TypeError):
        from sklearn.frozen import FrozenEstimator  # scikit-learn >= 1.8
        wrapped = CalibratedClassifierCV(FrozenEstimator(xgb_model), method="sigmoid")
        wrapped.fit(X_small, y_small)
    wrapped.calibrated_classifiers_[0].calibrators[0] = calibrator
    return wrapped
