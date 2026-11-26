"""Pure audit helpers: tied cutoffs, peptide entities, and sequence exclusion."""
import re
import numpy as np
import pandas as pd


def thresholds(labels, scores, targets):
    y, p = np.asarray(labels), np.asarray(scores, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError('labels and scores must be aligned vectors')
    if not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError('finite scores and binary labels required')
    if not len(y):
        return {t: np.inf for t in targets}
    order = np.argsort(-p, kind='stable')
    p, y = p[order], y[order]
    ends = np.r_[p[:-1] != p[1:], True]
    n = np.arange(1, len(y) + 1)
    error = 100 * (n - np.cumsum(y)) / n
    result = {}
    for t in targets:
        valid = np.flatnonzero(ends & (error <= t))
        result[t] = float(p[valid[-1]]) if len(valid) else np.inf
    return result


def peptide_entities(frame, scores):
    d = frame[['sample', 'Modified.Sequence', 'label']].copy()
    d['score'] = np.asarray(scores)
    keys = ['sample', 'Modified.Sequence']
    if (d.groupby(keys).label.nunique() > 1).any():
        raise ValueError('inconsistent labels within a sample-peptide entity')
    return d.groupby(keys, sort=True, as_index=False).agg(
        label=('label', 'first'), score=('score', 'max'))


def bare_sequence(sequence):
    s = re.sub(r'\([^)]*\)|\[[^]]*\]', '', str(sequence))
    return re.sub('[^A-Z]', '', s).replace('I', 'L')


def substring_overlap(test_sequences, train_sequences):
    """Any contiguous containment, either direction; modifications removed, I/L merged.

    Build substrings only at lengths present on the opposite side. This includes
    internal missed-cleavage sequences, unlike prefix/suffix-only checks.
    """
    tests = [bare_sequence(s) for s in test_sequences]
    train = {bare_sequence(s) for s in train_sequences}
    if '' in train or '' in tests:
        raise ValueError('empty normalized peptide sequence')
    test_lengths = {len(s) for s in tests}
    train_lengths = {len(s) for s in train}
    fragments = set()
    for s in train:
        for k in test_lengths:
            if k <= len(s):
                fragments.update(s[i:i+k] for i in range(len(s)-k+1))
    return np.array([s in fragments or any(
        s[i:i+k] in train for k in train_lengths if k <= len(s)
        for i in range(len(s)-k+1)) for s in tests], dtype=bool)
