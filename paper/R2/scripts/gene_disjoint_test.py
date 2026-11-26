#!/usr/bin/env python3
"""
GENE-DISJOINT SPLIT TEST
================================================================================
No training peptide and test peptide may share a protein group or gene
annotation, and neither sequence may be contained in the other (as happens
after a missed cleavage).

This script runs the SAME data two ways and compares them:

  RANDOM   - peptides split at random (train and test share genes freely).
             This is what the published paper effectively does.

  DISJOINT - peptides grouped by gene, groups split, so no gene appears on
             both sides. Peptides that are a prefix/suffix of a training
             peptide (missed cleavages) are also removed from the test set.

Reading the result
------------------
  scores stay similar  -> the model learned real signal, not peptide identity
  scores collapse      -> the model was largely memorising peptides

Genes are grouped with union-find: a peptide mapping to several genes fuses
those genes into one group, so no peptide can straddle the split.

`Precursor.Lib.Index` is excluded by default (it is a deterministic per-peptide
identifier, removed from the revised models).

Usage
-----
  python dev/revision/gene_disjoint_test.py --fdr 20
  python dev/revision/gene_disjoint_test.py --fdr 50 --folds 5
================================================================================
"""

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
warnings.filterwarnings("ignore")

from sklearn.metrics import roc_auc_score  # noqa: E402

from peptidia.core.peptide_validator_api import PeptideValidatorAPI  # noqa: E402
from peptidia.core.dataset_utils import (  # noqa: E402
    get_all_available_methods, get_files_for_configured_method,
)

TISSUES = ["Foie", "Ileon", "Colon", "Artere", "Coeur", "Gras"]
LEAKAGE_FEATURE = "Precursor.Lib.Index"
MIN_PEP_LEN = 7


# ---------------------------------------------------------------- union-find
class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


# ---------------------------------------------------------------- data load
def load_candidates(api, methods, fdr):
    """All ADDITIONAL candidate rows across every sample, labelled per sample.

    'Additional' = present in the relaxed-FDR search but NOT in that sample's
    own 1% FDR baseline, matching the protocol described in the paper.
    """
    frames = []
    for i, m in enumerate(methods, 1):
        baseline = api._load_baseline_peptides(m)
        truth = api._load_ground_truth_peptides(m)
        if not truth:
            print(f"  [{i}/{len(methods)}] {m}: no ground truth, skipped")
            continue
        for f in get_files_for_configured_method(m, fdr):
            df = pd.read_parquet(f)
            df = df[~df["Modified.Sequence"].isin(baseline)].copy()
            if df.empty:
                continue
            df["source_fdr"] = fdr
            df["sample"] = m
            df["label"] = df["Modified.Sequence"].isin(truth).astype(np.int8)
            frames.append(df)
        print(f"  [{i}/{len(methods)}] {m}: {len(baseline):,} baseline peptides excluded")
    return pd.concat(frames, ignore_index=True)


def build_gene_groups(df):
    """Fuse every peptide with all genes/protein groups it maps to. Returns peptide->group id."""
    uf = UnionFind()
    # Protein.Ids is the fallback: ~15% of candidate rows have no Genes/Protein.Group
    # annotation but DO carry a protein accession. Without it those peptides would
    # each become their own group and the split would be weaker than advertised.
    cols = [c for c in ("Genes", "Protein.Group", "Protein.Ids") if c in df.columns]
    pairs = df[["Modified.Sequence"] + cols].drop_duplicates()

    for row in pairs.itertuples(index=False):
        pep = f"P::{row[0]}"
        linked = False
        for val in row[1:]:
            if not isinstance(val, str) or not val.strip():
                continue
            for token in val.replace(",", ";").split(";"):
                token = token.strip()
                if token:
                    uf.union(pep, f"G::{token}")
                    linked = True
        if not linked:                      # unannotated peptide = its own group
            uf.find(pep)

    peptides = df["Modified.Sequence"].unique()
    return {p: uf.find(f"P::{p}") for p in peptides}


def substring_mask(test_peps, train_peps):
    """True where a test peptide is a prefix/suffix of a training peptide, or vice versa.

    Missed cleavages concatenate adjacent tryptic peptides, so the shorter
    sequence is always a prefix or a suffix of the longer one.
    """
    affixes = set()
    for s in train_peps:
        n = len(s)
        for k in range(MIN_PEP_LEN, n + 1):
            affixes.add(s[:k])
            affixes.add(s[n - k:])
    train_set = set(train_peps)

    flagged = []
    for s in test_peps:
        if s in affixes:
            flagged.append(True)
            continue
        n = len(s)
        hit = any(s[:k] in train_set or s[n - k:] in train_set
                  for k in range(MIN_PEP_LEN, n))
        flagged.append(hit)
    return np.array(flagged)


# ---------------------------------------------------------------- evaluation
def peptide_level(df, probs, idx):
    """Aggregate row predictions to one row per (sample, peptide) using max."""
    t = pd.DataFrame({
        "sample": df["sample"].values[idx],
        "pep": df["Modified.Sequence"].values[idx],
        "prob": probs,
        "label": df["label"].values[idx],
    })
    g = t.groupby(["sample", "pep"], sort=False).agg(prob=("prob", "max"),
                                                     label=("label", "first"))
    return g["prob"].values, g["label"].values.astype(bool)


def recovery_at_rdr(probs, labels, threshold):
    sel = probs >= threshold
    tp, fp = int((labels & sel).sum()), int((~labels & sel).sum())
    return tp, (100 * fp / (tp + fp) if tp + fp else 0.0)


def threshold_for(probs, labels, target):
    """Deepest score cutoff whose RDR stays at or below target."""
    order = np.argsort(-probs)
    lab = labels[order]
    tp = np.cumsum(lab)
    n = np.arange(1, len(lab) + 1)
    rdr = 100 * (n - tp) / n
    ok = np.where(rdr <= target)[0]
    return probs[order][ok[-1]] if len(ok) else np.inf


def run_split(api, df, y, groups_arr, folds, label, targets, seed=42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups_arr)
    fold_of = dict(zip(uniq, rng.integers(0, folds, len(uniq))))
    assign = np.array([fold_of[g] for g in groups_arr])

    out = []
    for k in range(folds):
        te = np.where(assign == k)[0]
        tr = np.where(assign != k)[0]
        if len(te) < 100 or len(tr) < 100:
            continue

        train_peps = df["Modified.Sequence"].values[tr]
        test_peps = df["Modified.Sequence"].values[te]

        dropped = 0
        if label == "DISJOINT":
            uniq_test = pd.unique(test_peps)
            bad = set(uniq_test[substring_mask(uniq_test, pd.unique(train_peps))])
            if bad:
                keep = ~pd.Series(test_peps).isin(bad).values
                dropped = int((~keep).sum())
                te = te[keep]
            if len(te) < 100:
                continue

        model, feats = api._train_model(df.iloc[tr], y.iloc[tr], "K-Sweep XGBoost")
        pr_te = model.predict_proba(api._make_advanced_features(df.iloc[te], feats))[:, 1]

        # Thresholds must come from OUT-OF-FOLD predictions on the training portion.
        # In-sample training scores are over-confident, which pushes the calibrated
        # cutoff far too low (a 1% target then lands near 9% on test).
        inner_groups = groups_arr[tr]
        inner_uniq = np.unique(inner_groups)
        inner_fold = dict(zip(inner_uniq, rng.integers(0, 3, len(inner_uniq))))
        inner_assign = np.array([inner_fold[g] for g in inner_groups])
        pr_tr = np.zeros(len(tr))
        for j in range(3):
            i_te = np.where(inner_assign == j)[0]
            i_tr = np.where(inner_assign != j)[0]
            if len(i_te) == 0 or len(i_tr) < 100:
                continue
            m_in, f_in = api._train_model(df.iloc[tr[i_tr]], y.iloc[tr[i_tr]], "K-Sweep XGBoost")
            pr_tr[i_te] = m_in.predict_proba(
                api._make_advanced_features(df.iloc[tr[i_te]], f_in))[:, 1]

        p_tr, l_tr = peptide_level(df, pr_tr, tr)
        p_te, l_te = peptide_level(df, pr_te, te)

        row = {"split": label, "fold": k, "n_train_pep": len(p_tr),
               "n_test_pep": len(p_te), "substring_dropped": dropped,
               "auc": roc_auc_score(l_te, p_te)}
        for t in targets:
            thr = threshold_for(p_tr, l_tr, t)          # calibrated on TRAIN only
            tp, rdr = recovery_at_rdr(p_te, l_te, thr)
            row[f"tp@{t}"] = tp
            row[f"rdr@{t}"] = rdr
            row[f"pct_ceiling@{t}"] = 100 * tp / max(int(l_te.sum()), 1)
        out.append(row)
        print(f"  {label} fold {k}: AUC {row['auc']:.4f} | test peptides {len(p_te):,}"
              + (f" | {dropped:,} rows dropped as missed-cleavage overlap" if dropped else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdr", type=int, default=20, choices=[20, 50])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--targets", type=float, nargs="+", default=[1.0, 5.0])
    ap.add_argument("--keep-lib-index", action="store_true")
    ap.add_argument("--out", default="results/revision")
    args = ap.parse_args()

    api = PeptideValidatorAPI()
    api.feature_selection = {
        "use_diann_quality": True, "use_sequence_features": True,
        "use_ms_features": True, "use_statistical_features": True,
        "use_library_features": True, "feature_mode": "peptidia",
        "excluded_features": (["source_fdr"] if args.keep_lib_index
                              else ["source_fdr", LEAKAGE_FEATURE]),
    }

    methods = sorted(m for m in get_all_available_methods() if m.split("_")[0] in TISSUES)
    print(f"Loading FDR{args.fdr} candidates from {len(methods)} samples "
          f"(Lib.Index {'KEPT' if args.keep_lib_index else 'EXCLUDED'})")
    df = load_candidates(api, methods, args.fdr)
    y = df["label"]
    print(f"\n{len(df):,} candidate rows | {df['Modified.Sequence'].nunique():,} unique peptides"
          f" | {100 * y.mean():.1f}% true")

    pep2grp = build_gene_groups(df)
    gene_groups = df["Modified.Sequence"].map(pep2grp).values
    sizes = pd.Series(list(pep2grp.values())).value_counts()
    multi = sizes[sizes > 1]
    pct_constrained = 100 * multi.sum() / len(pep2grp)
    print(f"{len(sizes):,} gene groups | median size {sizes.median():.0f} | largest {sizes.max():,}")
    print(f"{pct_constrained:.0f}% of peptides sit in a multi-peptide group, i.e. are actually "
          f"constrained by the disjoint split\n")

    rand_groups = df["Modified.Sequence"].values          # random = split by peptide alone
    results = (run_split(api, df, y, rand_groups, args.folds, "RANDOM", args.targets)
               + run_split(api, df, y, gene_groups, args.folds, "DISJOINT", args.targets))

    res = pd.DataFrame(results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / (f"gene_disjoint_fdr{args.fdr}"
                 f"{'_libindex' if args.keep_lib_index else ''}_"
                 f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    res.to_csv(csv, index=False)

    print(f"\n{'=' * 78}\nRESULT  (saved to {csv})\n{'=' * 78}")
    summ = res.groupby("split").mean(numeric_only=True).drop(columns=["fold"]).round(3)
    print(summ.to_string())

    if {"RANDOM", "DISJOINT"} <= set(res.split):
        a = res[res.split == "RANDOM"].auc.mean()
        b = res[res.split == "DISJOINT"].auc.mean()
        print(f"\nAUC  random {a:.4f} -> gene-disjoint {b:.4f}   "
              f"({100 * (b - a) / a:+.1f}%)")
        for t in args.targets:
            ra = res[res.split == "RANDOM"][f"pct_ceiling@{t}"].mean()
            rb = res[res.split == "DISJOINT"][f"pct_ceiling@{t}"].mean()
            print(f"  % of recoverable peptides found at {t}% RDR: "
                  f"{ra:.1f}% -> {rb:.1f}%")
        print("\nSmall drop  => model learned real signal, not peptide identity."
              "\nLarge drop  => model was largely memorising peptides.")


if __name__ == "__main__":
    main()
