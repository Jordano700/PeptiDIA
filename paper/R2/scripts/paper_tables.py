#!/usr/bin/env python3
"""
PAPER + SUPPLEMENTARY TABLES, ONE SCRIPT
================================================================================
Regenerates the manuscript's headline numbers under the two protocols it already
uses, and adds two columns:

  WITHIN-TISSUE   leave one biological specimen out; train on the rest of the
                  SAME tissue. (Coeur technical triplicates move together.)
  CROSS-TISSUE    train on the other 5 tissues, test on each specimen of the
                  held-out tissue. This is the deployment claim: no matched
                  reference run for the tissue at hand.

New columns, both protocols:

  in_wl / beyond_wl   Splits what the model rescues by whether the peptide was
                      ever seen in a TRAINING long gradient. A lookup table
                      could do part of the same job, so
                      "beyond_wl_true" is the part of the yield no lookup can
                      reach, and beyond_wl_false is what that costs.
  lookup_*            The trivial baseline made explicit: accept a candidate iff
                      it is on the whitelist. Same candidate pool, no model.
                      This is the competitor to beat, stated as a method.

Everything is per held-out specimen, so the per-sample CSV is supplementary
material and the aggregate is the paper table.

  python dev/revision/paper_tables.py --modes within cross --fdr 50
  python dev/revision/paper_tables.py --modes cross --tissues Foie Colon
================================================================================
"""

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
warnings.filterwarnings("ignore")

from peptidia.core.peptide_validator_api import PeptideValidatorAPI  # noqa: E402
from peptidia.core.dataset_utils import get_all_available_methods  # noqa: E402
from paper_protocol_gene_disjoint import (  # noqa: E402
    bio_sample, fit_with_thresholds, load_rows,
)
from gene_disjoint_test import build_gene_groups, substring_mask  # noqa: E402

TISSUES = ["Foie", "Ileon", "Colon", "Artere", "Coeur", "Gras"]
TARGETS = [1.0, 2.0, 5.0]
LEAKAGE_FEATURE = "Precursor.Lib.Index"

# PAPER    all genes, exactly as published.
# CONTROL  train on gene half A -> test on half A. Same halving as DISJOINT but
#          genes are SHARED, so it isolates the cost of using half the data.
# DISJOINT train on half A -> test on half B, missed-cleavage (prefix/suffix)
#          overlaps removed. CONTROL vs DISJOINT is the separation
#          measurement; PAPER vs CONTROL just prices the halving.
# Raw counts are NOT comparable between PAPER and the two half-gene arms.
ARMS = ["PAPER", "CONTROL", "DISJOINT"]

FEATURES = {
    "use_diann_quality": True, "use_sequence_features": True,
    "use_ms_features": True, "use_statistical_features": True,
    "use_library_features": True, "feature_mode": "peptidia",
    "excluded_features": ["source_fdr", LEAKAGE_FEATURE],
}


def peptide_level(df, probs):
    """Collapse rows to one entry per (sample, peptide), keeping the max score.

    Returns sequences alongside scores and labels. gene_disjoint_test has the
    same aggregation but discards the peptide names, and we need them here to
    test whitelist membership -- recomputing the groupby separately would risk
    a silent row-order mismatch.
    """
    t = pd.DataFrame({"sample": df["sample"].values,
                      "pep": df["Modified.Sequence"].values,
                      "prob": probs,
                      "label": df["label"].values})
    g = (t.groupby(["sample", "pep"], sort=False)
          .agg(prob=("prob", "max"), label=("label", "first")).reset_index())
    return g["pep"].values, g["prob"].values, g["label"].values.astype(bool)


def whitelist_for(api, methods):
    """Every peptide any TRAINING long gradient ever reported."""
    wl = set()
    for m in methods:
        wl |= api._load_ground_truth_peptides(m)
    return wl


def score_arm(api, model, feats, thr, test_df, baseline_n, wl, arm, meta):
    """Emit one row per target RDR for a single arm on a single specimen."""
    if test_df.empty:
        return []
    probs = model.predict_proba(api._make_advanced_features(test_df, feats))[:, 1]
    seqs, p, lab = peptide_level(test_df, probs)
    in_wl = np.isin(seqs, list(wl))
    ceiling = int(lab.sum())
    lk_n, lk_true = int(in_wl.sum()), int((in_wl & lab).sum())

    rows = []
    for t in TARGETS:
        sel = p >= thr[t]
        n, tp = int(sel.sum()), int((sel & lab).sum())
        byd = sel & ~in_wl
        rows.append({
            **meta, "arm": arm, "target_rdr": t,
            "baseline": baseline_n, "candidates": len(seqs), "ceiling": ceiling,
            "accepted": n, "true": tp,
            "actual_rdr": round(100 * (n - tp) / n, 3) if n else 0.0,
            "pct_ceiling": round(100 * tp / ceiling, 2) if ceiling else 0.0,
            "pct_increase": round(100 * tp / baseline_n, 2) if baseline_n else 0.0,
            "in_wl_true": int((sel & in_wl & lab).sum()),
            "beyond_wl_true": int((byd & lab).sum()),
            "beyond_wl_false": int((byd & ~lab).sum()),
            "beyond_wl_available": int((lab & ~in_wl).sum()),
            "lookup_accepted": lk_n, "lookup_true": lk_true,
            "lookup_rdr": round(100 * (lk_n - lk_true) / lk_n, 3) if lk_n else 0.0,
            "lookup_pct_ceiling": round(100 * lk_true / ceiling, 2) if ceiling else 0.0,
        })
    return rows


def run_mode(api, mode, tissue, fdr, all_methods, arms):
    target_samples = sorted(m for m in all_methods if m.split("_")[0] == tissue)
    others = sorted(m for m in all_methods if m.split("_")[0] != tissue)
    if not target_samples:
        return []

    print(f"\n{'=' * 78}\n{mode.upper()}-TISSUE | {tissue} | FDR{fdr}\n{'=' * 78}")
    test_rows = load_rows(api, target_samples, fdr, drop_baseline=True)
    if test_rows.empty:
        print("  no candidates")
        return []

    if mode == "cross":
        train_pool = load_rows(api, others, fdr, drop_baseline=False)
        wl = whitelist_for(api, others)
        print(f"  train {len(others)} runs / {len(train_pool):,} rows | "
              f"whitelist {len(wl):,}")
    else:
        train_pool = load_rows(api, target_samples, fdr, drop_baseline=False)

    # Gene groups over training AND test rows, then split into two halves.
    # Grouping must include Protein.Ids: ~15% of candidate rows have empty
    # Genes/Protein.Group but a populated accession, and without it they become
    # singletons and the "disjoint" split is far weaker than it looks.
    pooled = pd.concat([test_rows, train_pool], ignore_index=True).drop_duplicates(
        subset=["Modified.Sequence", "Genes", "Protein.Group", "Protein.Ids"])
    pep2grp = build_gene_groups(pooled)
    groups = sorted(set(pep2grp.values()))
    half = dict(zip(groups, np.random.default_rng(42).integers(0, 2, len(groups))))
    pep_half = {p: half[g] for p, g in pep2grp.items()}
    print(f"  {len(groups):,} gene groups")

    # In cross mode the training pool does not depend on the held-out specimen,
    # so each arm's model is fitted once per tissue instead of once per specimen.
    fitted = {}
    if mode == "cross":
        if "PAPER" in arms:
            fitted["PAPER"] = fit_with_thresholds(api, train_pool,
                                                  train_pool["label"], TARGETS)
        if {"CONTROL", "DISJOINT"} & set(arms):
            tr_a = train_pool[train_pool["Modified.Sequence"].map(pep_half) == 0]
            fitted["HALF_A"] = fit_with_thresholds(api, tr_a, tr_a["label"], TARGETS)
            fitted["_tr_a_seqs"] = pd.unique(tr_a["Modified.Sequence"])

    rows = []
    specimens = sorted(test_rows["bio"].unique())
    for i, spec in enumerate(specimens, 1):
        test_all = test_rows[test_rows["bio"] == spec]
        runs = sorted(test_all["sample"].unique())
        baseline = set()
        for r in runs:
            baseline |= api._load_baseline_peptides(r)
        print(f"  [{i}/{len(specimens)}] {spec} ({len(runs)} run(s))")

        if mode == "within":
            tr = train_pool[train_pool["bio"] != spec]
            wl = whitelist_for(api, [m for m in target_samples
                                     if bio_sample(m) != spec])
            fitted = {}
            if "PAPER" in arms:
                fitted["PAPER"] = fit_with_thresholds(api, tr, tr["label"], TARGETS)
            if {"CONTROL", "DISJOINT"} & set(arms):
                tr_a = tr[tr["Modified.Sequence"].map(pep_half) == 0]
                if len(tr_a) < 200:
                    print("    training half A too small, half-gene arms skipped")
                else:
                    fitted["HALF_A"] = fit_with_thresholds(api, tr_a, tr_a["label"],
                                                           TARGETS)
                    fitted["_tr_a_seqs"] = pd.unique(tr_a["Modified.Sequence"])

        meta = {"mode": mode, "tissue": tissue, "specimen": spec,
                "n_runs": len(runs), "fdr": fdr}
        t_half = test_all["Modified.Sequence"].map(pep_half)
        # Baselines restricted the same way, so % increase stays honest.
        base_a = sum(1 for p in baseline if pep_half.get(p, 0) == 0)
        base_b = sum(1 for p in baseline if pep_half.get(p, 1) == 1)

        if "PAPER" in arms and "PAPER" in fitted:
            m, f, thr = fitted["PAPER"]
            rows += score_arm(api, m, f, thr, test_all, len(baseline), wl,
                              "PAPER", meta)
        if "HALF_A" in fitted:
            m, f, thr = fitted["HALF_A"]
            if "CONTROL" in arms:
                rows += score_arm(api, m, f, thr, test_all[t_half == 0], base_a,
                                  wl, "CONTROL", meta)
            if "DISJOINT" in arms:
                te_b = test_all[t_half == 1]
                if len(te_b):
                    # A missed cleavage makes one peptide a prefix/suffix of
                    # another; those pairs share evidence across the split and
                    # would quietly undo the gene-disjointness.
                    uniq_b = pd.unique(te_b["Modified.Sequence"])
                    bad = set(uniq_b[substring_mask(uniq_b, fitted["_tr_a_seqs"])])
                    if bad:
                        te_b = te_b[~te_b["Modified.Sequence"].isin(bad)]
                rows += score_arm(api, m, f, thr, te_b, base_b, wl,
                                  "DISJOINT", meta)
    return rows


def summarise(df):
    """Paper-table view: one line per tissue x mode x target, summed over specimens."""
    g = (df.groupby(["mode", "fdr", "arm", "tissue", "target_rdr"])
           .agg(n=("specimen", "nunique"), baseline=("baseline", "sum"),
                ceiling=("ceiling", "sum"), accepted=("accepted", "sum"),
                true=("true", "sum"), in_wl=("in_wl_true", "sum"),
                byd_t=("beyond_wl_true", "sum"), byd_f=("beyond_wl_false", "sum"),
                lk_n=("lookup_accepted", "sum"), lk_t=("lookup_true", "sum"))
           .reset_index())
    g["rdr"] = (100 * (g.accepted - g.true) / g.accepted).round(2)
    g["pct_ceiling"] = (100 * g.true / g.ceiling).round(1)
    g["pct_increase"] = (100 * g.true / g.baseline).round(1)
    g["pct_beyond"] = (100 * g.byd_t / g.true).round(1)
    g["prec_beyond"] = (100 * g.byd_t / (g.byd_t + g.byd_f).replace(0, np.nan)).round(1)
    g["lookup_true"] = g.lk_t
    g["lookup_rdr"] = (100 * (g.lk_n - g.lk_t) / g.lk_n.replace(0, np.nan)).round(2)
    g["vs_lookup"] = g.true - g.lk_t
    return g[["mode", "fdr", "arm", "tissue", "target_rdr", "n", "baseline",
              "ceiling", "accepted", "true", "rdr", "pct_ceiling", "pct_increase",
              "in_wl", "byd_t", "byd_f", "pct_beyond", "prec_beyond",
              "lookup_true", "lookup_rdr", "vs_lookup"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["within", "cross"],
                    choices=["within", "cross"])
    ap.add_argument("--tissues", nargs="+", default=TISSUES, choices=TISSUES)
    ap.add_argument("--fdr", nargs="+", type=int, default=[20, 50], choices=[20, 50],
                    help="candidate-pool FDR levels; the paper uses both")
    ap.add_argument("--arms", nargs="+", default=ARMS, choices=ARMS)
    ap.add_argument("--out", default="results/revision/tables")
    args = ap.parse_args()

    api = PeptideValidatorAPI()
    api.feature_selection = FEATURES
    all_methods = [m for m in get_all_available_methods()
                   if m.split("_")[0] in TISSUES]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = []
    for fdr in args.fdr:
        for mode in args.modes:
            for tissue in args.tissues:
                rows += run_mode(api, mode, tissue, fdr, all_methods, args.arms)
                # Written after every tissue: the full matrix takes many hours,
                # and a crash on tissue 5 should not cost the first four.
                pd.DataFrame(rows).to_csv(out / f"per_sample_{stamp}.csv",
                                          index=False)

    df = pd.DataFrame(rows)
    summ = summarise(df)
    summ.to_csv(out / f"summary_{stamp}.csv", index=False)
    print(f"\n{'=' * 78}\nSUMMARY (saved to {out})\n{'=' * 78}")
    for fdr in args.fdr:
        for mode in args.modes:
            for arm in args.arms:
                s = summ[(summ["mode"] == mode) & (summ["fdr"] == fdr)
                         & (summ["arm"] == arm)]
                if not s.empty:
                    print(f"\n--- {mode}-tissue | FDR{fdr} | {arm}")
                    print(s.drop(columns=["mode", "fdr", "arm"]).to_string(index=False))


if __name__ == "__main__":
    main()
