#!/usr/bin/env python3
"""
PAPER PROTOCOL + GENE-DISJOINT CONSTRAINT
================================================================================
Reproduces the manuscript's own validation protocol (leave-one-sample-out within
a tissue, or leave-one-tissue-out across tissues) and then adds the gene-disjoint
constraint on top, so the numbers stay in the paper's units.

Three arms are run for every held-out sample:

  PAPER     train on all genes  ->  test on all genes
            = the published protocol, reproduced verbatim.

  CONTROL   train on gene half A -> test on gene half A
            = same restriction, genes SHARED. Isolates the cost of simply
              halving the gene space.

  DISJOINT  train on gene half A -> test on gene half B
            = sample-disjoint AND gene-disjoint, plus missed-cleavage
              (prefix/suffix) overlaps removed from the test set.

CONTROL vs DISJOINT is the measurement: both use half the genes and the same
training rows, so the only difference is whether training and validation share
genes. PAPER vs CONTROL just shows what halving the gene space costs.

Primary metric is "% of the recoverable ceiling captured", which is what the
manuscript reports (e.g. 69% of the recoverable pool for within-tissue FDR20).
Raw counts and % increase over the correspondingly restricted baseline are also
reported. Raw counts are NOT comparable between PAPER and the half-gene arms.

`Precursor.Lib.Index` is excluded throughout.

Usage
-----
  python dev/revision/paper_protocol_gene_disjoint.py --tissue Foie --mode within
  python dev/revision/paper_protocol_gene_disjoint.py --tissue Foie --mode cross --fdr 50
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

from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold  # noqa: E402

from peptidia.core.peptide_validator_api import PeptideValidatorAPI  # noqa: E402
from peptidia.core.dataset_utils import (  # noqa: E402
    get_all_available_methods, get_files_for_configured_method,
)
from gene_disjoint_test import (  # noqa: E402
    build_gene_groups, substring_mask, peptide_level, threshold_for, recovery_at_rdr,
)

TISSUES = ["Foie", "Ileon", "Colon", "Artere", "Coeur", "Gras"]
LEAKAGE_FEATURE = "Precursor.Lib.Index"
TARGETS = [1.0, 2.0, 5.0, 10.0]


def bio_sample(method):
    """Biological specimen a run belongs to.

    Heart is 2 biological samples analysed in technical triplicate
    (..._Coeur_A08_01/_02/_03), and the manuscript keeps all replicates of a
    specimen on the same side of the split. Every other tissue is one run per
    specimen, so the method name is already the specimen id.
    """
    if method.split("_")[0] == "Coeur":
        for tok in method.split("_"):
            if len(tok) >= 2 and tok[0] == "A" and tok[1:].isdigit():
                return f"Coeur_{tok}"
    return method


def load_rows(api, methods, fdr, drop_baseline):
    """Candidate rows for the given runs, labelled against each run's own long gradient.

    drop_baseline=True removes peptides already found at 1% FDR in that sample.
    The test side always drops them (as the released code does); the training
    side is controlled by --paper-text, because the manuscript says they are
    excluded from training too while the code keeps them.
    """
    frames = []
    for m in methods:
        truth = api._load_ground_truth_peptides(m)
        if not truth:
            continue
        baseline = api._load_baseline_peptides(m)
        for f in get_files_for_configured_method(m, fdr):
            df = pd.read_parquet(f)
            if drop_baseline:
                df = df[~df["Modified.Sequence"].isin(baseline)]
            df = df.copy()
            if df.empty:
                continue
            df["source_fdr"] = fdr
            df["sample"] = m
            df["bio"] = bio_sample(m)
            df["label"] = df["Modified.Sequence"].isin(truth).astype(np.int8)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fit_with_thresholds(api, data, y, targets, groups=None):
    """Train the final model and derive thresholds the way run_analysis does:
    3-fold CV on the training rows, thresholds averaged across folds.

    groups=None reproduces the published pipeline exactly (plain StratifiedKFold),
    so the calibration fold shares genes with the fold it was fitted on.

    groups=<gene group per row> switches the inner split to StratifiedGroupKFold,
    so the calibration fold is ALSO gene-disjoint. That matters when the thresholds
    will be applied to unseen genes: calibrating on gene-sharing folds is optimistic
    and lets the empirical RDR overshoot its target on a gene-disjoint test set.
    """
    model, feats = api._train_model(data, y, "K-Sweep XGBoost")
    folds = {t: [] for t in targets}
    if groups is None:
        splitter = StratifiedKFold(n_splits=3, shuffle=True,
                                   random_state=42).split(data, y)
    else:
        splitter = StratifiedGroupKFold(n_splits=3, shuffle=True,
                                        random_state=42).split(data, y, groups)
    for tr, ca in splitter:
        fm, _ = api._train_model(data.iloc[tr], y.iloc[tr], "K-Sweep XGBoost")
        probs = fm.predict_proba(api._make_advanced_features(data.iloc[ca], feats))[:, 1]
        for t, thr in api._calibrate_thresholds_from_oof(
            data.iloc[ca], probs, y.iloc[ca].values, targets, "max"
        ).items():
            folds[t].append(thr)
    return model, feats, {t: float(np.mean(v)) for t, v in folds.items()}


def score(api, model, feats, thresholds, test_df, baseline_n, arm, sample):
    """Evaluate one arm on one held-out sample, in the paper's units."""
    if len(test_df) == 0:
        return []
    probs = model.predict_proba(api._make_advanced_features(test_df, feats))[:, 1]
    idx = np.arange(len(test_df))
    p, lab = peptide_level(test_df.reset_index(drop=True), probs, idx)
    ceiling = int(lab.sum())
    if ceiling == 0:
        return []
    auc = roc_auc_score(lab, p) if 0 < lab.mean() < 1 else np.nan

    out = []
    for t in sorted(thresholds):
        tp, rdr = recovery_at_rdr(p, lab, thresholds[t])

        # Oracle: the best this model COULD do at a genuine t% RDR, if the
        # threshold were chosen perfectly. Separates model quality (how well the
        # scores rank peptides) from calibration quality (whether the threshold
        # picked from training data lands in the right place). A big gap between
        # pct_of_ceiling and pct_of_ceiling_oracle means the calibration is the
        # bottleneck, not the model.
        tp_o, rdr_o = recovery_at_rdr(p, lab, threshold_for(p, lab, t))

        out.append({
            "arm": arm, "sample": sample, "target_rdr": t,
            "test_peptides": len(p), "ceiling": ceiling,
            "additional_peptides": tp, "actual_rdr": round(rdr, 2),
            "pct_of_ceiling": round(100 * tp / ceiling, 1),
            "additional_peptides_oracle": tp_o,
            "actual_rdr_oracle": round(rdr_o, 2),
            "pct_of_ceiling_oracle": round(100 * tp_o / ceiling, 1),
            "baseline_peptides": baseline_n,
            "pct_increase": round(100 * tp / max(baseline_n, 1), 1),
            "auc": round(auc, 4) if auc == auc else np.nan,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tissue", default="Foie", choices=TISSUES)
    ap.add_argument("--mode", default="within", choices=["within", "cross"])
    ap.add_argument("--fdr", type=int, default=20, choices=[20, 50])
    ap.add_argument("--seed", type=int, default=42, help="gene half-split seed")
    ap.add_argument("--peptide-calibration", action="store_true",
                    help="calibrate the PAPER arm on peptide-disjoint inner "
                         "folds, matching the Table 5 route analysis")
    ap.add_argument("--score-per-run", action="store_true",
                    help="evaluate each run of a held-out donor separately "
                         "(training is unchanged); matches the per-run unit "
                         "used by the Table 5 route analysis")
    ap.add_argument("--arms", choices=["all", "paper", "disjoint", "halves"],
                    default="all",
                    help="'paper' fits only the PAPER arm; 'disjoint' fits PAPER, "
                         "CONTROL and DISJOINT but skips DISJOINT-GCAL. Skipping the "
                         "CONTROL/DISJOINT/DISJOINT-GCAL gene-half models "
                         "(about four times faster per fold)")
    ap.add_argument("--paper-text", action="store_true",
                    help="also drop 1%%-FDR baseline peptides from TRAINING, as the "
                         "Methods section states. Default reproduces the released "
                         "code, which keeps them and therefore produced the "
                         "published numbers.")
    ap.add_argument("--out", default="results/revision")
    args = ap.parse_args()

    api = PeptideValidatorAPI()
    api.feature_selection = {
        "use_diann_quality": True, "use_sequence_features": True,
        "use_ms_features": True, "use_statistical_features": True,
        "use_library_features": True, "feature_mode": "peptidia",
        "excluded_features": ["source_fdr", LEAKAGE_FEATURE],
    }

    all_methods = [m for m in get_all_available_methods() if m.split("_")[0] in TISSUES]
    target_samples = sorted(m for m in all_methods if m.split("_")[0] == args.tissue)
    other_tissue_methods = sorted(m for m in all_methods if m.split("_")[0] != args.tissue)

    print(f"{args.mode}-tissue protocol | tissue={args.tissue} | FDR{args.fdr} | "
          f"Lib.Index excluded")
    print(f"Loading test candidates for {args.tissue} ({len(target_samples)} runs)...")
    test_rows = load_rows(api, target_samples, args.fdr, drop_baseline=True)
    if args.mode == "cross":
        print(f"Loading training rows from the other 5 tissues "
              f"({len(other_tissue_methods)} runs)...")
        train_pool = load_rows(api, other_tissue_methods, args.fdr,
                               drop_baseline=args.paper_text)
    else:
        train_pool = load_rows(api, target_samples, args.fdr,
                               drop_baseline=args.paper_text)
    tissue_rows = test_rows

    # Gene groups built over everything, then split into two halves
    pooled = pd.concat([tissue_rows, train_pool], ignore_index=True).drop_duplicates(
        subset=["Modified.Sequence", "Genes", "Protein.Group", "Protein.Ids"])
    pep2grp = build_gene_groups(pooled)
    rng = np.random.default_rng(args.seed)
    groups = sorted(set(pep2grp.values()))
    half = dict(zip(groups, rng.integers(0, 2, len(groups))))
    pep_half = {p: half[g] for p, g in pep2grp.items()}
    n_a = sum(1 for v in pep_half.values() if v == 0)
    print(f"{len(groups):,} gene groups -> half A {n_a:,} peptides / "
          f"half B {len(pep_half) - n_a:,} peptides\n")

    # Hold out one BIOLOGICAL specimen at a time (heart triplicates move together)
    specimens = sorted(test_rows["bio"].unique())
    results = []
    for i, spec in enumerate(specimens, 1):
        runs = sorted(test_rows.loc[test_rows["bio"] == spec, "sample"].unique())
        print(f"[{i}/{len(specimens)}] hold out {spec}"
              + (f" ({len(runs)} technical replicates)" if len(runs) > 1 else ""))
        baseline = set()
        for r in runs:
            baseline |= api._load_baseline_peptides(r)
        test_all = test_rows[test_rows["bio"] == spec]
        if len(test_all) == 0:
            print("    no candidates, skipped")
            continue

        train_all = (train_pool if args.mode == "cross"
                     else train_pool[train_pool["bio"] != spec])
        s = spec
        t_half = test_all["Modified.Sequence"].map(pep_half)
        r_half = train_all["Modified.Sequence"].map(pep_half)

        # baseline counts restricted the same way, so % increase stays honest
        base_a = sum(1 for p in baseline if pep_half.get(p, 0) == 0)
        base_b = sum(1 for p in baseline if pep_half.get(p, 1) == 1)

        # 'halves' skips the PAPER arm entirely. It fits on the FULL gene set,
        # so it is the most expensive fit in the job, and Table S8 only needs
        # CONTROL vs DISJOINT. The PAPER comparator is the published Table 1,
        # which this pipeline already reproduces (30.3 vs 30.0 over six tissues).
        # --- PAPER arm: everything, exactly as published -------------------
        # --peptide-calibration makes the inner calibration folds peptide-disjoint,
        # which is what final_standard_routes.py (Table 5) already does. Plain
        # StratifiedKFold lets a calibration fold contain the same peptides the
        # model was fitted on, so the chosen threshold is optimistic -- that
        # optimism, not the training data, is what separated Table 1 from Table 5.
        paper_groups = (train_all["Modified.Sequence"].values
                        if args.peptide_calibration else None)
        if args.arms != "halves":
            m, f, thr = fit_with_thresholds(api, train_all, train_all["label"],
                                            TARGETS, groups=paper_groups)
            if args.score_per_run:
                # Training still holds out the whole donor; only the evaluation is
                # split back to single runs. Pooling a donor's technical replicates
                # into one score unions their additions while the baseline saturates,
                # which inflates the ratio -- Heart is the only tissue with repeated
                # runs per donor, and that artifact is what separated Table 1 from
                # Table 5. Every other tissue has one run per donor, so this is a
                # no-op there.
                for r in runs:
                    t_r = test_all[test_all["sample"] == r]
                    if len(t_r) == 0:
                        continue
                    b_r = api._load_baseline_peptides(r)
                    results += score(api, m, f, thr, t_r, len(b_r), "PAPER", r)
            else:
                results += score(api, m, f, thr, test_all, len(baseline), "PAPER", s)

        # The gene-half arms cost three of the four model fits per fold. Table 1
        # and Table 5 only need PAPER, so --arms paper skips them; the default
        # still runs everything, leaving Table S8's protocol untouched.
        if args.arms == "paper":
            continue

        # --- half-A training, shared by CONTROL and DISJOINT ---------------
        tr_a = train_all[r_half == 0]
        if len(tr_a) < 200:
            print("    training half A too small, skipped")
            continue
        m, f, thr = fit_with_thresholds(api, tr_a, tr_a["label"], TARGETS)

        # --score-per-run applies to the gene-half arms for the same reason it
        # applies to PAPER: pooling a donor's technical replicates unions their
        # additions while the half-restricted baseline saturates, inflating the
        # ratio. Heart is the only tissue with repeated runs per donor, so this
        # is a no-op elsewhere -- but without it Heart reads ~68% against a
        # published 30%, which is not comparable with the other five tissues.
        te_a = test_all[t_half == 0]
        if args.score_per_run:
            for r in runs:
                t_r = te_a[te_a["sample"] == r]
                if len(t_r) == 0:
                    continue
                b_r = api._load_baseline_peptides(r)
                n_a = sum(1 for p in b_r if pep_half.get(p, 0) == 0)
                results += score(api, m, f, thr, t_r, n_a, "CONTROL", r)
        else:
            results += score(api, m, f, thr, te_a, base_a, "CONTROL", s)

        te_b = test_all[t_half == 1]
        if len(te_b):                       # drop missed-cleavage overlaps
            uniq_b = pd.unique(te_b["Modified.Sequence"])
            bad = set(uniq_b[substring_mask(uniq_b, pd.unique(tr_a["Modified.Sequence"]))])
            if bad:
                te_b = te_b[~te_b["Modified.Sequence"].isin(bad)]
        if args.score_per_run:
            for r in runs:
                t_r = te_b[te_b["sample"] == r]
                if len(t_r) == 0:
                    continue
                b_r = api._load_baseline_peptides(r)
                n_b = sum(1 for p in b_r if pep_half.get(p, 1) == 1)
                results += score(api, m, f, thr, t_r, n_b, "DISJOINT", r)
        else:
            results += score(api, m, f, thr, te_b, base_b, "DISJOINT", s)

        # Table S8 reports CONTROL and DISJOINT only, so --arms disjoint stops
        # here and skips the gene-calibrated arm. That is one of the three
        # fit_with_thresholds calls per fold, so it cuts the job by about a third.
        if args.arms == "disjoint":
            continue

        # Same model, but thresholds calibrated on gene-disjoint inner folds so the
        # calibration regime matches the gene-disjoint test set.
        grp = tr_a["Modified.Sequence"].map(pep2grp).values
        _, f2, thr2 = fit_with_thresholds(api, tr_a, tr_a["label"], TARGETS, groups=grp)
        results += score(api, m, f2, thr2, te_b, base_b, "DISJOINT-GCAL", s)

    if not results:
        print("No results.")
        return

    res = pd.DataFrame(results)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / (f"protocol_{args.mode}_{args.tissue}_fdr{args.fdr}_"
                 f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    res.to_csv(csv, index=False)

    print(f"\n{'=' * 88}\n{args.mode.upper()}-TISSUE, {args.tissue}, FDR{args.fdr}"
          f"   (saved to {csv})\n{'=' * 88}")
    for t in TARGETS:
        sub = res[res.target_rdr == t]
        if sub.empty:
            continue
        g = sub.groupby("arm")[["ceiling", "additional_peptides", "actual_rdr",
                                "pct_of_ceiling", "pct_of_ceiling_oracle",
                                "pct_increase", "auc"]].mean()
        print(f"\n--- target RDR {t}% ---")
        print(g.reindex(["PAPER", "CONTROL", "DISJOINT",
                         "DISJOINT-GCAL"]).round(2).to_string())

    c = res[(res.arm == "CONTROL") & (res.target_rdr == 1.0)].pct_of_ceiling.mean()
    d = res[(res.arm == "DISJOINT") & (res.target_rdr == 1.0)].pct_of_ceiling.mean()
    ac = res[res.arm == "CONTROL"].auc.mean()
    ad = res[res.arm == "DISJOINT"].auc.mean()
    rc = res[(res.arm == "CONTROL") & (res.target_rdr == 1.0)].actual_rdr.mean()
    rd = res[(res.arm == "DISJOINT") & (res.target_rdr == 1.0)].actual_rdr.mean()
    print(f"\n{'=' * 88}\nGENE-OVERLAP EFFECT (the measurement)")
    print(f"  % of ceiling at 1% RDR : CONTROL {c:.1f}%  ->  DISJOINT {d:.1f}%  "
          f"({d - c:+.1f} pts, {100 * (d - c) / c:+.1f}% relative)")
    print(f"  AUC                    : CONTROL {ac:.4f} ->  DISJOINT {ad:.4f} "
          f"({ad - ac:+.4f}, {100 * (ad - ac) / ac:+.1f}% relative)")
    print(f"  ACTUAL RDR @1% target  : CONTROL {rc:.2f}%  ->  DISJOINT {rd:.2f}%")
    print("\n  Read all three. Recovery and AUC say how much signal survives on unseen")
    print("  genes; actual RDR says whether the calibration still holds there. A model")
    print("  can keep most of its recovery and still miss its error target badly.")
    print("  Re-run with a different --seed to separate a real effect from gene-half noise.")
    gc = res[(res.arm == "DISJOINT-GCAL") & (res.target_rdr == 1.0)]
    if len(gc):
        print(f"\n  DISJOINT-GCAL (thresholds calibrated on gene-disjoint inner folds):")
        print(f"    % of ceiling {gc.pct_of_ceiling.mean():.1f}%  |  "
              f"actual RDR {gc.actual_rdr.mean():.2f}%  (vs {rd:.2f}% with the published"
              f" calibration)")


if __name__ == "__main__":
    main()
