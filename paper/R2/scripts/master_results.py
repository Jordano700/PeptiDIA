#!/usr/bin/env python3
"""
MASTER RESULTS TABLE -- every pool x FDR x training mode x target RDR
================================================================================
Produces one long-format CSV covering the full revision matrix, in the units the
manuscript already uses, so the revised tables can follow the original template.

  pool        FASTA    per-file search vs the predicted library
              MBR      all fast runs together, --reanalyse
              LIBRARY  fast run vs an empirical library (leave-one-out built)
  fdr         20 | 50          candidate-pool FDR
  mode        within | cross   model trained on same tissue or the other five
  training    standard | gene-disjoint
  target_rdr  1 | 2 | 5        and the ACTUAL rdr measured against the paired
                               long gradient

Columns per row: baseline, added, total, pct_over_baseline, ceiling,
pct_of_ceiling, actual_rdr, plus beyond_whitelist_true so the trivial-lookup
comparison stays visible.

Baselines are matched to the pool, because "additional peptides" only means
something relative to what that workflow already had in hand:

  FASTA    -> DIA-NN per-file 1% FDR
  MBR      -> MBR at 1% FDR
  LIBRARY  -> the same empirical library at 1% FDR

The library pools at FDR20 and FDR50 are both derived from the single 50% FDR
search by filtering on Q.Value; this was verified to reproduce a real 1% search
exactly (2,571 peptides, 0 missing, 0 extra on liver 685).

Gene-disjoint rows report the DISJOINT arm (train gene half A, test half B,
missed-cleavage affixes removed) and GCAL (same model, thresholds calibrated on
gene-disjoint inner folds). Only pct_of_ceiling is comparable between standard
and gene-disjoint rows -- the gene-disjoint arms score half the gene space.

Usage
-----
  python dev/revision/master_results.py --pools FASTA MBR LIBRARY
  python dev/revision/master_results.py --pools LIBRARY --tissues Foie
================================================================================
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
warnings.filterwarnings("ignore")

from peptidia.core.peptide_validator_api import PeptideValidatorAPI  # noqa: E402
from peptidia.core.dataset_utils import get_all_available_methods  # noqa: E402
from paper_protocol_gene_disjoint import fit_with_thresholds, load_rows  # noqa: E402
from paper_tables import FEATURES, peptide_level, whitelist_for  # noqa: E402
from gene_disjoint_test import build_gene_groups, substring_mask  # noqa: E402

TISSUES = ["Foie", "Ileon", "Colon", "Artere", "Coeur", "Gras"]
TARGETS = [1.0, 2.0, 5.0]
SEED = 42


def peps(path, sub=None):
    d = pd.read_parquet(path, columns=["Run", "Modified.Sequence"])
    if sub:
        d = d[d["Run"].str.contains(sub, regex=False)]
    return set(d["Modified.Sequence"])


def pool_rows(api, frame, method, tissue, baseline, fdr, run_sub=None):
    """Label one run's candidate rows, with its own baseline removed."""
    truth = api._load_ground_truth_peptides(method)
    if not truth:
        return pd.DataFrame()
    d = frame
    if run_sub:
        d = d[d["Run"].str.contains(run_sub, regex=False)]
    d = d[~d["Modified.Sequence"].isin(baseline)].copy()
    if d.empty:
        return d
    d["source_fdr"], d["sample"] = fdr, method
    d["label"] = d["Modified.Sequence"].isin(truth).astype(np.int8)
    return d


def score(api, model, feats, thr, test, wl, meta, baseline_n):
    if test is None or test.empty:
        return []
    probs = model.predict_proba(api._make_advanced_features(test, feats))[:, 1]
    seqs, p, lab = peptide_level(test, probs)
    ceiling = int(lab.sum())
    if ceiling == 0:
        return []
    in_wl = np.isin(seqs, list(wl)) if wl else np.zeros(len(seqs), bool)
    out = []
    for t in TARGETS:
        sel = p >= thr[t]
        n, tp = int(sel.sum()), int((sel & lab).sum())
        out.append({**meta, "target_rdr": t, "baseline": baseline_n,
                    "candidates": len(seqs), "ceiling": ceiling,
                    "accepted": n, "added": tp, "total": baseline_n + tp,
                    "pct_over_baseline": round(100 * tp / baseline_n, 2)
                    if baseline_n else np.nan,
                    "pct_of_ceiling": round(100 * tp / ceiling, 2),
                    "actual_rdr": round(100 * (n - tp) / n, 3) if n else 0.0,
                    "beyond_whitelist_true": int((sel & lab & ~in_wl).sum())})
    return out


def build(api, pool, fdr, tissue, methods, held, train_m, matched=False,
          lib_test="loo"):
    """Return (train_frame, test_frame, baseline_count, whitelist) for one config.

    lib_test picks where the LIBRARY route's TEST rows come from:
      "loo" -- DEFAULT. CLEAN_LOO/<held>/search: the held-out run searched
               against a library built from the OTHER specimens' long gradients
               (verified -- the held run's own 30SPD gradient is absent from its
               library). CLEAN_LOO covers 9 of each tissue's runs and C2 holds
               the 10th, so the fallback below lands on the correct run for
               every held-out specimen in all six tissues.
      "c2"  -- the original behaviour, kept only to reproduce the pre-fix
               numbers. C2_50_libsearch_fdr50 holds ONE run per tissue, so for
               every held-out specimen except that one it returns the WRONG
               run's spectra labelled with the held-out specimen's ground truth
               and scored against the held-out specimen's baseline.
    """
    base_dir = Path(f"results/revision/mbr_{tissue}")
    wl = whitelist_for(api, train_m)

    if pool == "FASTA":
        # the released code keeps 1%-FDR peptides in TRAINING and drops them
        # from the test set; see the Methods/code note in REVISION_FINDINGS.md
        train = load_rows(api, train_m, fdr, drop_baseline=matched)
        test = load_rows(api, [held], fdr, drop_baseline=True)
        baseline = len(api._load_baseline_peptides(held)
                       & api._load_ground_truth_peptides(held))

    elif pool == "MBR":
        src = base_dir / ("B20_mbr_fdr20" if fdr == 20 else "B50_mbr_fdr50")
        frame = pd.read_parquet(src / "report.parquet")
        fr = []
        for m in train_m:
            rid = m.split(f"_{tissue}_")[-1]
            b = peps(base_dir / "B_mbr_fdr1/report.parquet", f"_{tissue}_{rid}")
            d = pool_rows(api, frame, m, tissue, b, fdr, f"_{tissue}_{rid}")
            if not d.empty:
                fr.append(d)
        train = pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()
        hrid = held.split(f"_{tissue}_")[-1]
        hb = peps(base_dir / "B_mbr_fdr1/report.parquet", f"_{tissue}_{hrid}")
        test = pool_rows(api, frame, held, tissue, hb, fdr, f"_{tissue}_{hrid}")
        baseline = len(hb & api._load_ground_truth_peptides(held))

    else:  # LIBRARY -- pools at both FDRs come from the single 50% search
        loo = base_dir / "CLEAN_LOO"
        cut = fdr / 100.0
        fr = []
        for m in train_m:
            rid = m.split(f"_{tissue}_")[-1]
            f = loo / rid / "search/report.parquet"
            if not f.exists():
                continue
            d = pd.read_parquet(f)
            d = d[d["Q.Value"] <= cut]
            b = set(d[d["Q.Value"] <= 0.01]["Modified.Sequence"])
            d = pool_rows(api, d, m, tissue, b, fdr)
            if not d.empty:
                fr.append(d)
        if not fr:
            return None
        train = pd.concat(fr, ignore_index=True)
        hrid = held.split(f"_{tissue}_")[-1]
        hf = loo / hrid / "search/report.parquet"
        if lib_test != "loo" or not hf.exists():
            hf = base_dir / "C2_50_libsearch_fdr50/report.parquet"
        if not hf.exists():
            return None
        hd = pd.read_parquet(hf)
        hd = hd[hd["Q.Value"] <= cut]
        hb = set(hd[hd["Q.Value"] <= 0.01]["Modified.Sequence"])
        test = pool_rows(api, hd, held, tissue, hb, fdr)
        baseline = len(hb & api._load_ground_truth_peptides(held))

    if train.empty or test.empty:
        return None
    return train, test.reset_index(drop=True), baseline, wl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", nargs="+", default=["FASTA", "MBR", "LIBRARY"])
    ap.add_argument("--tissues", nargs="+", default=TISSUES)
    ap.add_argument("--fdrs", nargs="+", type=int, default=[20, 50])
    ap.add_argument("--matched-training", action="store_true",
                    help="drop 1%%-FDR baseline peptides from TRAINING as well as "
                         "test, so the two distributions match. The released code "
                         "keeps them in training (81%% positive) while the test set "
                         "has them removed (60%%); that mismatch is faithfully "
                         "inherited by gene-disjoint threshold calibration and "
                         "breaks GCAL on the FASTA pool.")
    ap.add_argument("--out", default="results/revision/tables/MASTER_results.csv")
    args = ap.parse_args()

    api = PeptideValidatorAPI()
    api.feature_selection = FEATURES
    all_m = get_all_available_methods()
    rows = []

    for tissue in args.tissues:
        base_dir = Path(f"results/revision/mbr_{tissue}")
        hf = base_dir / "held_out_id.txt"
        if not hf.exists():
            continue
        hid = hf.read_text().strip()
        methods = sorted(m for m in all_m if m.split("_")[0] == tissue)
        held = next((m for m in methods
                     if m.split(f"_{tissue}_")[-1] == hid), None)
        if held is None:
            continue
        train_m = [m for m in methods if m != held]

        for pool in args.pools:
            for fdr in args.fdrs:
                got = build(api, pool, fdr, tissue, methods, held, train_m,
                            matched=args.matched_training)
                if got is None:
                    print(f"  {tissue} {pool} FDR{fdr}: inputs missing, skipped")
                    continue
                train, test, baseline, wl = got
                tag = "-matched" if args.matched_training else ""
                meta = dict(tissue=tissue, pool=pool + tag, fdr=fdr,
                            mode="within", held_out=hid)
                print(f"\n{tissue} | {pool} | FDR{fdr} | train {len(train):,} "
                      f"rows | test {len(test):,} | baseline {baseline:,}")

                # ---- standard training --------------------------------------
                m0, f0, t0 = fit_with_thresholds(api, train, train["label"],
                                                 TARGETS)
                rows += score(api, m0, f0, t0, test, wl,
                              {**meta, "training": "standard"}, baseline)

                # ---- gene-disjoint ------------------------------------------
                pooled = pd.concat([test, train], ignore_index=True)
                keys = [c for c in ("Genes", "Protein.Group", "Protein.Ids")
                        if c in pooled.columns]
                pooled = pooled.drop_duplicates(
                    subset=["Modified.Sequence"] + keys)
                pep2grp = build_gene_groups(pooled)
                rng = np.random.default_rng(SEED)
                groups = sorted(set(pep2grp.values()))
                half = dict(zip(groups, rng.integers(0, 2, len(groups))))
                ph = {p: half[g] for p, g in pep2grp.items()}
                tr_a = train[train["Modified.Sequence"].map(ph) == 0]
                te_b = test[test["Modified.Sequence"].map(ph) == 1]
                if len(tr_a) < 200 or te_b.empty:
                    print("  gene-disjoint: too few rows, skipped")
                    continue
                uniq = pd.unique(te_b["Modified.Sequence"])
                bad = set(uniq[substring_mask(
                    uniq, pd.unique(tr_a["Modified.Sequence"]))])
                if bad:
                    te_b = te_b[~te_b["Modified.Sequence"].isin(bad)]
                m1, f1, t1 = fit_with_thresholds(api, tr_a, tr_a["label"],
                                                 TARGETS)
                rows += score(api, m1, f1, t1, te_b, wl,
                              {**meta, "training": "gene-disjoint"}, baseline)
                grp = tr_a["Modified.Sequence"].map(pep2grp).values
                _, f2, t2 = fit_with_thresholds(api, tr_a, tr_a["label"],
                                                TARGETS, groups=grp)
                rows += score(api, m1, f2, t2, te_b, wl,
                              {**meta, "training": "gene-disjoint-GCAL"},
                              baseline)

    if not rows:
        print("nothing produced")
        return
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        old = pd.read_csv(out)
        key = ["tissue", "pool", "fdr", "mode", "training", "target_rdr"]
        df = pd.concat([old[~old.set_index(key).index.isin(
            df.set_index(key).index)], df], ignore_index=True)
    df.to_csv(out, index=False)
    print(f"\nsaved {len(df)} rows to {out}")
    piv = df[df.target_rdr == 1.0].pivot_table(
        index=["pool", "fdr"], columns="training", values="pct_over_baseline")
    print("\n% over baseline at 1% target (mean over tissues):")
    print(piv.round(1).to_string())


if __name__ == "__main__":
    main()
