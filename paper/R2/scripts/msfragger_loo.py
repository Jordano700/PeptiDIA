#!/usr/bin/env python3
"""
PeptiDIA ON MSFragger OUTPUT, LEAVE-ONE-SPECIMEN-OUT
================================================================================
The adapter demonstration. MSFragger-DIA standalone produced every candidate and
every decoy here -- DIA-NN is not in this pipeline at any stage.

Protocol matches the FASTA route exactly: hold one specimen out, train on the
other nine, calibrate thresholds on out-of-fold training predictions, score the
held-out run. Decoys are never trained on; they are scored at inference to give
the same target-decoy null used for R3.5.

Feature set = every numeric .pin column MSFragger emits + our engine-agnostic
sequence features (length, 20 aa counts, 20 aa frequencies). No DIA-NN column has
a counterpart here, so the model is retrained rather than remapped -- that is the
honest scope of an adapter and the point worth making to R3.2.

Baseline note: MSFragger has no FDR-controlled output without Percolator, so
"added" is measured against DIA-NN's own 1% list for the same run. That is the
comparison a reader wants (what does this add to what you already have) and it is
the only one both engines can express.
================================================================================
"""
import argparse, re, sys, glob, hashlib, warnings
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, "/home/jordano/PeptiDIA/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from paper_protocol_gene_disjoint import bio_sample  # noqa: E402
from peptidia.core.peptide_validator_api import PeptideValidatorAPI

AA = list("ACDEFGHIKLMNPQRSTVWY")
ARCHIVE = Path("/mnt/jordano/msfragger_pin")     # stable, hash-verified 56/56
TARGETS = [1.0, 2.0, 5.0]
P = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
         colsample_bytree=0.8, eval_metric="logloss", random_state=42, n_jobs=10)


def strip(s):
    """Bare sequence from a Percolator peptide string (K.PEPTIDE[mod]2.R)."""
    s = str(s)
    if len(s) > 4 and s[1] == "." and s[-2] == ".":
        s = s[2:-2]
    return re.sub(r"[^A-Z]", "", s)


sys.path.insert(0, str(Path(__file__).parent))
from validated_calibration import (          # noqa: E402  Codex-owned, do not edit
    thresholds as _validated_thresholds,
    substring_overlap as _validated_substring_overlap,
)

# Codex owns validated_calibration.py. This scorer must never run against a
# silently changed copy, so its hash is pinned and verified before execution.
VALIDATED_CALIBRATION_SHA256 = "bc0bfc82b55c44fa0f624083a3791fb59da1c72031b27b4743cf2ef9763ff5cc"


def verify_helper_hash():
    f = Path(__file__).parent / "validated_calibration.py"
    got = hashlib.sha256(f.read_bytes()).hexdigest()
    if got != VALIDATED_CALIBRATION_SHA256:
        raise SystemExit(
            "validated_calibration.py changed under this scorer.\n"
            f"  expected {VALIDATED_CALIBRATION_SHA256}\n  found    {got}\n"
            "Re-agree the design with Codex, then re-pin and rerun.")
    return got


def donor_of(rid):
    """Donor behind a run id -- the same rule as entrapment_allruns.patient_of.

    Artere holds one donor under two treatments (GC7_C91_01 and VEH_C91_01 are
    both donor C91); Coeur's A55_01/_02/_03 are technical replicates of one
    heart. bio_sample() collapses only the heart triplicates, so it reports 52
    units where the cohort actually holds 50 tissue-qualified donors.
    """
    return re.sub(r"_\d\d$", "", rid).split("_")[-1]


def outer_units(runs, tissue):
    """Outer holdout units: one per DONOR per tissue (56 runs -> 50 units).

    Heart triplicates and the two repeated Artere donors each move together.
    """
    units = {}
    for r in runs:
        units.setdefault(f"{tissue}_{donor_of(r)}", []).append(r)
    return units


def annotation_union(df):
    """peptide -> union of every protein annotation across ALL its rows.

    Deduplicating to one row per peptide before building components discards
    annotations, so two peptides sharing a protein only via a dropped row are
    wrongly placed in different components.
    """
    out = {}
    for pep, prots in zip(df["pep"], df["Proteins"].astype(str)):
        keys = {x.replace("rev_", "").strip()
                for x in re.split(r"[\t;,]", prots) if x.strip()}
        out.setdefault(pep, set()).update(keys)
    return out


def bidirectional_subseq_mask(test_peps, train_peps):
    """Delegates to Codex's validated_calibration.substring_overlap.

    That helper adds two things this file's own version lacked: I/L are merged
    (isobaric, so a test peptide differing from a training peptide only at I/L
    is not independent evidence) and modifications are stripped. It is also
    ~15x faster at cohort scale. Containment is bidirectional and internal in
    both implementations.
    """
    return _validated_substring_overlap(test_peps, train_peps)


def seq_features(peps):
    rows = []
    for p in peps:
        n = len(p) or 1
        c = {a: p.count(a) for a in AA}
        rows.append({"sequence_length": len(p),
                     **{f"aa_count_{a}": c[a] for a in AA},
                     **{f"aa_freq_{a}": c[a] / n for a in AA}})
    return pd.DataFrame(rows)


FASTA_FOR_TISSUE = {                       # verified to match each tissue's
    "Foie":   "UP000000589_10090",         # DIA-NN --fasta on 2026-09-04:
    "Colon":  "UP000000589_10090",         # mouse for Foie/Colon/Ileon,
    "Ileon":  "UP000000589_10090",         # human for Coeur/Artere/Gras.
    "Coeur":  "UP000005640_9606",
    "Artere": "UP000005640_9606",
    "Gras":   "UP000005640_9606",
}
FASTA_DIRS = [
    Path("/home/jordano/dia_gradient_identification/organized/analysis"
         "/enhanced_peptide_validator"),
    Path("/home/jordano/dia_gradient_identification/archived/organized/data"
         "/spectral_library"),
]


GENE_FASTA = {"path": None, "sha256": None}


def gene_map(tissue):
    """accession -> gene symbol, from the SAME FASTA DIA-NN searched.

    The DIA-NN arm groups by `Genes`; grouping MSFragger by accession alone
    would leave two accessions of one gene on opposite sides of the split. The
    six tissues span two species, so the FASTA is selected per tissue.
    """
    stem = FASTA_FOR_TISSUE[tissue]
    for d in FASTA_DIRS:
        f = d / f"{stem}.fasta"
        if f.exists():
            break
    else:
        raise SystemExit(f"no FASTA {stem}.fasta for {tissue} in {FASTA_DIRS}")
    GENE_FASTA["path"] = str(f)
    GENE_FASTA["sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
    out = {}
    for line in f.read_text().splitlines():
        if not line.startswith(">"):
            continue
        parts = line[1:].split("|")
        acc = parts[1] if len(parts) > 2 else parts[0].split()[0]
        gn = [t[3:] for t in line.split() if t.startswith("GN=")]
        if gn:
            out[acc] = gn[0]
    return out


def protein_groups(df, genes=None):
    """Union-find peptides that share any protein, as build_gene_groups does for
    DIA-NN. MSFragger reports proteins tab-separated in one column, decoys with a
    rev_ prefix that has to come off or a peptide and its decoy land apart."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    for pep, prots in zip(df["pep"], df["Proteins"].astype(str)):
        keys = [p.replace("rev_", "").strip() for p in re.split(r"[\t;]", prots) if p.strip()]
        union(("P", pep), ("P", pep))
        for k in keys:
            union(("P", pep), ("G", k))
            if genes:                       # also link through the gene symbol
                acc = k.split("|")[1] if k.count("|") >= 2 else k
                sym = genes.get(acc)
                if sym:
                    union(("G", k), ("SYM", sym))
    return {pep: find(("P", pep)) for pep in df["pep"]}


def calibrate(y, p, targets):
    """Delegates to Codex's validated_calibration.thresholds.

    Verified identical to this file's previous independent implementation on
    300 random label/score vectors (2026-09-04); kept as a named wrapper so the
    regression suite and call sites are unchanged.
    """
    return _validated_thresholds(y, p, targets)


def scorer_sha256():
    """SHA-256 of THIS file as loaded at process launch.

    Recorded into every output row. The scorer was edited mid-grid once, so two
    code versions produced results and one is unrecoverable; stamping each output
    with the hash actually in force makes that detectable rather than silent.
    """
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tissue", default="Foie")
    ap.add_argument("--fold-averaged-thresholds", action="store_true",
                    help="average per-fold thresholds instead of cutting once "
                         "on pooled OOF scores, as the published main tables do")
    ap.add_argument("--mode", default="standard",
                    choices=["standard", "disjoint", "disjoint-gcal"],
                    help="standard reproduces the paper protocol; disjoint trains on "
                         "one protein-group half and tests on the other, so no test "
                         "peptide shares a protein with any training peptide; "
                         "disjoint-gcal additionally calibrates the thresholds on "
                         "protein-disjoint inner folds, so the error rate is "
                         "protected as well as the recovery")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    helper_sha = verify_helper_hash()
    gmap = gene_map(args.tissue) if args.mode.startswith('disjoint') else None
    tis = args.tissue
    ROOT = ARCHIVE / tis
    out = args.out or f"results/revision/tables/msfragger_{args.mode}_{tis}.csv"

    SCORER_SHA = scorer_sha256()
    print(f"scorer sha256 {SCORER_SHA}", flush=True)
    api = PeptideValidatorAPI()
    runs = sorted(p.stem for p in ROOT.glob("*.pin"))
    print(f"{tis} | {args.mode} | {len(runs)} MSFragger runs\n")

    frames = {}
    ANN = {}                      # peptide -> union of protein annotations
    for r in runs:
        pin = pd.read_csv(ROOT / f"{r}.pin", sep="\t", low_memory=False)
        pin["pep"] = pin["Peptide"].map(strip)
        pin["is_decoy"] = pin["Label"] == -1
        # Union every annotation row for a peptide BEFORE collapsing to the best
        # PSM, or a peptide keeps only its top-scoring row's protein list and the
        # disjoint split is built on an incomplete graph.
        for k, v in annotation_union(pin).items():
            ANN.setdefault(k, set()).update(v)
        pin = pin.sort_values("hyperscore", ascending=False).drop_duplicates("pep")
        pin["src_run"] = r
        rid = r.split(f"_{tis}_")[-1]
        method = f"{tis}_{r}"
        truth = {strip(x) for x in api._load_ground_truth_peptides(method)}
        base = {strip(x) for x in api._load_baseline_peptides(method)}
        pin["label"] = pin["pep"].isin(truth).astype(int)
        pin.loc[pin.is_decoy, "label"] = 0
        frames[r] = (pin, truth, base)
        t = pin[~pin.is_decoy]
        print(f"  {rid:<9} targets {len(t):6,} ({t.label.sum():5,} true) "
              f"decoys {int(pin.is_decoy.sum()):6,} | DIA-NN 1% {len(base):5,}", flush=True)

    # Identifiers, plus two raw run coordinates. ExpMass and retentiontime are
    # where the peptide sat in this run, not how good the evidence is; all ten
    # runs share a gradient, so a model could learn "peptides elute here" rather
    # than "this match is good". Dropped so the result cannot be read that way.
    drop = {"SpecId", "Label", "ScanNr", "Peptide", "Proteins", "pep", "is_decoy",
            "label", "ExpMass", "retentiontime"}
    cand = [c for c in frames[runs[0]][0].columns
            if c not in drop and pd.api.types.is_numeric_dtype(frames[runs[0]][0][c])]
    # Constant columns carry nothing -- they are one-hot slots our search settings
    # never fill (charge capped at 4, length at 30, fully tryptic only).
    pooled = pd.concat([frames[r][0][cand] for r in runs], ignore_index=True)
    dead = [c for c in cand if pooled[c].nunique(dropna=False) <= 1]
    feat = [c for c in cand if c not in dead]
    print(f"dropped as raw run coordinates: ExpMass, retentiontime")
    print(f"dropped as constant ({len(dead)}): {', '.join(dead)}")
    X = lambda f: pd.concat([f[feat].reset_index(drop=True),
                             seq_features(f["pep"].tolist())], axis=1)
    print(f"\n{len(feat)} informative .pin features + 41 sequence = {len(feat)+41}\n")

    units = outer_units(runs, tis)
    print(f"{len(runs)} runs -> {len(units)} outer holdout units "
          f"(heart triplicates grouped)\n", flush=True)

    rows = []
    for uname, held_runs in sorted(units.items()):
        held = held_runs[0]
        tr = pd.concat([frames[o][0][~frames[o][0].is_decoy]
                        for o in runs if o not in held_runs], ignore_index=True)
        te = pd.concat([frames[o][0][~frames[o][0].is_decoy] for o in held_runs],
                       ignore_index=True).reset_index(drop=True)
        dc = pd.concat([frames[o][0][frames[o][0].is_decoy] for o in held_runs],
                       ignore_index=True).reset_index(drop=True)
        truth_by_run = {o: frames[o][1] for o in held_runs}
        base_by_run = {o: frames[o][2] for o in held_runs}
        truth = set().union(*truth_by_run.values())
        base = set().union(*base_by_run.values())
        # A donor unit pools several runs, so a peptide is only "beyond DIA-NN"
        # relative to ITS OWN run's 1% list. Summing per-run baselines keeps the
        # denominator on the same footing as the per-run accepted records.
        base_sum = sum(len(v) for v in base_by_run.values())

        if args.mode.startswith("disjoint"):
            # union of ALL annotation rows before component construction
            peps_here = pd.unique(pd.concat([tr["pep"], te["pep"]]))
            pooled = pd.DataFrame({
                "pep": peps_here,
                "Proteins": ["\t".join(sorted(ANN.get(x, set()))) for x in peps_here]})
            grp = protein_groups(pooled, genes=gmap)
            rng = np.random.default_rng(args.seed)
            roots = sorted({str(v) for v in grp.values()})
            half = dict(zip(roots, rng.integers(0, 2, len(roots))))
            side = {p: half[str(g)] for p, g in grp.items()}
            tr = tr[tr["pep"].map(side) == 0]
            te = te[te["pep"].map(side) == 1]
            # bidirectional subsequence exclusion at the OUTER split
            if not te.empty and not tr.empty:
                keep = ~bidirectional_subseq_mask(te["pep"].values, tr["pep"].values)
                te = te[keep]
            te = te.reset_index(drop=True)
            dc = dc[dc["pep"].map(side).fillna(1) == 1].reset_index(drop=True)
            if len(tr) < 200 or te.empty:
                print(f"  {held}: split too small, skipped", flush=True); continue

        Xtr, ytr = X(tr), tr.label.values
        oof = np.zeros(len(tr))
        if args.mode == "disjoint-gcal":
            # inner folds are protein-disjoint too, so the threshold is chosen on
            # peptides whose proteins the fold model never saw -- otherwise the
            # calibration is optimistic and the target is overshot on test
            g = tr["pep"].map(grp).astype(str).values
            splitter = StratifiedGroupKFold(3, shuffle=True,
                                            random_state=42).split(Xtr, ytr, g)
        else:
            splitter = StratifiedKFold(3, shuffle=True, random_state=42).split(Xtr, ytr)
        scored = np.zeros(len(tr), bool)
        fold_of = np.full(len(tr), -1)
        inner_removed = 0
        peps_tr = tr["pep"].values
        for _k, (a, b) in enumerate(splitter):
            m = XGBClassifier(**P); m.fit(Xtr.iloc[a], ytr[a])
            if args.mode == "disjoint-gcal":
                # the OUTER mask alone leaves the calibration fold sharing
                # subsequences with the fold that trained the model, which is
                # exactly the optimism the threshold is supposed to exclude
                drop = bidirectional_subseq_mask(peps_tr[b], peps_tr[a])
                inner_removed += int(drop.sum())
                b = b[~drop]
                if not len(b):
                    continue
            oof[b] = m.predict_proba(Xtr.iloc[b])[:, 1]
            scored[b] = True
            fold_of[b] = _k
        # rows never scored are EXCLUDED, never zero-filled: a zero would be read
        # as a confident negative and would bias the threshold downward
        if args.fold_averaged_thresholds:
            # The published main-table method derives a threshold on EACH
            # calibration fold and averages them. Cutting once on the pooled
            # out-of-fold scores gives a different number; that difference is
            # what separated the route tables from Table 1.
            per_fold = {t: [] for t in TARGETS}
            for _k in range(3):
                m_ = scored & (fold_of == _k)
                if not m_.any():
                    continue
                for t, c in calibrate(ytr[m_], oof[m_], TARGETS).items():
                    per_fold[t].append(c)
            thr = {t: float(np.mean(v)) if v else np.inf
                   for t, v in per_fold.items()}
        else:
            thr = calibrate(ytr[scored], oof[scored], TARGETS)
        mdl = XGBClassifier(**P); mdl.fit(Xtr, ytr)

        pte = mdl.predict_proba(X(te))[:, 1]
        pdc = mdl.predict_proba(X(dc))[:, 1]
        yte = te.label.values
        auc = roc_auc_score(yte, pte)
        rid = uname
        for t in TARGETS:
            sel = pte >= thr[t]
            hit = te.loc[sel, ["pep", "src_run"]].copy()
            n, tp = int(sel.sum()), int(yte[sel].sum())     # run-peptide records
            # own-run flags: each accepted record judged against its own run
            hit["in_diann_1pct"] = [q in base_by_run[r_] for q, r_
                                    in zip(hit["pep"], hit["src_run"])]
            hit["in_truth"] = [q in truth_by_run[r_] for q, r_
                               in zip(hit["pep"], hit["src_run"])]
            new = int((~hit["in_diann_1pct"]).sum())        # records, not peptides
            new_true = int((~hit["in_diann_1pct"] & hit["in_truth"]).sum())
            acc = set(hit["pep"])                           # distinct peptides
            # persist the accepted peptide set: without it, beyond-DIA-NN and any
            # cross-route overlap claim cannot be independently reconstructed
            acc_dir = Path("results/revision/provenance/msfragger_accepted_v2")
            acc_dir.mkdir(parents=True, exist_ok=True)
            hit.sort_values(["src_run", "pep"]).to_csv(
                acc_dir / f"{args.tissue}_{args.mode}_{rid}_target{t:.0f}.csv",
                index=False)
            rows.append(dict(run=rid, n_runs_in_unit=len(held_runs),
                             target=t, auc=round(auc, 4),
                             scorer_sha256=SCORER_SHA, tissue=args.tissue,
                             mode=args.mode,
                             helper_sha256=helper_sha,
                             gene_linked=bool(gmap),
                             candidates=len(te), ceiling=int(yte.sum()),
                             accepted=n, accepted_peptides=len(acc), true=tp,
                             inner_removed=inner_removed,
                             calib_rows_used=int(scored.sum()),
                             calib_rows_total=len(tr),
                             rdr=round(100*(n-tp)/n, 3) if n else np.nan,
                             pct_ceiling=round(100*tp/yte.sum(), 2) if yte.sum() else np.nan,
                             beyond_diann=new, beyond_diann_true=new_true,
                             diann_baseline=base_sum,
                             diann_baseline_union=len(base),
                             decoys_in=int((pdc >= thr[t]).sum())))
        pd.DataFrame(rows).to_csv(out, index=False)
        last = [r for r in rows if r["run"] == rid and r["target"] == 5.0][0]
        print(f"  {rid:<9} AUC {auc:.4f} | @5%: {last['accepted']:5,} acc "
              f"{last['rdr']:5.2f}% RDR | beyond DIA-NN {last['beyond_diann_true']:4,} true",
              flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)

    ledger = Path(str(out).replace(".csv", ".ledger.csv"))
    pd.DataFrame([{"pin": str(ROOT / f"{r}.pin"),
                   "sha256": hashlib.sha256((ROOT / f"{r}.pin").read_bytes()).hexdigest(),
                   "bytes": (ROOT / f"{r}.pin").stat().st_size} for r in runs]
                 ).to_csv(ledger, index=False)
    n_scored = d["run"].nunique() if len(d) else 0
    exp = len(units) * len(TARGETS)
    print(f"\nsaved {len(d)} rows -> {out}")
    print(f"ledger -> {ledger}  ({len(runs)} .pin hashed)")
    print(f"gene FASTA {GENE_FASTA['path']} sha {str(GENE_FASTA['sha256'])[:16]}")
    print(f"completeness: {len(runs)} runs -> {len(units)} units, {n_scored} scored, "
          f"{len(d)}/{exp} rows "
          f"{'OK' if len(d) == exp else 'INCOMPLETE (splits skipped)'}")
    print(f"\n{'target':>7}{'accepted':>10}{'true':>8}{'RDR':>8}{'%ceil':>8}"
          f"{'beyond DIA-NN':>15}{'true':>8}{'decoys':>8}")
    for t in TARGETS:
        s = d[d.target == t]
        a, tp = s.accepted.sum(), s.true.sum()
        print(f"{t:>6.0f}%{a:>10,}{tp:>8,}{100*(a-tp)/a:>7.2f}%"
              f"{100*tp/s.ceiling.sum():>7.1f}%{s.beyond_diann.sum():>15,}"
              f"{s.beyond_diann_true.sum():>8,}{s.decoys_in.sum():>8,}")


if __name__ == "__main__":
    main()
