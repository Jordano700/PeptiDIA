#!/usr/bin/env python3
"""Rebuild supplementary Figure S7 (SHAP) on the 86-feature set.

The published figure showed Precursor.Lib.Index in all four panels, which
contradicts the revision, which removed that feature. No builder for the original composite
survived, so this reproduces its layout from the published PNG -- 2x2 panels,
purple for within-tissue and cyan for cross-tissue, top ten features by mean
|SHAP|, points coloured light-to-dark by feature value.

Protocol matches export_table_s7_86.py so the figure and Table S7 describe the
same models: one model per tissue per condition, within-tissue trained on that
tissue's runs and cross-tissue on the other five. SHAP values are computed on
each tissue's own rows and concatenated across the six tissues, which is the
per-tissue-then-pool logic Table S7 uses for gain.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0]))  # dev/revision
sys.path.insert(0, str(HERE.parents[2] / "src"))
warnings.filterwarnings("ignore")

import shap  # noqa: E402
from peptidia.core.peptide_validator_api import PeptideValidatorAPI  # noqa: E402
from peptidia.core.dataset_utils import get_all_available_methods  # noqa: E402
from paper_protocol_gene_disjoint import load_rows  # noqa: E402

NAMES = {"Artere": "Artery", "Coeur": "Heart", "Colon": "Colon",
         "Foie": "Liver", "Gras": "Adipose", "Ileon": "Ileum"}
FEATURE_SELECTION = {
    "use_diann_quality": True, "use_sequence_features": True,
    "use_ms_features": True, "use_statistical_features": True,
    "use_library_features": True, "feature_mode": "peptidia",
    "excluded_features": ["source_fdr", "Precursor.Lib.Index"],
}
# Display names taken verbatim from the published figure; every other feature
# keeps its raw column name there, so anything absent here is left untouched.
PRETTY = {
    "PG.Q.Value": "Protein Q-Value", "GG.Q.Value": "Gene Group Q-Value",
    "Global.PG.Q.Value": "Global Protein Q-Value", "PG.PEP": "Protein PEP",
    "Precursor.Charge": "Precursor Charge", "sequence_length": "Peptide Length",
    "aa_count_C": "Cysteine Count", "aa_count_M": "Methionine Count",
    "aa_freq_C": "Cysteine Freq", "aa_freq_M": "Methionine Freq",
}
WITHIN, CROSS = "#966BF6", "#1EBCD7"
PER_TISSUE = 500          # rows explained per tissue, 3000 points per panel
TOP_N = 10
ROUTE = sys.argv[1] if len(sys.argv) > 1 else "FASTA"   # FASTA | MBR | LIBRARY
OUT = Path(f"results/revision/r2_assets/figures/FigureS7_{ROUTE}.png")


def cmap_for(hue):
    """Light grey (low feature value) to the panel hue (high), as published."""
    return LinearSegmentedColormap.from_list("v", ["#E4E4E6", hue])


def beeswarm(ax, sv, fv, names, hue):
    """Density-jittered strip plot, one row per feature, newest matplotlib only."""
    n = len(names)
    for i, nm in enumerate(names):
        y0 = n - 1 - i
        s, v = sv[:, i], fv[:, i]
        # vertical offset proportional to local density, as in shap's beeswarm
        counts, edges = np.histogram(s, bins=100)
        idx = np.clip(np.digitize(s, edges[1:-1]), 0, 99)
        off = np.zeros(len(s))
        for b in range(100):
            m = idx == b
            k = int(m.sum())
            if k:
                spread = min(0.38, 0.055 * np.sqrt(k))
                off[m] = np.linspace(-spread, spread, k)[np.random.permutation(k)]
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        c = np.clip((v - lo) / (hi - lo) if hi > lo else np.zeros_like(v), 0, 1)
        ax.scatter(s, y0 + off, c=c, cmap=cmap_for(hue), s=5.5,
                   linewidths=0, alpha=0.85, rasterized=True)
    ax.set_yticks(range(n))
    ax.set_yticklabels([PRETTY.get(x, x) for x in names][::-1], fontsize=10)
    ax.axvline(0, color="#8A8A8A", lw=0.9, zorder=0)
    ax.set_xlabel("SHAP Value", fontsize=10)
    ax.set_facecolor("#F7F7F7")
    ax.grid(axis="x", color="white", ls="--", lw=0.9)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.set_ylim(-0.7, n - 0.3)


def panel_data(api, methods, fdr, mode):
    """R2: SHAP values for one condition from the STRICT models, pooled over tissues.

    For each tissue: the first held-out donor of the donor-exclusion plan, protein-family
    fold 0, library-free search; the model is refitted exactly as strict_final_runner.py
    fits it (training rows strict against that fold; within mode = other donors of the
    tissue only, cross mode = the other five tissues), and
    explained on up to PER_TISSUE of that fold's test peptides.
    """
    from strict_final_runner import Data
    from strict_followup import train_rows, annotate, fold_models
    from final_standard_routes import TISSUES as FR
    global _D
    if "_D" not in globals():
        _D = Data(api)
    D = _D
    svs, fvs, cols = [], [], None
    for fr in NAMES:
        unit = next(u for u in D.plan if u["tissue"] == fr)
        others = [t for t in FR if t != fr]
        if ROUTE == "LIBRARY" and mode == "within" and fr == "Coeur":
            continue   # heart within-tissue empirical library: one training donor, not reported
        other = pd.concat([D.rows(ROUTE, t, r, fdr)[0] for t in others for r in D.methods[t]], ignore_index=True)
        train, held = train_rows(D, mode, ROUTE, fr, unit, fdr, other)
        test = pd.concat([D.rows(ROUTE, fr, r, fdr)[0] for r in held], ignore_index=True)
        test = test[~test.in_base].copy()
        train = train.copy(); annotate([train, test])
        for k, model, te in fold_models(api, 4, train, test):
            if k != 0:
                continue
            X = model.matrix(te, model.cols)
            if len(X) > PER_TISSUE:
                X = X.sample(PER_TISSUE, random_state=0)
            sv = shap.TreeExplainer(model.m).shap_values(X)
            if isinstance(sv, list):
                sv = sv[-1]
            svs.append(np.asarray(sv)); fvs.append(X.to_numpy(dtype=float)); cols = list(X.columns)
            print(f"    {NAMES[fr]:8s} {len(X):5,} explained (donor {unit['held_donor']}, fold 0)", flush=True)
            break
    return np.vstack(svs), np.vstack(fvs), cols


def main():
    from reproducible_model_api import ReproducibleModelAPI  # R2: strict model API
    from paper_tables import FEATURES
    import os; os.chdir(HERE.parents[2])
    api = ReproducibleModelAPI(threads=4)
    api.feature_selection = FEATURES.copy()
    methods = [m for m in get_all_available_methods() if m.split("_")[0] in NAMES]
    conds = [(20, "within"), (20, "cross"), (50, "within"), (50, "cross")]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 12.9), dpi=100)
    ranks = {}
    for ax, (fdr, mode) in zip(axes.flat, conds):
        label = f"FDR{fdr} {'Within' if mode == 'within' else 'Cross'}-Tissue"
        print(f"  {label}", flush=True)
        sv, fv, cols = panel_data(api, methods, fdr, mode)
        order = np.argsort(np.abs(sv).mean(0))[::-1][:TOP_N]
        names = [cols[i] for i in order]
        ranks[label] = names
        hue = WITHIN if mode == "within" else CROSS
        beeswarm(ax, sv[:, order], fv[:, order], names, hue)
        ax.set_title(label, color=hue, fontsize=13, fontweight="bold", pad=12)

    h = [plt.Line2D([], [], marker="s", ls="", ms=11, mfc=c, mec="#5A5A5A",
                    label=t) for c, t in ((WITHIN, "Within-Tissue"),
                                          (CROSS, "Cross-Tissue"))]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=True,
               fontsize=12, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.012, "Point color: feature value (light=low, dark=high)",
             ha="center", fontsize=11, style="italic", color="#555555")
    fig.tight_layout(rect=(0, 0.028, 1, 0.962))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, facecolor="white")
    print(f"\nwrote {OUT}")

    bad = [c for c, n in ranks.items() if "Precursor.Lib.Index" in n]
    if bad:
        raise SystemExit(f"Precursor.Lib.Index still shown in {bad}")
    for c, n in ranks.items():
        print(f"  {c:22s} " + ", ".join(n[:5]))
    print("\nPrecursor.Lib.Index absent from all four panels.")


if __name__ == "__main__":
    main()
