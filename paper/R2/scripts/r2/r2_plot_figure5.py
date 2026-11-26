#!/usr/bin/env python3
"""Figure 5 redrawn from the 86-feature rankings.

Same layout, colours and labelling as the published figure -- 2x2 panels, top
ten features per condition, horizontal bars with standard-deviation whiskers --
so it reads as the same figure. Only the values change, and with them the order
of the top four, which the regenerated Table S7 now reports differently.

Bar fills are the published ones, sampled from the embedded PNG: #966BF6 for
within-tissue, #1EBCD7 for cross-tissue.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

SRC = Path("/home/jordano/PeptiDIA/results/revision/r2_assets/fig_inputs/TABLE_S7_strict.csv")  # R2: strict v2 data
OUT = Path("/home/jordano/PeptiDIA/results/revision/r2_assets/figures")  # R2
WITHIN, CROSS = "#966BF6", "#1EBCD7"
PANELS = [("FDR20 Within-Tissue", WITHIN), ("FDR20 Cross-Tissue", CROSS),
          ("FDR50 Within-Tissue", WITHIN), ("FDR50 Cross-Tissue", CROSS)]
NICE = {
    "Global.PG.Q.Value": "Global Protein Q-Value", "PG.Q.Value": "Protein Q-Value",
    "PG.PEP": "Protein PEP", "GG.Q.Value": "Gene Group Q-Value",
    "aa_count_C": "Cysteine Count", "aa_freq_C": "Cysteine Frequency",
    "aa_count_M": "Methionine Count", "aa_freq_M": "Methionine Frequency",
    "Precursor.Charge": "Precursor Charge", "sequence_length": "Peptide Length",
    "Global.Peptidoform.Q.Value": "Global Peptidoform Q-Value",
    "Proteotypic": "Proteotypic", "Genes.MaxLFQ.Quality": "Genes MaxLFQ Quality",
    "PG.MaxLFQ.Quality": "Protein MaxLFQ Quality", "Genes.MaxLFQ": "Genes MaxLFQ",
    "Ms1.Profile.Corr": "MS1 Profile Correlation", "Quantity.Quality": "Quantity Quality",
    "Global.Q.Value": "Global Q-Value", "Q.Value": "Q-Value", "PEP": "PEP",
    "PG.MaxLFQ": "Protein MaxLFQ", "aa_count_W": "Tryptophan Count",
    "aa_count_R": "Arginine Count", "Evidence": "Evidence",
}


def main(src=SRC, name="Figure5"):
    d = pd.read_csv(src).rename(columns={"No.": "No", "Mean Importance": "Mean",
                                         "Std Importance": "Std"})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.8))
    unmapped = set()
    for ax, (cond, colour) in zip(axes.ravel(), PANELS):
        sub = d[d.Condition == cond].head(10).iloc[::-1]     # largest at top
        names = []
        for f in sub.Feature:
            if f not in NICE:
                unmapped.add(f)
            names.append(NICE.get(f, f))
        y = range(len(sub))
        ax.barh(y, sub.Mean, xerr=sub.Std, color=colour, edgecolor="black",
                linewidth=.7, height=.72,
                error_kw=dict(ecolor="black", elinewidth=1.1, capsize=3))
        for i, (v, s) in enumerate(zip(sub.Mean, sub.Std)):
            ax.text(v + s + sub.Mean.max() * .02, i, f"{v:.0f}",
                    va="center", fontsize=9)
        ax.set_yticks(list(y))
        ax.set_yticklabels(names, fontsize=10)
        ax.set_xlim(0, (sub.Mean + sub.Std).max() * 1.22)
        ax.set_title(cond, fontsize=12, fontweight="bold")
        ax.set_xlabel("Mean Feature Importance (Gain)", fontsize=10,
                      fontweight="bold")
        ax.set_facecolor("#F7F7F7")
        ax.grid(axis="x", color="white", lw=1.1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.legend(handles=[Patch(facecolor=WITHIN, edgecolor="black", label="Within-Tissue"),
                        Patch(facecolor=CROSS, edgecolor="black", label="Cross-Tissue")],
               loc="upper center", ncol=2, frameon=True, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600,
                    facecolor="white", bbox_inches="tight")
    plt.close(fig)
    from PIL import Image
    im = Image.open(OUT / f"{name}.png")
    print(f"wrote {OUT/(name+'.png')}  {im.size[0]}x{im.size[1]} px "
          f"({im.size[0]/6.5:.0f} dpi at 6.5 in)")
    if unmapped:
        print("features without a display name:", sorted(unmapped))
    for cond, _ in PANELS:
        top = d[d.Condition == cond].head(10)
        print(f"  {cond:22s} " + ", ".join(f"{NICE.get(f,f)}" for f in top.Feature[:4]))


if __name__ == "__main__":
    main()
