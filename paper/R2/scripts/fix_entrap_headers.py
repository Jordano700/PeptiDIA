#!/usr/bin/env python3
"""
One-off repair of the entrapment FASTA headers.

The first version wrote  >ENTRAP_tr|A0A075B5P9|A0A075B5P9_MOUSE
DIA-NN parses "db|ACCESSION|NAME" and keys every protein on the MIDDLE field, so
that header was reported under accession A0A075B5P9 -- exactly the same
accession as its target counterpart. The two halves of the database collapsed
into one (DIA-NN logged 21,785 proteins instead of ~43,570) and no entrapment
hit could ever be counted.

This rewrites the tag into the accession field instead:
        >tr|ENTRAP_A0A075B5P9|ENTRAP_A0A075B5P9_MOUSE

Only header lines change; the shuffled sequences are untouched, so the
verification done when the database was generated (0 peptides shared with the
target, matching length distribution and composition) still holds.
"""

import sys
from pathlib import Path

SRC = Path("/home/jordano/PeptiDIA/results/revision/mouse_plus_entrapment.fasta")
DST = Path("/home/jordano/PeptiDIA/results/revision/mouse_plus_entrapment_v2.fasta")
TAG = "ENTRAP_"


def fix(header):
    """>ENTRAP_tr|ACC|NAME rest   ->   >tr|ENTRAP_ACC|ENTRAP_NAME rest"""
    body = header[1:]
    first, _, rest = body.partition(" ")
    if not first.startswith(TAG):
        return header
    parts = first[len(TAG):].split("|")
    if len(parts) >= 3:
        parts[1] = TAG + parts[1]
        parts[2] = TAG + parts[2]
        first = "|".join(parts)
    else:
        first = TAG + first[len(TAG):]
    return f">{first} {rest}".rstrip()


def main():
    n_tgt = n_ent = 0
    with open(SRC) as fh, open(DST, "w") as out:
        for line in fh:
            if line.startswith(">"):
                if TAG in line:
                    n_ent += 1
                    out.write(fix(line.rstrip()) + "\n")
                    continue
                n_tgt += 1
            out.write(line)
    print(f"wrote {DST}")
    print(f"  target proteins     {n_tgt:,}")
    print(f"  entrapment proteins {n_ent:,}")
    if n_tgt != n_ent:
        print("WARNING: ratio is not 1:1, the FDP formula assumes it is",
              file=sys.stderr)


if __name__ == "__main__":
    main()
