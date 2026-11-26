#!/usr/bin/env bash
# =============================================================================
# ENTRAPMENT SEARCHES -- liver
# =============================================================================
#
# Every method is re-run against a database of 21,803 real mouse proteins plus
# 21,803 shuffled entrapment proteins (K/R frozen, zero peptide overlap with the
# target). A hit to an entrapment protein is definitively wrong, so
#
#     FDP = E * 2 / N          E = accepted entrapment peptides
#                              N = total accepted peptides
#
# gives one number that means the same thing for every method -- unlike RDR,
# which is inflated for any pool built from long-gradient information (measured
# on sample 685: FASTA pool 16% "true", MBR pool 41%, library pool 84%).
#
# STEPS
#   E0  predict the spectral library from the doubled FASTA (once, reused)
#   E1  10 fast files, independent, 1% FDR    -> baseline
#   E2  10 fast files, independent, 50% FDR   -> PeptiDIA candidate pool + training
#   E3  9 training long gradients + --gen-spec-lib -> empirical library
#   E4  held-out fast file vs that library, 1% FDR
#
# MBR (--reanalyse) is deliberately left out of this first pass to keep the
# runtime manageable; add it once E0-E4 confirm the FDP numbers are sane.
#
# The search space doubles, so expect roughly 2x the runtime of the equivalent
# non-entrapment run.
#
# Usage
#   bash dev/revision/run_entrapment.sh --dry-run
#   bash dev/revision/run_entrapment.sh
# =============================================================================

set -uo pipefail

D=/home/jordano/dia_gradient_identification
DIANN=$D/archived/software/software/DIA-NN/DIA-NN-2.2.0-Academia-Linux/diann-2.2.0/diann-linux
# v2 = tag moved inside the accession field. The first version prefixed the whole
# header (">ENTRAP_sp|P12345|..."), and DIA-NN keys proteins on the middle field,
# so entrapment proteins were reported under their target's accession and could
# not be counted. See dev/revision/fix_entrap_headers.py.
FASTA=/home/jordano/PeptiDIA/results/revision/mouse_plus_entrapment_v2.fasta
FASTDIR=$D/diann_pipeline/output/mouse_samples_complete/Foie/mzml
LONGDIR=$D/diann_pipeline/output/30spd_ground_truth/Foie/mzml

OUT=/home/jordano/PeptiDIA/results/revision/entrap_foie
# DIA-NN strips the extension off --out-lib and appends ".predicted.speclib" of
# its own, so the requested name and the written name are never the same. Ask for
# a plain name and resolve the real one by glob afterwards.
PREDLIB_REQ=$OUT/E0_predicted/entrap_lib.speclib
PREDLIB=$OUT/E0_predicted/entrap_lib.predicted.speclib
THREADS=14
TRAIN=(676 677 678 679 680 681 682 683 684)
HELD=685

# search parameters copied from the manuscript's Methods
COMMON=(--cut "K*,R*" --missed-cleavages 1 --met-excision --unimod4 --var-mods 0
        --min-pep-len 7 --max-pep-len 30 --min-pr-charge 1 --max-pr-charge 4
        --min-pr-mz 300 --max-pr-mz 1800 --min-fr-mz 200 --max-fr-mz 1800)

DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
[[ -s "$FASTA" ]] || { echo "MISSING entrapment fasta: $FASTA" >&2; exit 1; }
mkdir -p "$OUT"/{E0_predicted,E1_baseline,E2_pool50,E3_libbuild,E4_libsearch}

fast_all=(); for s in "${TRAIN[@]}" $HELD; do
  fast_all+=(--f "$(ls "$FASTDIR"/*300SPD_Foie_${s}_*.mzML | head -1)"); done
long_train=(); for s in "${TRAIN[@]}"; do
  long_train+=(--f "$(ls "$LONGDIR"/*30SPD_Foie_${s}_*.mzML | head -1)"); done
held_f=(--f "$(ls "$FASTDIR"/*300SPD_Foie_${HELD}_*.mzML | head -1)")

run () {
  local label=$1 marker=$2 log=$3; shift 3
  echo; echo "############ $label ############"
  if [[ $DRY -eq 0 && -s "$marker" ]]; then echo "already done, skipping"; return 0; fi
  printf '%q ' "$DIANN" "$@"; echo
  [[ $DRY -eq 1 ]] && return 0
  local t0=$SECONDS
  "$DIANN" "$@" > "$log" 2>&1
  local rc=$?
  printf '%s rc=%d after %dm\n' "$label" "$rc" $(( (SECONDS-t0)/60 ))
  [[ $rc -eq 0 ]] || { echo "FAILED - see $log" >&2; tail -20 "$log" >&2; return 1; }
}

# ---- E0: predict the library once from the doubled FASTA --------------------
run "E0  predict library from target+entrapment FASTA" "$PREDLIB" "$OUT/E0_predicted/diann.log" \
  --fasta "$FASTA" --fasta-search --gen-spec-lib --predictor \
  --out-lib "$PREDLIB_REQ" --out "$OUT/E0_predicted/report.tsv" \
  "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

if [[ $DRY -eq 0 && ! -s "$PREDLIB" ]]; then
  found=$(ls -S "$OUT"/E0_predicted/*.speclib 2>/dev/null | head -1)
  [[ -n "$found" ]] || { echo "E0 produced no spectral library" >&2; exit 1; }
  [[ "$found" == "$PREDLIB" ]] || { echo "resolving predicted library -> $found"; PREDLIB=$found; }
fi

# Sanity check: both halves of the database must survive into the library.
grep -E "Library contains .* proteins" "$OUT/E0_predicted"/*.log.txt 2>/dev/null | tail -1

# ---- E1: baseline, each file searched alone, 1% FDR -------------------------
run "E1  10 fast files, 1% FDR" "$OUT/E1_baseline/report.parquet" "$OUT/E1_baseline/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E1_baseline/report.tsv" \
  --qvalue 0.01 --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

# ---- E2: 50% FDR pool for PeptiDIA -----------------------------------------
run "E2  10 fast files, 50% FDR" "$OUT/E2_pool50/report.parquet" "$OUT/E2_pool50/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E2_pool50/report.tsv" \
  --qvalue 0.5 --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

# ---- E3: empirical library from the 9 TRAINING long gradients ---------------
run "E3  empirical library from 9 training long gradients" \
  "$OUT/E3_libbuild/report.parquet" "$OUT/E3_libbuild/diann.log" \
  "${long_train[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E3_libbuild/report.tsv" \
  --qvalue 0.01 --reanalyse --gen-spec-lib --matrices "${COMMON[@]}" \
  --threads $THREADS --verbose 1 || exit 1

EMPLIB=$(ls "$OUT"/E3_libbuild/report-lib.* 2>/dev/null | head -1)
[[ $DRY -eq 1 ]] && EMPLIB="$OUT/E3_libbuild/report-lib.parquet"
[[ -n "$EMPLIB" ]] || { echo "E3 produced no library" >&2; exit 1; }

# ---- E4: held-out fast file vs the empirical library ------------------------
run "E4  held-out file vs empirical library, 1% FDR" \
  "$OUT/E4_libsearch/report.parquet" "$OUT/E4_libsearch/diann.log" \
  "${held_f[@]}" --lib "$EMPLIB" --fasta "$FASTA" --out "$OUT/E4_libsearch/report.tsv" \
  --qvalue 0.01 --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

echo; echo "=========================================================="
echo "entrapment searches done -> $OUT"
echo "next: count ENTRAP_ hits per method and compute FDP = E*2/N"
echo "=========================================================="
