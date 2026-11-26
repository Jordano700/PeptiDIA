#!/usr/bin/env bash
# =============================================================================
# MBR AGAINST THE ENTRAPMENT DATABASE   (the last method without an FDP number)
# =============================================================================
# MBR is the lookup done properly: instead of blind set membership it requires
# retention-time and fragment evidence in the target run before transferring an
# id. Whether that discipline actually buys anything can only be answered with a
# metric that is independent of the long gradients -- i.e. entrapment FDP.
#
#   E5   all fast files, --reanalyse, 1% FDR   -> what MBR delivers
#   E6   all fast files, --reanalyse, 50% FDR  -> the pool PeptiDIA rescores on
#                                                 top of MBR, and the pool the
#                                                 lookup baseline draws from
#
# Reuses the per-species predicted library built by run_entrapment_tissue.sh.
#
#   bash dev/revision/run_entrapment_mbr.sh Foie mouse
# =============================================================================

set -uo pipefail

TISSUE=${1:?usage: run_entrapment_mbr.sh <tissue> <mouse|human> [--dry-run]}
SPECIES=${2:?usage: run_entrapment_mbr.sh <tissue> <mouse|human> [--dry-run]}
DRY=0; [[ "${3:-}" == "--dry-run" ]] && DRY=1

D=/home/jordano/dia_gradient_identification
DIANN=$D/archived/software/software/DIA-NN/DIA-NN-2.2.0-Academia-Linux/diann-2.2.0/diann-linux
THREADS=14

case $SPECIES in
  mouse) FASTA=/home/jordano/PeptiDIA/results/revision/mouse_plus_entrapment_v2.fasta
         FASTDIR=$D/diann_pipeline/output/mouse_samples_complete/$TISSUE/mzml ;;
  human) FASTA=/home/jordano/PeptiDIA/results/revision/human_plus_entrapment.fasta
         FASTDIR=$D/diann_pipeline/output/human_samples_complete/$TISSUE/mzml ;;
  *) echo "species must be mouse or human" >&2; exit 2 ;;
esac

OUT=/home/jordano/PeptiDIA/results/revision/entrap_$TISSUE
E0DIR=/home/jordano/PeptiDIA/results/revision/entrap_predlib_$SPECIES
PREDLIB=$(ls -S "$E0DIR"/*.speclib 2>/dev/null | head -1)
# Liver was run before the per-species layout existed; fall back to its own dir.
[[ -n "$PREDLIB" ]] || PREDLIB=$(ls -S "$OUT"/E0_predicted/*.speclib 2>/dev/null | head -1)
[[ -n "$PREDLIB" ]] || { echo "no predicted library found for $SPECIES" >&2; exit 1; }

COMMON=(--cut "K*,R*" --missed-cleavages 1 --met-excision --unimod4 --var-mods 0
        --min-pep-len 7 --max-pep-len 30 --min-pr-charge 1 --max-pr-charge 4
        --min-pr-mz 300 --max-pr-mz 1800 --min-fr-mz 200 --max-fr-mz 1800)

mkdir -p "$OUT"/{E5_mbr_fdr1,E6_mbr_fdr50}
fast_all=(); for f in "$FASTDIR"/*.mzML; do fast_all+=(--f "$f"); done
echo "$TISSUE ($SPECIES): ${#fast_all[@]} runs / 2 = $(( ${#fast_all[@]} / 2 )) files"
echo "library: $PREDLIB"

run () {
  local label=$1 marker=$2 log=$3; shift 3
  echo; echo "############ $TISSUE  $label ############"
  if [[ $DRY -eq 0 && -s "$marker" ]]; then echo "already done, skipping"; return 0; fi
  [[ $DRY -eq 1 ]] && { printf '%q ' "$DIANN" "$@"; echo; return 0; }
  local t0=$SECONDS
  "$DIANN" "$@" > "$log" 2>&1
  local rc=$?
  printf '%s %s rc=%d after %dm\n' "$TISSUE" "$label" $rc $(( (SECONDS-t0)/60 ))
  [[ $rc -eq 0 ]] || { echo "FAILED - see $log" >&2; tail -20 "$log" >&2; return 1; }
}

run "E5 MBR, 1% FDR" "$OUT/E5_mbr_fdr1/report.parquet" "$OUT/E5_mbr_fdr1/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E5_mbr_fdr1/report.tsv" \
  --qvalue 0.01 --reanalyse --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

run "E6 MBR, 50% FDR" "$OUT/E6_mbr_fdr50/report.parquet" "$OUT/E6_mbr_fdr50/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E6_mbr_fdr50/report.tsv" \
  --qvalue 0.5 --reanalyse --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

echo; echo "$TISSUE MBR entrapment done -> $OUT"
