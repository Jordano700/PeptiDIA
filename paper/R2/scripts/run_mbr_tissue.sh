#!/usr/bin/env bash
# =============================================================================
# MBR / EMPIRICAL-LIBRARY COMPARISON, ANY TISSUE
# =============================================================================
# Generalisation of run_mbr_comparison.sh, which was hard-wired to liver. Same
# four searches, against the NORMAL database (the entrapment versions live in
# run_entrapment_mbr.sh and answer a different question).
#
#   B    MBR across all fast files, 1% FDR    -> what MBR alone delivers
#   B20  MBR across all fast files, 20% FDR   -> pool at the paper's other level
#   B50  MBR across all fast files, 50% FDR   -> the pool PeptiDIA rescores
#   C1   empirical library from the TRAINING long gradients
#   C2   held-out fast file vs that library, 1% FDR
#
# The paper reports both FDR20 and FDR50 candidate pools, so MBR is run at both
# to keep the comparison in the manuscript's own units.
#
# The library is built from the TRAINING long gradients only. Including the
# held-out sample's own long gradient would be the answer key -- RDR would be
# ~0 by construction. Easiest mistake to make here.
#
# Held-out specimen is chosen the same way as run_entrapment_tissue.sh, by
# PATIENT rather than by filename: Artere carries the same patient under several
# treatments (GC7_C91_01 and VEH_C91_01 are both C91) and Coeur runs technical
# triplicates, so splitting on the run id alone would leave the held-out
# specimen in training.
#
#   bash dev/revision/run_mbr_tissue.sh Colon mouse
#   bash dev/revision/run_mbr_tissue.sh Coeur human --dry-run
# =============================================================================

set -uo pipefail

TISSUE=${1:?usage: run_mbr_tissue.sh <tissue> <mouse|human> [--dry-run] [--threads N]}
SPECIES=${2:?usage: run_mbr_tissue.sh <tissue> <mouse|human> [--dry-run] [--threads N]}
shift 2

DRY=0; THREADS=12
while [[ $# -gt 0 ]]; do
  case $1 in
    --dry-run) DRY=1 ;;
    --threads) THREADS=$2; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

D=/home/jordano/dia_gradient_identification
DIANN=$D/archived/software/software/DIA-NN/DIA-NN-2.2.0-Academia-Linux/diann-2.2.0/diann-linux

case $SPECIES in
  mouse) FASTA=$D/organized/analysis/enhanced_peptide_validator/UP000000589_10090.fasta
         PREDLIB=$D/diann_pipeline/mouse_spectral_library.predicted.predicted.speclib
         FASTDIR=$D/diann_pipeline/output/mouse_samples_complete/$TISSUE/mzml ;;
  human) FASTA=$D/archived/organized/data/spectral_library/UP000005640_9606.fasta
         PREDLIB=$D/diann_pipeline/human_spectral_library.predicted.speclib
         FASTDIR=$D/diann_pipeline/output/human_samples_complete/$TISSUE/mzml ;;
  *) echo "species must be mouse or human" >&2; exit 2 ;;
esac
LONGDIR=$D/diann_pipeline/output/30spd_ground_truth/$TISSUE/mzml
OUT=/home/jordano/PeptiDIA/results/revision/mbr_$TISSUE

COMMON=(--cut "K*,R*" --missed-cleavages 1 --met-excision --unimod4 --var-mods 0
        --min-pep-len 7 --max-pep-len 30 --min-pr-charge 1 --max-pr-charge 4
        --min-pr-mz 300 --max-pr-mz 1800 --min-fr-mz 200 --max-fr-mz 1800)

for p in "$FASTA" "$PREDLIB"; do
  [[ -s "$p" ]] || { echo "MISSING: $p" >&2; exit 1; }
done
[[ -d "$FASTDIR" ]] || { echo "MISSING fast dir: $FASTDIR" >&2; exit 1; }
[[ -d "$LONGDIR" ]] || { echo "MISSING long dir: $LONGDIR" >&2; exit 1; }
mkdir -p "$OUT"/{B_mbr_fdr1,B20_mbr_fdr20,B50_mbr_fdr50,C1_libbuild,C2_libsearch}

ids=()
for f in "$FASTDIR"/*.mzML; do
  b=$(basename "$f" .mzML); ids+=("${b#*_${TISSUE}_}")
done
IFS=$'\n' ids=($(sort <<<"${ids[*]}")); unset IFS
[[ ${#ids[@]} -ge 3 ]] || { echo "only ${#ids[@]} runs in $FASTDIR" >&2; exit 1; }

patient_of () { local s=$1; s=${s%_[0-9][0-9]}; echo "${s##*_}"; }

HELD_PAT=$(patient_of "${ids[-1]}")
held_ids=(); train_ids=()
for i in "${ids[@]}"; do
  [[ $(patient_of "$i") == "$HELD_PAT" ]] && held_ids+=("$i") || train_ids+=("$i")
done
HELD=${held_ids[0]}
echo "$TISSUE ($SPECIES): ${#ids[@]} runs | held out $HELD (patient $HELD_PAT)"
echo "training: ${train_ids[*]}"

fast_all=(); for i in "${ids[@]}"; do fast_all+=(--f "$FASTDIR"/*_"${TISSUE}"_"$i".mzML); done
held_f=(--f "$FASTDIR"/*_"${TISSUE}"_"$HELD".mzML)

# n_long counts FILES; long_train holds two array elements per file ("--f" and
# the path), so ${#long_train[@]} is twice the file count and must not be used
# as the guard.
long_train=(); missing=(); n_long=0
for i in "${train_ids[@]}"; do
  m=$(ls "$LONGDIR"/*_"${TISSUE}"_"$i".mzML 2>/dev/null | head -1)
  if [[ -n "$m" ]]; then long_train+=(--f "$m"); n_long=$((n_long + 1))
  else missing+=("$i"); fi
done
[[ ${#missing[@]} -gt 0 ]] && echo "NOTE: no long gradient for: ${missing[*]}"
[[ $n_long -ge 2 ]] || { echo "fewer than 2 training long gradients" >&2; exit 1; }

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

run "B MBR 1% FDR" "$OUT/B_mbr_fdr1/report.parquet" "$OUT/B_mbr_fdr1/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/B_mbr_fdr1/report.tsv" \
  --qvalue 0.01 --reanalyse --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

run "B20 MBR 20% FDR" "$OUT/B20_mbr_fdr20/report.parquet" "$OUT/B20_mbr_fdr20/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/B20_mbr_fdr20/report.tsv" \
  --qvalue 0.2 --reanalyse --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

run "B50 MBR 50% FDR" "$OUT/B50_mbr_fdr50/report.parquet" "$OUT/B50_mbr_fdr50/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/B50_mbr_fdr50/report.tsv" \
  --qvalue 0.5 --reanalyse --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

run "C1 empirical library from $n_long training long gradients" \
  "$OUT/C1_libbuild/report.parquet" "$OUT/C1_libbuild/diann.log" \
  "${long_train[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/C1_libbuild/report.tsv" \
  --qvalue 0.01 --reanalyse --gen-spec-lib --matrices "${COMMON[@]}" \
  --threads $THREADS --verbose 1 || exit 1

EMPLIB=$(ls "$OUT"/C1_libbuild/report-lib.* 2>/dev/null | head -1)
[[ $DRY -eq 1 ]] && EMPLIB="$OUT/C1_libbuild/report-lib.parquet"
[[ -n "$EMPLIB" ]] || { echo "C1 produced no library" >&2; exit 1; }

run "C2 held-out $HELD vs empirical library" \
  "$OUT/C2_libsearch/report.parquet" "$OUT/C2_libsearch/diann.log" \
  "${held_f[@]}" --lib "$EMPLIB" --fasta "$FASTA" --out "$OUT/C2_libsearch/report.tsv" \
  --qvalue 0.01 --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

if [[ $DRY -eq 0 ]]; then
  echo "$HELD" > "$OUT/held_out_id.txt"
  printf '%s\n' "${train_ids[@]}" > "$OUT/train_ids.txt"
fi
echo; echo "$TISSUE MBR done -> $OUT (held out $HELD)"
