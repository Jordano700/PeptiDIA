#!/usr/bin/env bash
# =============================================================================
# ENTRAPMENT SEARCHES, ANY TISSUE
# =============================================================================
# Generalisation of run_entrapment.sh, which was hard-wired to liver.
#
#   bash dev/revision/run_entrapment_tissue.sh Colon  mouse
#   bash dev/revision/run_entrapment_tissue.sh Artere human
#   bash dev/revision/run_entrapment_tissue.sh Colon  mouse --dry-run
#
# Sample ids are DISCOVERED from the mzML filenames rather than hard-coded,
# because the naming differs by tissue:
#     Colon_676_01          Artere_CTL_C139_01          Coeur_A08_01
# The id is whatever follows the tissue name, and the fast file is paired to the
# long-gradient file carrying the same id.
#
# The held-out sample is the LAST id in sorted order unless --held is given.
#
# COEUR IS A SPECIAL CASE: A08_01/_02/_03 are technical replicates of ONE
# specimen. Holding out a single replicate would leave its siblings in training.
# Pass --held-prefix A55 to hold out a whole specimen instead.
#
# STEPS  (E0 is per SPECIES and is reused across tissues)
#   E0  predict the spectral library from the doubled FASTA
#   E1  all fast files, 1% FDR    -> baseline
#   E2  all fast files, 50% FDR   -> PeptiDIA candidate pool + training rows
#   E3  training long gradients + --gen-spec-lib -> empirical library
#   E4  held-out fast file vs that library, 1% FDR
#
# Roughly 3 h per tissue on 14 threads, plus ~20 min once per species for E0.
# =============================================================================

set -uo pipefail

TISSUE=${1:?usage: run_entrapment_tissue.sh <tissue> <mouse|human> [--dry-run] [--held ID]}
SPECIES=${2:?usage: run_entrapment_tissue.sh <tissue> <mouse|human> [--dry-run] [--held ID]}
shift 2

DRY=0; HELD_ARG=""; HELD_PREFIX=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --dry-run)     DRY=1 ;;
    --held)        HELD_ARG=$2; shift ;;
    --held-prefix) HELD_PREFIX=$2; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
  shift
done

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
LONGDIR=$D/diann_pipeline/output/30spd_ground_truth/$TISSUE/mzml

OUT=/home/jordano/PeptiDIA/results/revision/entrap_$TISSUE
E0DIR=/home/jordano/PeptiDIA/results/revision/entrap_predlib_$SPECIES
PREDLIB_REQ=$E0DIR/entrap_lib.speclib
PREDLIB=$E0DIR/entrap_lib.predicted.speclib

# search parameters copied from the manuscript's Methods
COMMON=(--cut "K*,R*" --missed-cleavages 1 --met-excision --unimod4 --var-mods 0
        --min-pep-len 7 --max-pep-len 30 --min-pr-charge 1 --max-pr-charge 4
        --min-pr-mz 300 --max-pr-mz 1800 --min-fr-mz 200 --max-fr-mz 1800)

[[ -s "$FASTA" ]]   || { echo "MISSING entrapment fasta: $FASTA" >&2; exit 1; }
[[ -d "$FASTDIR" ]] || { echo "MISSING fast-gradient dir: $FASTDIR" >&2; exit 1; }
[[ -d "$LONGDIR" ]] || { echo "MISSING long-gradient dir: $LONGDIR" >&2; exit 1; }
mkdir -p "$E0DIR" "$OUT"/{E1_baseline,E2_pool50,E3_libbuild,E4_libsearch}

# ---- discover sample ids ----------------------------------------------------
# "..._300SPD_Colon_676_01.mzML" -> "676_01";  "..._Artere_CTL_C139_01" -> "CTL_C139_01"
ids=()
for f in "$FASTDIR"/*.mzML; do
  b=$(basename "$f" .mzML)
  ids+=("${b#*_${TISSUE}_}")
done
IFS=$'\n' ids=($(sort <<<"${ids[*]}")); unset IFS
[[ ${#ids[@]} -ge 3 ]] || { echo "only ${#ids[@]} runs found in $FASTDIR" >&2; exit 1; }

# Patient/specimen id: strip the trailing replicate number, keep the last token.
#   676_01 -> 676 | CTL_C139_01 -> C139 | A08_02 -> A08 | VEH_C91_01 -> C91
# All runs of one patient or specimen (e.g. technical replicates) are held out
# together, so no person is on both sides of the split.
patient_of () {
  local s=$1
  s=${s%_[0-9][0-9]}          # drop replicate suffix
  echo "${s##*_}"             # last remaining token
}

if [[ -n "$HELD_PREFIX" ]]; then
  HELD_PAT=$HELD_PREFIX
elif [[ -n "$HELD_ARG" ]]; then
  HELD_PAT=$(patient_of "$HELD_ARG")
else
  HELD_PAT=$(patient_of "${ids[-1]}")
fi

held_ids=(); train_ids=()
for i in "${ids[@]}"; do
  [[ $(patient_of "$i") == "$HELD_PAT" ]] && held_ids+=("$i") || train_ids+=("$i")
done
[[ ${#held_ids[@]} -gt 0 ]] || { echo "no run matches patient $HELD_PAT" >&2; exit 1; }
HELD=${held_ids[0]}
echo "held-out patient: $HELD_PAT (${#held_ids[@]} run(s))"
[[ ${#train_ids[@]} -ge 2 ]] || { echo "not enough training runs left" >&2; exit 1; }

echo "tissue $TISSUE ($SPECIES) | ${#ids[@]} runs | held out: ${held_ids[*]}"
echo "training long gradients: ${train_ids[*]}"

fast_all=(); for i in "${ids[@]}"; do fast_all+=(--f "$FASTDIR"/*_"${TISSUE}"_"$i".mzML); done
held_f=(--f "$FASTDIR"/*_"${TISSUE}"_"$HELD".mzML)

# A training long gradient may be missing for some runs; skip those rather than fail.
long_train=(); missing=()
for i in "${train_ids[@]}"; do
  m=$(ls "$LONGDIR"/*_"${TISSUE}"_"$i".mzML 2>/dev/null | head -1)
  [[ -n "$m" ]] && long_train+=(--f "$m") || missing+=("$i")
done
[[ ${#missing[@]} -gt 0 ]] && echo "NOTE: no long gradient for: ${missing[*]}"
[[ ${#long_train[@]} -ge 2 ]] || { echo "fewer than 2 training long gradients" >&2; exit 1; }

run () {
  local label=$1 marker=$2 log=$3; shift 3
  echo; echo "############ $TISSUE  $label ############"
  if [[ $DRY -eq 0 && -s "$marker" ]]; then echo "already done, skipping"; return 0; fi
  printf '%q ' "$DIANN" "$@"; echo
  [[ $DRY -eq 1 ]] && return 0
  local t0=$SECONDS
  "$DIANN" "$@" > "$log" 2>&1
  local rc=$?
  printf '%s %s rc=%d after %dm\n' "$TISSUE" "$label" $rc $(( (SECONDS-t0)/60 ))
  [[ $rc -eq 0 ]] || { echo "FAILED - see $log" >&2; tail -20 "$log" >&2; return 1; }
}

# ---- E0: predict the library once per species -------------------------------
run "E0 predict library ($SPECIES)" "$PREDLIB" "$E0DIR/diann.log" \
  --fasta "$FASTA" --fasta-search --gen-spec-lib --predictor \
  --out-lib "$PREDLIB_REQ" --out "$E0DIR/report.tsv" \
  "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

if [[ $DRY -eq 0 && ! -s "$PREDLIB" ]]; then
  found=$(ls -S "$E0DIR"/*.speclib 2>/dev/null | head -1)
  [[ -n "$found" ]] || { echo "E0 produced no spectral library" >&2; exit 1; }
  [[ "$found" == "$PREDLIB" ]] || { echo "resolving predicted library -> $found"; PREDLIB=$found; }
fi
# Both halves of the database must survive into the library: expect ~2x the
# target proteome. Half that number means the entrapment headers collapsed.
grep -hE "Library contains .* proteins" "$E0DIR"/*.log.txt 2>/dev/null | tail -1

run "E1 all fast files, 1% FDR" "$OUT/E1_baseline/report.parquet" "$OUT/E1_baseline/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E1_baseline/report.tsv" \
  --qvalue 0.01 --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

run "E2 all fast files, 50% FDR" "$OUT/E2_pool50/report.parquet" "$OUT/E2_pool50/diann.log" \
  "${fast_all[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E2_pool50/report.tsv" \
  --qvalue 0.5 --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

run "E3 empirical library from ${#long_train[@]} training long gradients" \
  "$OUT/E3_libbuild/report.parquet" "$OUT/E3_libbuild/diann.log" \
  "${long_train[@]}" --lib "$PREDLIB" --fasta "$FASTA" --out "$OUT/E3_libbuild/report.tsv" \
  --qvalue 0.01 --reanalyse --gen-spec-lib --matrices "${COMMON[@]}" \
  --threads $THREADS --verbose 1 || exit 1

EMPLIB=$(ls "$OUT"/E3_libbuild/report-lib.* 2>/dev/null | head -1)
[[ $DRY -eq 1 ]] && EMPLIB="$OUT/E3_libbuild/report-lib.parquet"
[[ -n "$EMPLIB" ]] || { echo "E3 produced no library" >&2; exit 1; }

run "E4 held-out $HELD vs empirical library" \
  "$OUT/E4_libsearch/report.parquet" "$OUT/E4_libsearch/diann.log" \
  "${held_f[@]}" --lib "$EMPLIB" --fasta "$FASTA" --out "$OUT/E4_libsearch/report.tsv" \
  --qvalue 0.01 --matrices "${COMMON[@]}" --threads $THREADS --verbose 1 || exit 1

# Only on a real run: these files are the "tissue finished" marker other scripts
# wait on, and a --dry-run that wrote them would fire those waiters immediately.
if [[ $DRY -eq 0 ]]; then
  echo "$HELD" > "$OUT/held_out_id.txt"
  printf '%s\n' "${train_ids[@]}" > "$OUT/train_ids.txt"
fi
echo; echo "$TISSUE done -> $OUT  (held out $HELD)"
