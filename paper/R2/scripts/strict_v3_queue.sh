#!/bin/bash
# v3: within-tissue models train on the same tissue's other donors only (v2 also added the
# other five tissues). Cross-tissue and dilution results are unchanged and were copied from v2.
# Reruns everything that depends on within-tissue training. Resumable, 3 jobs at a time.
cd "$(dirname "$0")/../.."
OUT=results/revision/strict_final_v3; L=$OUT/logs; P=peptidia_env/bin/python; mkdir -p $L
{ for r in LIBRARY MBR FASTA; do for t in Foie Ileon Colon Gras Artere Coeur; do echo "within $r $t"; done; done; } |
xargs -P 3 -L 1 bash -c "$P dev/revision/strict_final_runner.py --mode \$0 --route \$1 --tissue \$2 --threads 4 > $L/\$0_\$1_\$2.txt 2>&1; echo DONE grid \$0 \$1 \$2 exit \$?"
$P dev/revision/strict_aggregate.py > $L/aggregate1.txt 2>&1; echo DONE aggregate1 exit $?
{ echo "msfragger"
  for t in Foie Ileon Colon Gras Artere Coeur; do echo "entrapment within FASTA $t 50"; echo "entrapment within MBR $t 50"; echo "decoy within FASTA $t 20 50"; done
  for r in FASTA MBR LIBRARY; do for t in Foie Ileon Colon Gras Artere Coeur; do echo "consistent within $r $t"; done; done
  for f in 20 50; do for t in Foie Ileon Colon Gras Artere Coeur; do echo "classifier within $t $f"; done; done
  for t in Foie Ileon Colon Gras Artere Coeur; do echo "classifier cross $t 50"; done; } |
xargs -P 3 -L 1 bash -c "
if [ \"\$0\" = msfragger ]; then $P dev/revision/strict_msfragger.py > $L/msfragger.txt 2>&1 && $P dev/revision/strict_msfragger_beyond_diann.py > $L/msfragger_beyond.txt 2>&1; echo DONE msfragger exit \$?; exit 0; fi
if [ \"\$0\" = consistent ]; then $P dev/revision/strict_decoy_consistent.py --mode \$1 --route \$2 --tissue \$3 --threads 4 >> $L/decoy_consistent_\$1_\$2_\$3.txt 2>&1; echo DONE consistent \$1 \$2 \$3 exit \$?; exit 0; fi
if [ \"\$0\" = classifier ]; then $P dev/revision/r2/classifier_comparison_strict.py --mode \$1 --tissue \$2 --fdr \$3 --threads 4 > $L/classifier_\$1_\$2_fdr\$3.txt 2>&1; echo DONE classifier \$1 \$2 \$3 exit \$?; exit 0; fi
$P dev/revision/strict_followup.py --analysis \$0 --mode \$1 --route \$2 --tissue \$3 --fdr \${@:4} > $L/\$0_\$1_\$2_\$3.txt 2>&1; echo DONE \$0 \$1 \$2 \$3 exit \$?"
$P dev/revision/strict_derived.py > $L/derived.txt 2>&1; echo DONE derived exit $?
$P dev/revision/strict_aggregate.py > $L/aggregate2.txt 2>&1; echo DONE aggregate2 exit $?
echo "ALL DONE $(date +%F_%T)"
