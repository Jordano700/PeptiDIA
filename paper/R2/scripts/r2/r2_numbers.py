#!/usr/bin/env python3
"""Every number quoted in the R2 text, read from the final tables (results/revision/r2_assets/tables).
Writes dev/revision/NUMBERS_R2.md; each line names its source table. Rerun after any table change."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import TABLES, GRID
T = lambda n: pd.read_csv(TABLES / f'{n}.csv')
L = []
def h(s): L.extend(['', f'## {s}', ''])
def row(src, text): L.append(f'- {text}  `[{src}]`')

h('Library-free (Table 1)')
t = T('Table1_library_free')
for _, r in t.sort_values(['target_rdr_pct', 'candidate_pool_fdr', 'validation']).iterrows():
    row('Table1_library_free', f"{r.validation}, FDR{r.candidate_pool_fdr}, {r.target_rdr_pct}%: +{r.added_per_run:.0f}/run ({r.gain_pct:.1f}%), RDR {r.measured_rdr_pct:.2f}%, {r.share_of_recoverable_pct:.0f}% of recoverable {r.recoverable_per_run:.0f}; baseline {r.baseline_per_run:.0f}")
h('Library-free per tissue, 1% (TableS_per_tissue_all_searches)')
p = T('TableS_per_tissue_all_searches')
x = p[(p.search == 'Library-free') & (p.target_rdr_pct == 1)]
for _, r in x.sort_values(['validation', 'candidate_pool_fdr', 'added_per_run']).iterrows():
    row('TableS_per_tissue_all_searches', f"{r.validation} FDR{r.candidate_pool_fdr} {r.tissue}: +{r.added_per_run:.0f} ({r.gain_pct:.1f}%), RDR {r.measured_rdr_pct:.2f}%")
h('Within vs cross, donor-level paired t (TableS_within_vs_cross_paired_t), library-free')
w = T('TableS_within_vs_cross_paired_t'); w = w[w.search == 'Library-free']
for _, r in w.sort_values(['target_rdr_pct', 'candidate_pool_fdr', 'tissue']).iterrows():
    row('TableS_within_vs_cross_paired_t', f"{r.target_rdr_pct}% FDR{r.candidate_pool_fdr} {r.tissue}: within {r.within_mean:.0f} vs cross {r.cross_mean:.0f}, donors {r.donors}, p={r.paired_t_p:.3g}")
h('Three searches (TableS_routes_all_operating_points)')
r_ = T('TableS_routes_all_operating_points')
for _, r in r_.sort_values(['candidate_pool_fdr', 'target_rdr_pct', 'search', 'validation']).iterrows():
    row('TableS_routes_all_operating_points', f"FDR{r.candidate_pool_fdr} {r.target_rdr_pct}% {r.search} {r.validation}: baseline {r.baseline_per_run:.0f}, +{r.added_per_run:.0f} ({r.gain_pct:.1f}%), RDR {r.measured_rdr_pct:.2f}%, decoys/100 {r.decoys_per_100_accepted:.2f}")
h('Heart, empirical library (TableS_heart_empirical_library)')
for _, r in T('TableS_heart_empirical_library').iterrows():
    row('TableS_heart_empirical_library', f"{r.validation} FDR{r.candidate_pool_fdr} {r.target_rdr_pct}%: +{r.added_per_run:.0f} ({r.gain_pct:.1f}%), RDR {r.measured_rdr_pct:.2f}%, decoys/100 {r.decoys_per_100_accepted:.2f}")
h('Combined searches (TableS_combined_searches_peptides, TableS_protein_groups_combined_searches)')
for _, r in T('TableS_combined_searches_peptides').iterrows():
    row('TableS_combined_searches_peptides', f"{r.target}% {r.combo}: base {r.base}, +{r.added} ({r.pct}%), RDR {r.rdr}%")
for _, r in T('TableS_protein_groups_combined_searches').iterrows():
    row('TableS_protein_groups_combined_searches', f"{r.target}% {r.searches}: groups {r.baseline_groups}, deepened {r.deepened}, promoted {r.promoted}, new {r.new} (2+ pep {r.new_ge2})")
h('Matched yield vs DIA-NN q-value (TableS_matched_yield_summary)')
for _, r in T('TableS_matched_yield_summary').iterrows():
    row('TableS_matched_yield_summary', f"{r.validation} FDR{r.candidate_pool_fdr} {r.target_rdr_pct}%: accepted {r.accepted_per_run:.0f}/run, PeptiDIA RDR {r.peptidia_rdr_pct:.2f}% vs DIA-NN {r.diann_qvalue_rdr_pct:.2f}% (q={r.equivalent_diann_qvalue:.3f})")
h('Quantification (Table3_quantification)')
for _, r in T('Table3_quantification').iterrows():
    row('Table3_quantification', f"{r.search} {r.validation} FDR{r.candidate_pool_fdr}: baseline rho {r.rho_baseline_peptides:.3f}; added 1/2/5/10%: {r.rho_added_1pct:.3f}/{r.rho_added_2pct:.3f}/{r.rho_added_5pct:.3f}/{r.rho_added_10pct:.3f}")
h('Protein groups (TableS_protein_groups_summary)')
g = T('TableS_protein_groups_summary')
for _, r in g[g.target_rdr_pct.isin([1, 2])].iterrows():
    row('TableS_protein_groups_summary', f"{r.search} {r.validation} FDR{r.candidate_pool_fdr} {r.target_rdr_pct}%: groups {r.baseline_groups:.0f}, deepened {r.deepened:.1f}, promoted {r.promoted:.1f} ({r.promoted_pct:.1f}%), new {r.new_groups:.1f} ({r.new_groups_pct:.2f}%), new 2+ {r.new_ge2_pct:.2f}%, gaining {r.gaining_evidence_pct:.1f}%, new single-peptide {r.share_new_with_one_peptide_pct:.0f}%")
h('Protein quantification (TableS_protein_quant_summary)')
for _, r in T('TableS_protein_quant_summary').iterrows():
    row('TableS_protein_quant_summary', f"{r.search} {r['mode']} FDR{r.fdr}: 2+ peptides {r.pg_ge2_before:.0f}->{r.pg_ge2_after:.0f}; rho gained groups {r.rho_gained_before:.3f}->{r.rho_gained_after:.3f}; all groups {r.rho_before:.3f}->{r.rho_after:.3f}")
h('Entrapment (TableS_entrapment)')
for _, r in T('TableS_entrapment').iterrows():
    row('TableS_entrapment', f"{r.search} FDR{r.candidate_pool_fdr} {r.target_rdr_pct}%: {r.entrapment_hits}/{r.accepted}, FDP {r.estimated_fdp_pct:.2f}%, RDR {r.measured_rdr_pct:.2f}%")
h('Decoys (TableS_decoys, heart within library excluded)')
d = T('TableS_decoys'); d = d[d.heart_within_library != 'included']
for _, r in d.iterrows():
    row('TableS_decoys', f"{r.search} {r.validation} FDR{r.candidate_pool_fdr} {r.target_rdr_pct}%: {r.decoys_per_100_accepted:.2f} per 100, zero-decoy runs {r.runs_with_zero_decoys}/{r.runs}")
h('Feature importance top 5 (TableS_feature_importance, TableS_feature_importance_by_search)')
for (v, f), x in T('TableS_feature_importance').groupby(['validation', 'candidate_pool_fdr']):
    row('TableS_feature_importance', f"Library-free {v} FDR{f}: " + ', '.join(x.nsmallest(5, 'rank').feature))
for (s, v, f), x in T('TableS_feature_importance_by_search').groupby(['search', 'validation', 'candidate_pool_fdr']):
    row('TableS_feature_importance_by_search', f"{s} {v} FDR{f}: " + ', '.join(x.nsmallest(5, 'rank').feature))
h('Quantity.Quality (TableS_quantity_quality_TP_FP)')
q = T('TableS_quantity_quality_TP_FP')
for (f, pan), x in q.groupby(['candidate_pool_fdr', 'panel']):
    row('TableS_quantity_quality_TP_FP', f"FDR{f} {pan}: TP {x.tp_mean.min():.2f}-{x.tp_mean.max():.2f}, FP {x.fp_mean.min():.2f}-{x.fp_mean.max():.2f}, p<0.05 in {(x.mann_whitney_p < .05).sum()}/{len(x)} tissues")
h('Classifiers (TableS_classifier_comparison, mean of tissues)')
c = T('TableS_classifier_comparison'); c = c[c.tissue == 'Mean of tissues']
for _, r in c.iterrows():
    row('TableS_classifier_comparison', f"{r.candidate_pool}, {r.validation}, {r.model}: AUC {r.auc:.4f}")
h('Dilution (TableS_dilution_series), MSFragger (TableS_msfragger_beyond_diann)')
for _, r in T('TableS_dilution_series').iterrows():
    row('TableS_dilution_series', f"{r.load_pg} pg {r.target_rdr_pct}%: +{r.added_total:.0f} ({r.gain_pct:.1f}%), RDR {r.measured_rdr_pct:.2f}%")
for _, r in T('TableS_msfragger_beyond_diann').iterrows():
    row('TableS_msfragger_beyond_diann', ', '.join(f'{k}={v}' for k, v in r.items()))
h('MSFragger-DIA on its own (TableS_msfragger_standalone)')
for _, r in T('TableS_msfragger_standalone').iterrows():
    row('TableS_msfragger_standalone', f"FDR{r.candidate_pool_fdr} {r.target_rdr_pct}%: baseline {r.baseline_per_run:.0f}, +{r.added_per_run:.1f}/run ({r.gain_pct:.1f}%), RDR {r.measured_rdr_pct:.2f}%")
h('Recovery ceiling (Figure2_data_recoverable)')
for _, r in T('Figure2_data_recoverable').iterrows():
    row('Figure2_data_recoverable', ', '.join(f'{k}={v}' for k, v in r.items()))
out = Path(__file__).resolve().parents[1] / 'NUMBERS_R2.md'
out.write_text('# Numbers for the R2 text (generated by r2/r2_numbers.py; do not edit)\n' + '\n'.join(L) + '\n'); print(out, len(L))
