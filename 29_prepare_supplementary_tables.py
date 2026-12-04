from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'journal_of_cheminformatics_submission'/'supplementary_tables'
OUT.mkdir(parents=True,exist_ok=True)

def clean(df):
    df=df.copy().astype(object)
    df.columns=[str(c) for c in df.columns]
    df=df.where(pd.notnull(df),None)
    replacements={
        'strict_external':'held_out_validation',
        'external_validation':'held_out_validation',
        'primary_nested_external':'designated_nested_heldout',
        'strict_unseen':'held_out',
        'all_external':'all_DrugMatrix',
        'unseen_name':'unseen_compound_name',
        'DILImap external':'DILImap held-out validation',
        'external':'held-out validation',
    }
    def display(x):
        if isinstance(x,(float,np.floating)) and np.isposinf(x): return 'Inf'
        if isinstance(x,(float,np.floating)) and np.isneginf(x): return '-Inf'
        if isinstance(x,str): return replacements.get(x,x)
        return x
    df=df.map(display)
    return df

def section(title, note, source_files, df):
    d=clean(df)
    rows=[]
    for row in d.itertuples(index=False,name=None):
        vals=[]
        for x in row:
            if x is None or (isinstance(x,(float,np.floating)) and np.isnan(x)):
                vals.append(None)
            elif isinstance(x,np.generic):
                vals.append(x.item())
            else:
                vals.append(x)
        rows.append(vals)
    return {'title':title,'note':note,'sources':source_files,'columns':list(d.columns),'rows':rows}

def csv(rel): return pd.read_csv(ROOT/rel)

sheets=[]

layers=csv('phase0_feasibility_audit/dataset_layer_counts.csv')
coverage=csv('phase1_structure_space_audit/structure_coverage_summary.csv')
sheets.append({'name':'S1 Data inventory','sections':[
    section('Supplementary Table S1A. Available data layers','Compound counts before endpoint-specific restrictions.',['phase0_feasibility_audit/dataset_layer_counts.csv'],layers),
    section('Supplementary Table S1B. Structure coverage','Coverage after chemical-structure harmonization.',['phase1_structure_space_audit/structure_coverage_summary.csv'],coverage)]})

sheets.append({'name':'S2 Intersections','sections':[
    section('Supplementary Table S2. Compound intersections','Compound-level support for linked data layers.',['phase0_feasibility_audit/compound_intersection_counts.csv'],csv('phase0_feasibility_audit/compound_intersection_counts.csv'))]})

label_support=csv('phase2_human_dili_audit/compound_label_support.csv')
analytic_support=pd.DataFrame([
    ['training','DILI',109],['training','No DILI',49],
    ['held-out validation','DILI',27],['held-out validation','No DILI',12],
],columns=['cohort','binary_label','n_compounds'])
sheets.append({'name':'S3 DILI labels','sections':[
    section('Supplementary Table S3A. Released DILImap label inventory','Counts before excluding unknown labels, unparseable structures, cohort overlap, or incomplete released pathway representation. Blank binary labels are unknown and were not analysed.',['phase2_human_dili_audit/compound_label_support.csv'],label_support),
    section('Supplementary Table S3B. Final analytic class support','Counts used in the designated benchmark after all eligibility restrictions; these match Figure 1 and the main text.',['phase6_human_primary/primary_analysis_specification.csv'],analytic_support)]})

defs=pd.DataFrame([
 ['Dose-row random split','Dose-condition row','Rows from one compound may occur in train and test','Leakage-control analysis; not an unseen-compound estimate'],
 ['Compound-grouped cross-validation','Compound','All doses and replicates remain in one fold','Internal unseen-compound discrimination'],
 ['Nested compound cross-validation','Compound','Outer compound folds with inner compound-level tuning','Leakage-controlled tuning and internal evaluation'],
 ['Scaffold-grouped cross-validation','Bemis-Murcko scaffold','Compounds sharing a scaffold remain in one fold','Generalization beyond observed scaffolds'],
 ['Butina-cluster-grouped cross-validation','Fingerprint cluster','Compounds in one similarity cluster remain in one fold','Generalization beyond local chemical neighbourhoods'],
 ['Held-out DILImap validation','Compound','Blind-validation compounds not used for fitting or inner-loop tuning','Held-out compound ranking within the DILImap resource'],
 ['TG-GATEs to DrugMatrix validation','Compound and database','DrugMatrix compounds held out from TG-GATEs model development','Model, protocol, expression-domain and label transport'],
 ['Compound-level label permutation','Compound','One permuted label assigned to all rows of a compound','Negative control for compound-identity leakage'],
],columns=['Evaluation','Prediction unit','Separation rule','Estimand'])
sheets.append({'name':'S4 Evaluation design','sections':[
    section('Supplementary Table S4A. Designated reporting analysis','Human DILI is the lead benchmark; the organization is retrospective and pathway, dose, applicability, and rat analyses are secondary or exploratory.',['phase6_human_primary/primary_analysis_specification.csv'],csv('phase6_human_primary/primary_analysis_specification.csv')),
    section('Supplementary Table S4B. Evaluation designs and estimands','Definitions used consistently throughout the manuscript.',['Study protocol'],defs)]})

key=csv('phase5_final_robustness/FINAL_KEY_RESULTS.csv')
leak=key[key.section=='Leakage']
sheets.append({'name':'S5 Leakage audit','sections':[
    section('Supplementary Table S5. Compound-identity leakage audit','Mean AUROC and empirical intervals across observed-label and compound-label-permutation analyses.',['phase5_final_robustness/FINAL_KEY_RESULTS.csv'],leak)]})

nested=csv('phase4_robustness/dilimap_nested_summary.csv')
families=csv('phase5_final_robustness/model_family_summary.csv')
families.loc[(families.benchmark=='DILImap')&(families.representation=='expression'),'representation']='pathway'
structured=csv('phase6_human_primary/structure_aware_cv_summary.csv')
sheets.append({'name':'S6 Model performance','sections':[
    section('Supplementary Table S6A. Nested DILImap evaluation','Nested compound-level cross-validation and held-out validation performance.',['phase4_robustness/dilimap_nested_summary.csv'],nested),
    section('Supplementary Table S6B. Structure-aware validation','Scaffold- and Butina-cluster-grouped performance.',['phase6_human_primary/structure_aware_cv_summary.csv'],structured),
    section('Supplementary Table S6C. Model-family robustness','Secondary performance across logistic regression, random forest, and ExtraTrees.',['phase5_final_robustness/model_family_summary.csv'],families)]})

external=csv('phase3_baseline_generalization/external_bootstrap_confidence_intervals.csv')
primary_external=csv('phase6_human_primary/primary_external_bootstrap.csv')
sheets.append({'name':'S7 Held-out validation','sections':[
    section('Supplementary Table S7A. Lead held-out validation','Compound-bootstrap intervals for the designated nested models. Structure AUROC 0.784 is the lead reporting estimate.',['phase6_human_primary/primary_external_bootstrap.csv'],primary_external),
    section('Supplementary Table S7B. Conventional-model sensitivity estimates','Secondary estimates from conventional model-family analyses; values near 0.815 do not replace the designated nested estimate.',['phase3_baseline_generalization/external_bootstrap_confidence_intervals.csv'],external)]})

cal=csv('phase4_robustness/external_calibration_metrics.csv')
conf=csv('phase3_baseline_generalization/dilimap_conformal_summary.csv')
sheets.append({'name':'S8 Reliability','sections':[
    section('Supplementary Table S8A. Held-out calibration','Calibration-in-the-large, calibration slope, adaptive expected calibration error, and Brier score.',['phase4_robustness/external_calibration_metrics.csv'],cal),
    section('Supplementary Table S8B. Conformal prediction','Coverage and prediction-set efficiency at 90% nominal coverage.',['phase3_baseline_generalization/dilimap_conformal_summary.csv'],conf)]})

origin=csv('phase4_robustness/dataset_origin_classifier_summary.csv')
sheets.append({'name':'S9 Dataset shift','sections':[
    section('Supplementary Table S9. Dataset-origin classification','Repeated AUROC for identifying the source dataset from each feature representation.',['phase4_robustness/dataset_origin_classifier_summary.csv'],origin)]})

time=csv('phase4_robustness/time_harmonization_metrics.csv')
labels=csv('phase4_robustness/cross_database_label_concordance.csv')
genes=csv('phase4_robustness/gene_effect_concordance.csv')
sheets.append({'name':'S10 Rat portability','sections':[
    section('Supplementary Table S10A. Time harmonization','TG-GATEs training durations evaluated against DrugMatrix five-day and all-duration windows.',['phase4_robustness/time_harmonization_metrics.csv'],time),
    section('Supplementary Table S10B. Pathology-label concordance','Cross-database agreement for compounds shared by TG-GATEs and DrugMatrix.',['phase4_robustness/cross_database_label_concordance.csv'],labels),
    section('Supplementary Table S10C. Gene-effect concordance','Within- and cross-database concordance of standardized pathology-associated gene effects.',['phase4_robustness/gene_effect_concordance.csv'],genes)]})

traj=csv('phase5_final_robustness/dilimap_dose_trajectory_summary.csv')
mag=csv('phase5_final_robustness/dilimap_response_magnitude_by_dose.csv')
sheets.append({'name':'S11 Dose analyses','sections':[
    section('Supplementary Table S11A. Dose representation','Compound-level and held-out performance by pathway dose representation.',['phase5_final_robustness/dilimap_dose_trajectory_summary.csv'],traj),
    section('Supplementary Table S11B. Response magnitude','Rank-biserial comparisons of pathway-response magnitude by DILI class.',['phase5_final_robustness/dilimap_response_magnitude_by_dose.csv'],mag)]})

assoc=csv('phase5_final_robustness/dilimap_applicability_associations.csv')
tert=csv('phase5_final_robustness/dilimap_similarity_tertile_performance.csv')
sel=csv('phase5_final_robustness/dilimap_selective_prediction.csv')
appboot=csv('phase6_human_primary/applicability_bootstrap_intervals.csv')
sheets.append({'name':'S12 Applicability','sections':[
    section('Supplementary Table S12A. Similarity associations','Associations of maximum training similarity with prediction error, correctness, and confidence.',['phase5_final_robustness/dilimap_applicability_associations.csv'],assoc),
    section('Supplementary Table S12B. Similarity tertiles','External performance by maximum-similarity tertile.',['phase5_final_robustness/dilimap_similarity_tertile_performance.csv'],tert),
    section('Supplementary Table S12C. Selective prediction','Performance after retaining progressively larger fractions by prediction confidence.',['phase5_final_robustness/dilimap_selective_prediction.csv'],sel),
    section('Supplementary Table S12D. Applicability bootstrap intervals','Compound-bootstrap uncertainty for exploratory selective prediction.',['phase6_human_primary/applicability_bootstrap_intervals.csv'],appboot)]})

cutoff=csv('phase7_reporting_diagnostics/butina_cutoff_sensitivity_summary.csv')
clusters=csv('phase7_reporting_diagnostics/butina_cluster_size_summary.csv')
folds=csv('phase7_reporting_diagnostics/grouped_fold_diagnostics.csv')
heldout=csv('phase7_reporting_diagnostics/heldout_stratified_bootstrap_summary.csv')
predreport=csv('phase7_reporting_diagnostics/heldout_compound_predictions_reporting.csv')
permtest=csv('phase7_reporting_diagnostics/heldout_auroc_label_permutation.csv')
sheets.append({'name':'S13 Reporting diagnostics','sections':[
    section('Supplementary Table S13A. Butina cutoff sensitivity','Five repeated nested evaluations at four fingerprint-similarity cutoffs.',['phase7_reporting_diagnostics/butina_cutoff_sensitivity_summary.csv'],cutoff),
    section('Supplementary Table S13B. Cluster composition','Cluster and singleton counts by cutoff.',['phase7_reporting_diagnostics/butina_cluster_size_summary.csv'],clusters),
    section('Supplementary Table S13C. Grouped-fold diagnostics','Fold-level class and group support for scaffold and Butina splits.',['phase7_reporting_diagnostics/grouped_fold_diagnostics.csv'],folds),
    section('Supplementary Table S13D. Stratified bootstrap and prevalence baseline','Class-stratified compound bootstrap and Brier comparison with the training-prevalence constant predictor.',['phase7_reporting_diagnostics/heldout_stratified_bootstrap_summary.csv'],heldout),
    section('Supplementary Table S13E. Held-out AUROC label-permutation test','One-sided permutation test of whether fixed held-out rankings exceed chance; this test conditions on fitted predictions and class counts.',['phase7_reporting_diagnostics/heldout_auroc_label_permutation.csv'],permtest),
    section('Supplementary Table S13F. Held-out compound predictions','Compound-level labels, probabilities, maximum similarity, probability margin, correctness, and absolute error.',['phase7_reporting_diagnostics/heldout_compound_predictions_reporting.csv'],predreport)]})

chem_summary=csv('phase8_chemical_space/dilimap_chemical_space_summary.csv')
chem_coords=csv('phase8_chemical_space/dilimap_morgan_tsne_coordinates.csv')
sheets.append({'name':'S14 Chemical space','sections':[
    section('Supplementary Table S14A. Held-out chemical-space summary','Nearest-training-compound Morgan Tanimoto similarity for the 39 held-out validation compounds.',['phase8_chemical_space/dilimap_chemical_space_summary.csv'],chem_summary),
    section('Supplementary Table S14B. Morgan-fingerprint t-SNE coordinates','Descriptive two-dimensional embedding coordinates and compound metadata used in Supplementary Figure S14.',['phase8_chemical_space/dilimap_morgan_tsne_coordinates.csv'],chem_coords)]})

weights=csv('phase9_reviewer_diagnostics/class_weight_sensitivity.csv')
refit=csv('phase9_reviewer_diagnostics/training_refit_bootstrap_summary.csv')
topk=csv('phase9_reviewer_diagnostics/heldout_topk_screening_metrics.csv')
topk_ci=csv('phase9_reviewer_diagnostics/heldout_topk_bootstrap_intervals.csv')
neighbors=csv('phase9_reviewer_diagnostics/nearest_neighbor_stratified_cv.csv')
manifest=csv('phase9_reviewer_diagnostics/heldout_compound_manifest.csv')
jk=csv('phase9_reviewer_diagnostics/heldout_delete_one_compound_jackknife.csv')
threshold=pd.DataFrame([json.loads((ROOT/'phase9_reviewer_diagnostics'/'cv_selected_threshold.json').read_text(encoding='utf-8'))])
sheets.append({'name':'S15 Added diagnostics','sections':[
    section('Supplementary Table S15A. Class-weight sensitivity','Balanced and unweighted logistic-regression results under compound cross-validation and held-out evaluation.',['phase9_reviewer_diagnostics/class_weight_sensitivity.csv'],weights),
    section('Supplementary Table S15B. Training-refit bootstrap','Percentiles across 300 class-stratified training resamples with repeated tuning and refitting.',['phase9_reviewer_diagnostics/training_refit_bootstrap_summary.csv'],refit),
    section('Supplementary Table S15C. Held-out top-k screening summaries','Descriptive review-budget metrics calculated in the same 39-compound cohort; not validated decision rules.',['phase9_reviewer_diagnostics/heldout_topk_screening_metrics.csv'],topk),
    section('Supplementary Table S15D. Top-k bootstrap intervals','Class-stratified compound-resampling intervals for held-out top-k recall and precision.',['phase9_reviewer_diagnostics/heldout_topk_bootstrap_intervals.csv'],topk_ci),
    section('Supplementary Table S15E. Training-selected threshold','Youden threshold selected from training out-of-fold predictions and applied without retuning to the held-out cohort.',['phase9_reviewer_diagnostics/cv_selected_threshold.json'],threshold),
    section('Supplementary Table S15F. Delete-one-validation-compound influence','Fixed-prediction AUROC after deleting each held-out compound in turn.',['phase9_reviewer_diagnostics/heldout_delete_one_compound_jackknife.csv'],jk),
    section('Supplementary Table S15G. Outer-fold nearest-neighbor diagnostics','Performance and support above and below a maximum training Tanimoto similarity of 0.40.',['phase9_reviewer_diagnostics/nearest_neighbor_stratified_cv.csv'],neighbors),
    section('Supplementary Table S15H. Held-out reproducibility manifest','Canonical SMILES and SHA-256 hashes of packed 2048-bit Morgan fingerprints for the 39 held-out compounds.',['phase9_reviewer_diagnostics/heldout_compound_manifest.csv'],manifest)]})

tgg_summary=csv('phase10_second_dataset_tggates/tggates_repeated_measure_audit_summary.csv')
tgg_compounds=csv('phase10_second_dataset_tggates/tggates_repeated_compound_manifest.csv')
sheets.append({'name':'S16 TG-GATEs audit','sections':[
    section('Supplementary Table S16A. Open TG-GATEs repeated-measure audit summary','Independent within-resource replication across 131 compounds and 1,172 treated condition rows. The compound is the scoring unit; repeated-condition probabilities are averaged before evaluation. Full per-permutation metrics are distributed as analysis-ready CSV files in the code package rather than duplicated in this workbook.',['phase10_second_dataset_tggates/tggates_repeated_measure_audit_summary.csv'],tgg_summary),
    section('Supplementary Table S16B. Compound and endpoint manifest','Canonical structure, grouping variables, and compound-level pathology labels used in the independent audit.',['phase10_second_dataset_tggates/tggates_repeated_compound_manifest.csv'],tgg_compounds)]})

dm_summary=csv('phase11_drugmatrix_audit/drugmatrix_within_resource_audit_summary.csv')
dm_diagnostics=csv('phase11_drugmatrix_audit/drugmatrix_within_resource_leakage_diagnostics.csv')
sheets.append({'name':'S17 DrugMatrix audit','sections':[
    section('Supplementary Table S17A. DrugMatrix repeated-measure audit summary','Independent within-resource replication across 128 compounds, 527 eligible condition rows, and three pathology endpoints.',['phase11_drugmatrix_audit/drugmatrix_within_resource_audit_summary.csv'],dm_summary),
    section('Supplementary Table S17B. Paired permutation leakage diagnostics','Random-row and entity-grouped AUROC summaries, paired gaps, empirical intervals, and descriptive evidence levels. Full endpoint-level permutation records remain available as analysis-ready CSV files in the code package.',['phase11_drugmatrix_audit/drugmatrix_within_resource_leakage_diagnostics.csv'],dm_diagnostics)]})

positioning=pd.DataFrame([
 ['Random molecular split','Observed-label performance under random allocation','Chemical neighbours and repeated entities may cross partitions','Does not diagnose whether repeated identity alone is recoverable'],
 ['MoleculeNet-style scaffold split','Observed-label generalization beyond scaffold groups','Separates Bemis-Murcko scaffolds','Partition heuristic; no hierarchy-preserving negative control'],
 ['DataSAIL','Optimized train-test separation under selected similarity constraints','Reduces measurable information leakage between partitions','Split generator rather than a label-permutation diagnostic'],
 ['General leakage taxonomies','Conceptual identification of non-independence and train-test contamination','Broadly applicable methodological guidance','Does not emit a task-specific paired repeated-entity audit'],
 ['Present protocol','Whether arbitrary entity labels remain predictable when repeated rows cross partitions','Permutes once per compound, propagates to all rows, contrasts row and grouped splits, scores compounds','Diagnostic negative control; complements rather than replaces structure-aware or prospective validation'],
],columns=['Approach','Primary question','Main safeguard','Distinction from present compound-level permutation audit'])
diagnostic_examples=pd.DataFrame([
 ['DILImap','human hepatocyte repeated doses','clinical DILI','Morgan structure and explicit identity',200,'strong'],
 ['Open TG-GATEs','rat liver repeated dose-time conditions','hypertrophy and any liver finding','Morgan structure and explicit identity',200,'strong'],
 ['DrugMatrix','rat liver repeated dose-time conditions','hypertrophy, lipid accumulation, and necrosis','Morgan structure and explicit identity',200,'strong'],
],columns=['Resource','Repeated-row hierarchy','Endpoint scope','Permutation representations','Permutations per endpoint','Descriptive audit category'])
sheets.append({'name':'S18 Protocol positioning','sections':[
    section('Supplementary Table S18A. Relationship to existing validation approaches','The executable negative control diagnoses recoverable repeated-compound identity. It complements split generators and structure-aware partitions rather than replacing them.',['References 5-8; audit_checklist.py'],positioning),
    section('Supplementary Table S18B. Audit-category examples across resources','Actual application of the prespecified descriptive rule. Categories are diagnostic summaries, not hypothesis tests or evidence of biological transport.',['phase4_robustness/compound_identity_permutation_metrics.csv','phase10_second_dataset_tggates/tggates_repeated_measure_audit_metrics.csv','phase11_drugmatrix_audit/drugmatrix_within_resource_leakage_diagnostics.csv'],diagnostic_examples)]})

multiseed=csv('phase12_protocol_validation/synthetic_multiseed_stability.csv')
scale=csv('phase12_protocol_validation/software_scale_benchmark.csv')
schema_fields=pd.DataFrame([
 ['schema_version','string','Report schema identifier'],['configuration','object','Column mapping, split, permutation, fingerprint, and seed settings'],
 ['label_mapping','object','Original binary labels mapped explicitly to 0 and 1'],['input','object','Row count, compound count, and repeated-row summary'],
 ['structure_diagnostics','object','Canonical-structure counts and cross-ID collision diagnostics'],['five_item_checklist','array','Execution status for the five audit steps'],
 ['permutation_summary','array','Representation- and split-specific permutation summaries'],['leakage_diagnostics','array','Paired intervals, gap, and descriptive evidence category'],
 ['split_overlap_diagnostics','array','Fold-specific compound overlap and test-row exposure to training compounds'],
 ['diagnostic_rule','object','Thresholds and interpretation caution'],['interpretation','string','Human-readable boundary statement'],
],columns=['Field','JSON type','Meaning'])
schema_excerpt_json=json.loads((ROOT/'phase12_protocol_validation'/'schema_example_excerpt.json').read_text(encoding='utf-8'))
schema_excerpt=pd.DataFrame([
 ['schema_version',schema_excerpt_json['schema_version']],
 ['n_rows',schema_excerpt_json['input']['n_rows']],
 ['n_compounds',schema_excerpt_json['input']['n_compounds']],
 ['rows_per_compound_median',schema_excerpt_json['input']['rows_per_compound_median']],
 ['positive_label',next(k for k,v in schema_excerpt_json['label_mapping'].items() if v=='1')],
 ['canonical_structure_collisions',schema_excerpt_json['structure_diagnostics']['n_canonical_structure_collisions']],
 ['identity_evidence',schema_excerpt_json['representations'][0]['leakage_evidence']],
 ['structure_evidence',schema_excerpt_json['representations'][1]['leakage_evidence']],
 ['random_row_test_compound_overlap',schema_excerpt_json['split_overlap'][0]['mean_test_compound_overlap_fraction']],
 ['grouped_test_compound_overlap',schema_excerpt_json['split_overlap'][1]['mean_test_compound_overlap_fraction']],
 ['schema_validation',schema_excerpt_json['schema_validation']],
],columns=['Example report field','Value'])
sheets.append({'name':'S19 Software validation','sections':[
    section('Supplementary Table S19A. Multi-seed synthetic stability','Ten balanced 60-compound synthetic datasets, each with 240 repeated rows and 200 compound-level permutations. Labels were independently shuffled for every seed. Random-row and paired-gap empirical percentiles are displayed for every seed.',['phase12_protocol_validation/synthetic_multiseed_stability.csv'],multiseed),
    section('Supplementary Table S19B. Scale benchmark','Illustrative single-process wall time and Python-traced peak memory. The 100,000-row result covers input validation only; the full modelling benchmark used 10,000 rows and five permutations. Hardware and software environments affect timings.',['phase12_protocol_validation/software_scale_benchmark.csv'],scale),
    section('Supplementary Table S19C. Machine-readable report schema','Required top-level fields for schema version 0.3.1. The complete strict Draft 2020-12 JSON Schema is installed with the software and distributed with the peer-review code package.',['phase12_protocol_validation/entity_level_audit_report.schema.json'],schema_fields),
    section('Supplementary Table S19D. Schema-validated example excerpt','Minimal field-value excerpt from the 60-compound synthetic report. The complete example JSON is supplied with the code package and passed Draft 2020-12 validation.',['phase12_protocol_validation/schema_validated_example_report.json','phase12_protocol_validation/schema_example_excerpt.json'],schema_excerpt)]})

chirality=csv('phase13_chemical_sensitivity/fingerprint_chirality_sensitivity_summary.csv')
chirality_detail=csv('phase13_chemical_sensitivity/heldout_chirality_similarity.csv')
acyclic=csv('phase13_chemical_sensitivity/acyclic_scaffold_policy_summary.csv')
sheets.append({'name':'S20 Chemical sensitivity','sections':[
    section('Supplementary Table S20A. Morgan chirality and folding sensitivity','Radius-2 2048-bit Morgan fingerprints using RDKit default atom invariants, bond types, and ring membership. Fold-collision fraction is 1 minus on-bits divided by unique unfolded sparse environments.',['phase13_chemical_sensitivity/fingerprint_chirality_sensitivity_summary.csv'],chirality),
    section('Supplementary Table S20B. Held-out nearest-neighbour similarity with and without chirality','Compound-level maximum Tanimoto similarity to the 158 training compounds.',['phase13_chemical_sensitivity/heldout_chirality_similarity.csv'],chirality_detail),
    section('Supplementary Table S20C. Acyclic scaffold grouping sensitivity','Repeated scaffold-grouped nested cross-validation when the four acyclic compounds receive compound-specific identifiers versus one shared empty scaffold.',['phase13_chemical_sensitivity/acyclic_scaffold_policy_summary.csv'],acyclic)]})

figure_index=pd.DataFrame([
 ['S1','Data inventory and structure coverage','Descriptive counts','None'],['S2','Cross-dataset chemical-space proximity','Descriptive proximity','None'],
 ['S3','Repeated compound-identity leakage evaluations','Split diagnostic','Empirical repeated-evaluation or permutation percentiles as labelled'],
 ['S4','Human DILI model-family sensitivity','Model-family sensitivity','Repeated-CV variability and held-out bootstrap intervals'],
 ['S5','Held-out and rat calibration diagnostics','Probability reliability','Bootstrap intervals where shown'],
 ['S6','Repeated conformal coverage and efficiency','Coverage-efficiency trade-off','Repeated calibration-split percentiles'],
 ['S7','Rat cross-database stress test','Supplementary transportability only','Bootstrap or repeated-run summaries as labelled'],
 ['S8','Rat label and gene-effect portability','Endpoint non-equivalence','Descriptive and bootstrap summaries as labelled'],
 ['S9','Human DILI dose and applicability sensitivity','Exploratory sensitivity','Repeated-CV or compound-bootstrap intervals as labelled'],
 ['S10','Split and reporting diagnostics','Butina composition and probability baseline','Repeated-CV variability; paired compound bootstrap for Brier difference'],
 ['S11','Chemical space and molecular examples','Descriptive chemical support','Bootstrap interval for median difference; no model CI'],
 ['S12','Within-DrugMatrix leakage audit','Independent split-diagnostic application','Empirical 2.5th-97.5th permutation percentiles'],
 ['S13','Open TG-GATEs leakage audit','Independent split-diagnostic application','Repeated-run summaries; permutation results labelled explicitly'],
    ['S14','Exploratory applicability analyses','Non-confirmatory applicability analysis','Compound-bootstrap intervals where shown'],
],columns=['Supplementary figure','Purpose','Relation to main claim','Interval type'])
sheets.append({'name':'S21 Figure index','sections':[
    section('Supplementary Table S21. Supplementary figure index','Index linking each supplementary figure to its role and interval type.',['FINAL_SUPPLEMENTARY_FIGURE_LEGENDS.md'],figure_index)]})

index=[]
for i,s in enumerate(sheets,1):
    index.append([i,s['name'],'; '.join(sec['title'].split('. ',1)[-1] for sec in s['sections']),sum(len(sec['rows']) for sec in s['sections'])])

payload={'title':'Supplementary Tables - Repeated-dose toxicity leakage audit across three resources','target_journal':'Journal of Cheminformatics','index_columns':['No.','Worksheet','Contents','Data rows'],'index_rows':index,'sheets':sheets}
(OUT/'supplementary_tables_payload.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
print(OUT/'supplementary_tables_payload.json')
