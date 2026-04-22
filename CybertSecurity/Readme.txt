I. Core pipeline:
1. Data Preprocess:
data_pipeline.py
    → Main pipeline
    → Loads CIS, AWS, Azure data
    → Builds candidate pairs + causal edges

getAwsRules.py    
    → Extract AWS Rules

2. Azure mapping:
DataPreprocess/azure_cis_mapping.py
    → Maps Azure policies to CIS controls
    → Extracts candidate pairs (Azure side)

3. Risk dataset creation:
DataPreprocess/build_risk_dataset.py
    → Creates dataset for risk prediction
    → Output: risk_dataset.json

4. Candidate dataset creation:
DataPreprocess/build_candidate_dataset.py
    → Creates control–rule pairs
    → Output: candidate_dataset.json


II. RISK PREDICTION MODELS

These scripts learn:
    rule → risk categories

1. Deep model:
train_risk_model.py
    → SBERT + MLP
    → Multi-label classification

2. Baseline model:
train_risk_logreg.py
    → SBERT + Logistic Regression
    → Baseline comparison


III. CANDIDATE USEFULNESS MODELS

These scripts learn:
    (control, rule) → usefulness score

1. Deep model:
train_candidate_model.py
    → SBERT features + MLP
    → Binary classification

2. Baseline model:
train_candidate_logreg.py
    → SBERT features + Logistic Regression


IV. GRAPH-BASED (HGT) EXPERIMENTS

These scripts correspond to the graph-based approach
1. Model definition + inference:
CK-HGT_training.py
    → CKHGTLinkPredictor
    → Uses HGTConv from PyTorch Geometric

2. Graph Generation:
graph_generation.py
    → creates ckhgt_graph.pt

3. Graph loading + embedding
graph_loader.py
    → Loads ckhgt_graph.pt
    → Computes embeddings

These scripts were used for:
link prediction
ranking evaluation


V. EVALUATION & ANALYSIS

1. Main evaluation script:
Evaluation/evaluate_all.py
    → Aggregates:
        risk model results
        candidate model results
        cross-cloud ranking

2. Cross-cloud ranking:
rank_cross_cloud.py
    → Ranks AWS vs Azure candidates
    → Computes dominance & coverage

3. Support analysis:
support_analysis.py
    → Computes:
        support quality
        confidence score
        mapped rule counts

4. Evaluation loader
evaluation_loader.py
    → Loads saved results
    → Feeds evaluation pipeline


VI. VISUALIZATION

1. Plot generation:
plot_results.py
    → Generates:
        F1 comparison
        Precision vs Recall
        Model comparison plots

2. Confusion matrix:
evaluation_detailed.py
    → Generates:
      candidate usefulness models:
        a standard binary confusion matrix
        precision–recall curve
        threshold analysis plot
        calibration curve
        provider-specific metrics
        ranking metrics by CIS control

      risk models:
        multi-label confusion outputs per class


VII. STREAMLIT APPLICATION (FINAL SYSTEM)

1. Main UI
app.py
    → Interactive system:
        control selection
        recommendations
        risk breakdown
        simulation

model_loader.py
    → Loads necessary output files for app.py        

2. UI components:
ui_components.py
    → Rendering:
        cards
        risk tags
        metrics

3. RAG explanation:
rag_explainer.py
    → Generates explanation text (LLM-based)

4. Report generation:
report_generator.py
    → Creates structured output reports

5. Config (optional)
config.py
    → Paths, constants


VIII. DATA FILES

1. Processed outputs:
cis_data.json
aws_rules_full.json
Azure_CISv2_0_0.json
risk_dataset.json
candidate_dataset.json
final_evaluation_summary.json

Raw Data:
1. https://docs.aws.amazon.com/config/latest/developerguide/managed-rules-by-aws-config.html
2. https://github.com/Azure/azure-policy/: Azure_CISv2_0_0
3. https://www.cisecurity.org/insights/white-papers/cis-controls-v8-mapping-to-nist-csf-2-0