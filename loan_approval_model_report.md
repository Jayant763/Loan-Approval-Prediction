# Loan Approval Model — Summary Report

**Dataset:** 614 loan applications, 12 borrower/loan features, binary outcome (`Loan_Status`: Approved / Rejected).
**Class balance:** ~69% approved, ~31% rejected — moderate imbalance.

## 1. What was built

A full preprocessing + modeling pipeline (see companion notebook `loan_approval_modeling.ipynb`) that:

- Imputes missing values (median for numeric fields, most-frequent for categorical fields) and drops the
  non-predictive `Loan_ID`.
- Scales numeric features and one-hot encodes categorical features inside a single `ColumnTransformer`, so
  the exact same transformation is applied at training and inference time with no leakage.
- Handles class imbalance two ways — **class weighting** and **SMOTE oversampling** (applied only to the
  training fold) — so both approaches are compared rather than assumed.
- Trains and compares six model variants: Logistic Regression, Random Forest, and XGBoost, each with both
  imbalance strategies.
- Evaluates with precision, recall, F1 (for both classes) and ROC-AUC on a held-out 20% test set, plus
  5-fold stratified cross-validation for a more robust ranking.

## 2. Model comparison

| Model | Test ROC-AUC | CV ROC-AUC (mean ± std) | Precision (Approved) | Recall (Approved) |
|---|---|---|---|---|
| Logistic Regression (SMOTE) | 0.876 | 0.742 ± 0.035 | 0.86 | 0.88 |
| Logistic Regression (class weight) | 0.855 | 0.751 ± 0.027 | 0.87 | 0.88 |
| XGBoost (SMOTE) | 0.768 | **0.754 ± 0.035** | 0.82 | 0.82 |
| XGBoost (scale_pos_weight) | 0.780 | 0.746 ± 0.040 | 0.84 | 0.82 |
| Random Forest (class weight) | 0.779 | 0.741 ± 0.019 | 0.84 | 0.92 |
| Random Forest (SMOTE) | 0.786 | 0.740 ± 0.020 | 0.84 | 0.89 |

**Key takeaway:** on a single 80/20 split, logistic regression looks like the standout (ROC-AUC 0.86–0.88),
but under 5-fold cross-validation — a more reliable estimate given the dataset is only 614 rows — all six
models cluster tightly between **0.74 and 0.75 ROC-AUC**. The apparent logistic regression advantage on the
single test split is mostly split-to-split noise, not a real generalization gap. With a dataset this size,
we treat the CV numbers as the trustworthy signal and the models as **roughly tied** in predictive power.

Given that tie, **logistic regression with class weighting** is the recommended choice for deployment:
it matches the tree-based models on cross-validated ROC-AUC, is simpler to maintain, faster to retrain,
and — critically for a lending decision — its coefficients are directly interpretable, which matters for
explaining declines to applicants and for internal model governance/audit.

## 3. What drives approval

- **`Credit_History`** is by far the strongest predictor across every model. Applicants with a clean credit
  history are approved at a much higher rate — consistent with real-world underwriting and a good sign that
  the model has learned a sensible, defensible signal.
- **Income fields** (`ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`) matter, but far less than credit
  history — on their own they're weak predictors here, suggesting the historical approval decisions in this
  dataset leaned heavily on credit history over raw income level.
- **Property area, marital status, education, self-employment** have smaller effects. These are worth a
  fairness/bias review before production use, since they aren't direct measures of repayment capacity and
  could raise disparate-impact concerns depending on jurisdiction.

## 4. Trade-offs

- **Class weighting vs. SMOTE:** both work about equally well here. Class weighting is preferred in
  production — no synthetic data to generate, store, or explain, and one fewer moving part in the pipeline.
- **Logistic regression vs. tree-based models:** trees (Random Forest, XGBoost) offer no measurable accuracy
  edge on this dataset once evaluated properly (cross-validation), while giving up interpretability. Trees
  may pull ahead on larger, richer datasets with more non-linear interactions — worth revisiting if more
  data becomes available.
- **Precision vs. recall on approvals:** raising the decision threshold above 0.5 increases precision on
  approvals (fewer risky loans slip through) but reduces recall (more decent applicants get rejected or
  deferred). The right balance depends on the lender's relative cost of a bad loan vs. a missed good
  customer — a business/credit-risk decision, not a purely statistical one.

## 5. Recommended deployment threshold

Using the logistic regression (class-weighted) model's approval probability:

| Threshold | Precision (Approved) | Recall (Approved) | Notes |
|---|---|---|---|
| 0.50 (default) | 0.82 | 0.82 | Balanced, but likely too permissive on risk for lending |
| **0.60** | **~0.83** | **~0.78** | Recommended starting point — modestly more conservative |
| 0.70 | ~0.82 | ~0.65 | Noticeably more conservative; more manual review volume |

**Recommendation:** deploy with a decision threshold around **0.60** rather than the default 0.50, since
false approvals (a bad loan) are typically more costly to the lender than false rejections (a missed
applicant, who can appeal or reapply). For production, we further recommend a **three-band policy** instead
of a single hard cutoff:

- **P(approved) ≥ 0.75 → auto-approve**
- **P(approved) ≤ 0.35 → auto-reject**
- **0.35 – 0.75 → route to manual underwriting review**

This keeps automation for clear-cut cases while ensuring borderline applicants get human judgment — the
band width can be tuned as more labeled outcomes (actual defaults) become available post-launch.

## 6. Caveats

- Only 614 records — CV standard deviations (±0.02–0.04 ROC-AUC) show real split-to-split variability, so
  treat exact metric values as approximate, not precise.
- The label used (`Loan_Status`) reflects historical approval *decisions*, not actual repayment outcomes.
  If default data becomes available, retraining against actual repayment would produce a more directly
  risk-relevant model.
- Recommend a periodic bias/fairness audit on protected or quasi-protected fields (`Gender`, `Married`)
  before and after deployment.
