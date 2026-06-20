# Stack Overflow 2025 Developer Salary Tier Classifier

A multi-class classification project predicting developer salary tier (Low / Mid / High) from the [Stack Overflow Developer Survey 2025](https://www.kaggle.com/datasets/stackoverflow/stack-overflow-2025-developer-survey), built around three career-focused questions: which learning path leads to high pay, how long it takes to land a professional coding role, and which roles are most accessible to career changers without a CS degree.

Built end-to-end following the **CRISP-DM** framework, from raw survey data to a tuned, explainable model.

![SHAP feature importance](artifacts/06_shap_bar_by_class.png)

---

## Project Overview

| | |
|---|---|
| **Dataset** | Stack Overflow Developer Survey 2025 (49,191 respondents) |
| **Problem type** | Multi-class classification (3 salary tiers) |
| **Primary metric** | ROC-AUC (macro, one-vs-rest) |
| **Final model** | Random Forest (tuned), ROC-AUC 0.8383 |
| **Modeling rows / features** | 20,252 / 64 |

The project answers three questions aimed at students, bootcamp graduates, and career changers:

- **Q1 — Learning path:** Does *how* someone learned to code (bootcamp, self-taught, degree) predict who reaches High-tier pay?
- **Q2 — Time to first job:** How long does it realistically take to land a professional coding role, and does a faster path mean higher pay?
- **Q3 — Role accessibility:** Which developer roles are most reachable for career changers without a CS degree?

Each question is answered twice — once descriptively through EDA, and once predictively through SHAP — and the two answers don't always agree. That tension is the core finding of the project (see below).

---

## Methodology

**Target construction:** `salary_tier` is engineered from `ConvertedCompYearly`, filtered to professional developers, with outliers removed via a floor of $1,000 and an IQR × 3 cap. Tiers are defined by percentile cutoffs on the cleaned distribution:

- **Low:** below $55,687 (33rd percentile)
- **Mid:** $55,687 – $104,015
- **High:** above $104,015 (66th percentile)

The resulting classes are near-perfectly balanced (32.8% / 33.1% / 34.1%), so no class-weighting or resampling was needed.

**Feature pipeline:** Multi-label survey columns (`LearnCode`, `DevType`, `LanguageHaveWorkedWith`, AI tool usage) were exploded and binarized, ordinal fields (`EdLevel`, `OrgSize`, `JobSat`, `RemoteWork`) were custom-encoded, and country was grouped into seven regions before one-hot encoding — producing a final matrix of 20,252 rows × 64 features.

**Model selection:** Three baseline models (Logistic Regression, Random Forest, XGBoost) were compared on an 80/20 stratified split. XGBoost scored marginally highest (ROC-AUC 0.8340 vs. Random Forest's 0.8320), but a pre-defined tiebreak rule — *prefer the simpler model within a 0.005 ROC-AUC margin* — selected **Random Forest**, prioritizing explainability over a marginal score gain.

**Tuning:** 50-round Optuna search (`StratifiedKFold`, 5 splits) improved ROC-AUC macro from 0.8320 to **0.8383** and F1-macro from 0.6617 to **0.6686**. Mid-tier recall rose from 0.55 to 0.59. The best `max_depth` (20) landed at the edge of the searched range (3–20), flagged as a scope limitation rather than a confirmed optimum.

**Explainability:** SHAP (`TreeExplainer`) was applied to the tuned model to test whether the descriptive EDA findings held up once region, tenure, and other confounders were controlled for.

---

## Key Findings

### From the data, descriptively (NB02)

- **Learning method and pay:** Coding bootcamp graduates show the **lowest** median salary of any learning method ($33K), a 58% gap versus the highest-paying method, blogs/podcasts ($79K). Bootcamp and university-credentialed paths both rank at the bottom — likely reflecting that their graduates are earlier in their careers, not lower-skilled.
- **Time to first job:** Counter-intuitively, **High-tier earners took slightly *longer*** to reach a professional role (median ~5 years) than Low-tier earners (~4 years). The "fastest path in" is not where the pay advantage comes from.
- **Role accessibility:** Among non-degree High-tier earners, **full-stack developer is the most accessible role** (35.6%) — more common in this group than among degree holders. Embedded systems and data engineering roles appear *exclusively* among degree holders, consistent with those roles requiring stronger CS fundamentals.
- **Regional pay gap:** Median salary ranges from $140K (North America) to $16K (South Asia) — an 8.75× spread, the widest gap of any feature examined.

### From the model, predictively (NB06)

SHAP analysis on the tuned Random Forest reveals a genuine tension with the descriptive findings above:

- **`region_North America` is the single strongest predictor** of High-tier classification — roughly 2× the mean |SHAP| value of the next-strongest feature.
- **Tenure (work experience, years coding) ranks second and third.**
- **Learning method, education level, and specific role all rank far lower** than the project's original framing assumed — education ranks 12th, the first learning-method flag ranks 14th, and `is_new_role` ranks 43rd of 64 features.

**The honest takeaway:** once region and tenure are controlled for, *how* someone learned to code and *which* role they hold carry comparatively little independent predictive weight. The path in matters less than staying in — tenure and geography explain most of what the model can predict; everything else is a smaller, secondary signal.

---

## Repository Structure

```
.
├── 01_data_extraction.ipynb      # Load via kagglehub, initial inspection
├── 02_eda.ipynb                  # Salary analysis, Q1/Q2/Q3 descriptive answers
├── 03_feature_engineering.ipynb  # Multi-label binarization, encoding, final feature matrix
├── 04_modeling.ipynb             # Baseline model comparison (LR / RF / XGBoost)
├── 05_tuning.ipynb               # Optuna hyperparameter tuning
├── 06_explainability.ipynb       # SHAP analysis, business-question answers
├── artifacts/                    # Saved charts, preprocessed data, and small model objects
├── Report/                       # Findings slide deck (PDF + source HTML)
└── Finding_report_slide_deck.pdf # Standalone visual summary of the project
```

**Note:** the two largest trained model files (`04_model_rf.joblib`, `05_best_model.joblib`) are excluded from version control via `.gitignore` due to size — both are fully reproducible by re-running `04_modeling.ipynb` and `05_tuning.ipynb`.

---

## Limitations

- **Mid-tier is structurally harder to classify** — it's a percentile band bounded on both sides, not a modeling deficiency. Confusion matrix errors are overwhelmingly between adjacent tiers (Low↔Mid, Mid↔High); Low↔High confusion is rare (4–7%).
- **SHAP shows correlation, not causation** — the model leans on region and tenure because they're statistically useful, not necessarily because they're the only "fair" predictors of pay.
- **Hyperparameter search was bounded** — `max_depth` selected the edge of its search range, so a wider search may yield further improvement.
- **`new_role_level`**, an ordinal feature capturing recency of role change, was deliberately excluded after a cost/benefit review mid-pipeline; its simpler binary counterpart (`is_new_role`) ranking 43rd of 64 in the final SHAP analysis validated that decision.

---

## Stack

Python · pandas · scikit-learn · XGBoost · Optuna · SHAP · seaborn / matplotlib · kagglehub · pyarrow

---

## Author

**Seiha Vat** — Data Scientist · Advanced Analytics & Machine Learning
