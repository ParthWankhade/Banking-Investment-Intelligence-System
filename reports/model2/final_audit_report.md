# Model 2 Final Quality Audit

Audit scope: Model 2 source, saved outputs, standalone Streamlit entry point, and project tests. Model 1 files were treated as read-only. Audit date: 27 November 2026.

## Technical verification

| Check | Result and evidence |
|---|---|
| Source and target | `data/model2/raw/CODED_DATA(paper).csv` is 423 × 27. The training script constructs `BI_SCORE = (BI1 + BI2) / 2` and writes the derived frame separately. The raw input is left alone. |
| Predictors and leakage | Exactly `FQPB`, `PBC1`–`PBC4`, `RP1`–`RP3`, `RA1`–`RA3`. Neither BI1 nor BI2 is in `FEATURES`; they are target components. Ambiguous/current-behavior fields, concatenated GOAL and unmapped demographic codes are excluded. No direct target leakage found. |
| Preprocessing | Median `SimpleImputer` and `StandardScaler` precede each estimator in a scikit-learn pipeline. The pipeline is passed into `GridSearchCV`, so imputation/scaling are refit within each CV training fold. |
| Split and tuning | Seeded 80/20 split yields 338 train and 85 test rows. Saved indices are disjoint and cover all 423 rows. All eight model searches and shared shuffled five-fold CV use only `X_train/y_train`; test data is not used to select hyperparameters. Search uses `GridSearchCV` with negative RMSE scoring, `refit=True`, and fixed parameter grids documented in `ml/model2/run_model2.py` and `reports/model2/tuning_*.csv`. The grids are reasonable compact searches for this small dataset, but are not exhaustive. |
| Comparison/selection | All eight algorithms use the same train/test split and fold definition and are ranked by mean training-CV RMSE. Lasso is correctly selected at 1.049836 CV RMSE; Ridge is 1.0602, a small 0.0104 gap relative to fold variability. The saved estimator is refitted by GridSearchCV on all 338 training rows. |
| Saved artifact | `ml/model2/artifacts/intention_pipeline.joblib` contains imputer, scaler, and Lasso estimator. `model_metadata.json` records the ordered 11-feature schema, target formula, model, and split sizes. |

Independent recomputation from the raw BI1/BI2 values at saved test indices and saved `test_predictions.csv` actual/predicted values matches the reported metrics (floating-point precision): MAE **0.8342308**, MSE **1.1192577**, RMSE **1.0579498**, R² **0.4807104**. The saved actual values equal the recomputed target exactly. Reported rounded values are valid.

One data documentation concern remains: the dataset record describes 423 records, while the linked paper's method reports a sample of 321; the relationship is unresolved. The source record says BEH is reverse-coded, yet BEH equals MUTUAL_FUNDS row-for-row in this CSV. The report correctly flags both inconsistencies rather than resolving them speculatively.

## Model 2 tests and saved-pipeline verification

Command: `\.venv\Scripts\python.exe -m unittest discover -s ml\model2\tests -v` — **6 passed**. Checks cover pipeline contents/schema, one-row and batch prediction, finite sensible-scale predictions including all-minimum/all-maximum feature rows, strict feature order, missing column rejection, invalid text rejection, and missing-cell imputation. Tests use a fresh Python process to load the serialized pipeline.

The pipeline predicts finite scores on the 1–7 BI_SCORE scale for tested ordinary and boundary inputs. It does not clip outputs. Inputs must be a DataFrame with the exact feature names/order; missing required columns, reordered features, and nonnumeric text are rejected. A missing cell is accepted by the documented median imputer. “Sensible scale” was checked on representative and extrema rows; it is not a mathematical guarantee for every possible input combination.

## Streamlit verification

`ml/model2/app.py` is a separate Model 2 entry point and collects all 11 features with understandable labels, code identifiers, and 1–7 ranges. It describes the output as estimated stated investment intention, includes the 423-row/survey/uncertainty limitations, and disclaims guaranteed behavior and financial advice. It does not clip a prediction; an out-of-range result is visibly flagged.

Streamlit `AppTest` ran the app, confirmed 11 number inputs and no app exceptions, clicked Predict, and observed a displayed estimate of **4.44 / 7** for default widget values. Setting a widget above its 1–7 range was constrained by the widget. This is headless AppTest evidence, not a full browser or deployed-server test; no browser server was launched.

## Graph inspection

All ten generated figures were opened and inspected after the final workflow run. They are nonempty and based on the source dataset or fitted-model outputs. Titles and axes are present and generally readable. Model 2-only visual fixes were made in `run_model2.py`: GOAL frequencies show the top 20 codes (complete counts remain in CSV), ordinal boxplots omit meaningless repeated code ticks, and permutation-importance limits include negative values and uncertainty bars. The algorithm RMSE chart retains somewhat crowded diagonal labels and an in-plot legend, though values remain readable.

Figures reviewed: `coded_value_frequencies.png`, `scale_item_correlation_heatmap.png`, `scale_item_boxplots.png`, `intention_item_distributions.png`, `features_vs_target.png`, `algorithm_rmse_comparison.png`, `mae_rmse_r2_comparison.png`, `best_model_diagnostics.png`, `cross_validation_rmse.png`, and `permutation_importance.png`. The figures and interpretation text agree with saved comparison/permutation outputs. In particular, SVR has the lowest holdout MAE while Lasso wins the prespecified CV-RMSE selection; this is not a contradiction. No fabricated comparison values were identified.

## Documentation inventory

`model2_implementation_report.md` and `dataset_inspection.md` document dataset inspection and preparation. Comparison, tuning, predictions, metrics and frequencies are retained in CSVs. The implementation report contains interpretation of the graphs, limitations, run instructions, viva questions, and formulas for all eight algorithms and MAE/MSE/RMSE/R². Mathematical explanations were made explicit during this audit and the Model 2 workflow regenerated. Remaining evidence gap: no separate slide deck/presentation artifact, and source codebook/provenance details do not resolve the record-count and BEH discrepancies.

## Academic rubric evidence audit

Scores below are conservative evidence estimates, not official grading.

| Section | Status | Evidence and supported score | Missing evidence / minimum correction |
|---|---|---|---|
| A. Data Collection and Description (2) | Partial — **1/2** | `dataset_inspection.md`, `model2_implementation_report.md`, raw CSV, source citation; dimensions, fields, coding, nulls and duplicates documented. | Obtain/attach original questionnaire/codebook and reconcile 423 dataset rows with the paper's stated 321. |
| B. Descriptive Statistics (2) | Complete — **2/2** | `descriptive_statistics.csv`, `column_profile.csv`, `value_frequencies.csv`; report discusses code distributions and data quality. | No minimum correction for statistical evidence; semantic labels still benefit from a codebook (not assumed in this score). |
| C. EDA and Visualization (2) | Complete — **2/2** | Ten figures under `reports/model2/figures/`, reviewed; report has graph interpretations and the figures use observed data/results. | Optional polish: reduce diagonal tick crowding on `algorithm_rmse_comparison.png`. |
| D. Data Preparation (2) | Complete — **2/2** | `ml/model2/run_model2.py`, `model2_ready.csv`, report; derived target, documented exclusions, no missing data, pipeline preprocessing, leakage controls. | No minimum correction identified; retain current feature rationale. |
| E. Train/Test Split and Cross-Validation (2) | Complete — **2/2** | `train_indices.csv`, `test_indices.csv`, tuning CSVs, source; reproducible disjoint 338/85 split, shared five-fold CV confined to training. | No minimum correction identified. |
| F. Model Implementation and Tuning (6) | Complete — **6/6** | `run_model2.py`, eight `tuning_*.csv` files, `model_comparison.csv`, pipeline artifact, expanded algorithm equations in implementation report. | Search grids are compact; broader search is optional and should remain training-CV-only. |
| G. Model Evaluation (8) | Partial — **6/8** | `model_comparison.csv`, `test_predictions.csv`, `best_model_diagnostics.png`, other comparison figures, independent metric recomputation in this audit. | Small single holdout (85) and close CV rankings leave uncertainty; minimum improvement is repeated/nested evaluation or uncertainty intervals, clearly separated from the final untouched test. |
| H. Deployment (4) | Partial — **3/4** | `ml/model2/app.py`, artifact, successful AppTest; exact local run command below. | Headless test only; demonstrate in a browser/live local session for full deployment evidence. |
| I. Presentation and Viva (4) | Partial — **3/4** | Implementation report includes equations, metric explanations, figure interpretations, limitations, viva questions/answers and reproducibility. | No presentation/slides artifact; prepare a short presentation using existing report and verified figures. |

## Missing work and commands

The main substantive follow-up is to secure authoritative data provenance/codebook documentation and explain the 321/423 and BEH/MUTUAL_FUNDS discrepancies. For presentation evidence, create slides and demonstrate the app in a browser. Do not overstate generalization from this single 85-record test set.

From `BankMarketingPredictionSystem/`:

```powershell
.\.venv\Scripts\python.exe ml\model2\run_model2.py
.\.venv\Scripts\python.exe -m unittest discover -s ml\model2\tests -v
.\.venv\Scripts\python.exe -m streamlit run ml\model2\app.py
```

Existing project suite results: `.venv\Scripts\python.exe -m unittest discover -s tests -v` passed **15** tests. Seven pytest-style functions in `tests/test_duplicate_safe_split.py` were manually invoked and passed. `python -m pytest -q` could not run because pytest is not installed (`No module named pytest`); no dependency was installed. The project suite therefore has passing unittest/manual checks, but no pytest-runner result.

## Model 1 protection

No Model 1 source code, dataset, saved model, metrics, reports, dependencies, or prediction pipeline were modified. Changes and regenerated outputs were confined to Model 2 paths, including this report.
