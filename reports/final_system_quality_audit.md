# Final System Quality Audit

**Audit date:** 27 November 2026  
**Project:** `BankMarketingPredictionSystem`  
**Overall readiness:** **PARTIAL** — the protected Model 1 artifacts, Model 2 saved pipeline, decision rules, registered page inventory, and automated Python tests verify successfully. Browser-level checks, bulk upload/download UI interaction, and rendering every dynamic page in a real browser remain unverified.

## Executive summary

The project contains the existing integrated three-layer Streamlit application. Model 2 is an independent survey-regression pipeline and Layer 3 is rule-based decision support, not a third learned model. The protected Model 1 file set was hashed before the work and all 22 recorded files still match those exact SHA-256 values.

Model 2's raw dataset is 423 × 27, its saved artifact is the Lasso pipeline with the expected 11 ordered input features, and recomputed holdout metrics match the report: MAE 0.8342308, MSE 1.1192577, RMSE 1.0579498, and R² 0.4807104. Its dedicated 11-test suite and the project 22-test `unittest` suite pass. All six rule combinations and score boundaries have dedicated passing tests.

The running Streamlit server started and returned HTTP 200. Headless AppTest found no exception on the dashboard and found exactly 21 uniquely named registered pages. The attempt to use AppTest's `switch_page` for the dynamically registered callable pages is unsupported by that harness and failed to resolve the page path; this is not evidence of a website failure, so page-by-page rendering remains **PARTIAL**. Browser automation is not installed, and actual upload/download widget interaction and narrow viewport behavior were not tested.

One missing Model 2 compatibility module (`ml/model2/app.py`) was restored as a wrapper to the existing integrated Model 2 prediction renderer. It does not introduce a separate application, retrain, select another model, or change either model artifact.

## Initial condition and audit scope

Read the prior Model 1 verification, Model 2 audit and implementation reports, and website integration report. Inspected `main.py`, registered page files/renderers, shared data/prediction/dashboard utilities, Model 2 training and saved resources, requirements, and tests. Audited the repository for fallback-related patterns including `fallback`, `mock`, `dummy`, `sample`, `demo`, `placeholder`, `synthetic`, `random`, `except`, `pass`, and defaults. Findings below cover the material behavior discovered; benign language and test-only occurrences are not treated as runtime substitution.

The initial Model 1 baseline is the 22-file SHA-256 inventory in the previous audit work. All 22 still match. Model 1 training/evaluation source, prediction utility, dataset, preprocessed data, saved model artifacts and established metrics were not edited or regenerated.

## Fallback and error-handling audit

| File / location | Behavior found | Class | Risk / action and result |
|---|---|---:|---|
| `main.py` dashboard metric loaders | Previously had a saved target-distribution substitute and displayed a misleading zero algorithm count on missing data. | C → corrected | Dashboard now derives counts and selection from actual source/config/artifact records and displays “Unavailable” or a visible resource error instead of substituting. |
| `main.py` page registration | Explicitly registers page functions and the selected Model 1 artifact information. | A | No alternate artifact selection; absent required resources fail visibly. |
| `utils/prediction.py` | Validates the selected Model 1 artifact, schema and runtime metadata; returns visible errors rather than substituting another estimator. Empty batch result is an intentional no-op. | A | Existing Model 1 prediction implementation was preserved. |
| `utils/integrated_pages.py` Model 1 cache guard | Compares model/config/schema file signatures on app startup and invalidates Model 1's cached loader when those resources change; missing resources cause an actionable failure. | A | Regression test covers changed signatures and missing resources. Model 1 pipeline source was not altered. |
| `utils/dashboard.py` cached file readers | Cache keys include file-content digests so same-path edits invalidate cached content. | A | Regression test confirms updated file content is returned. |
| `utils/integrated_pages.py` Model 2 loader | Requires artifact and metadata on each load path, uses content digests for cache identity, checks sklearn version and pipeline/schema/target metadata. | A | Missing resources do not produce stale success; tested for missing files and changed metadata. |
| `pages/3_Preprocessing.py` preview cache | Cache identity includes the source content digest. A transformation preview is explicitly described as a preview/demo of actual source rows, not as a model result. | A / D | Source-based preview; changed content refreshes. No synthetic result is shown. |
| `utils/dashboard.py` type inference | Catches conversion errors to proceed from integer to numeric to text classification. | A | Intentional type detection; not used to suppress a prediction or substitute data. |
| `main.py` and integrated prediction forms | Former widget defaults could make missing inputs appear supplied. | C → corrected | Numeric/select inputs now begin blank and reject incomplete submission with visible validation. No median/default profile is inserted into live predictions. |
| `utils/integrated_pages.py` `_predict_m2` and `_rule` | Reject missing, nonfinite, nonnumeric/out-of-range scores and unknown Model 1 class labels. | A | Validates before prediction/rule evaluation; covered by tests. |
| `utils/prediction.py` bulk CSV validation | Rejects bad headers, empty/header-only input, excessive size/rows, and bad records; failed rows are reported rather than replaced with dummy values. | A | Backend tests cover valid multirow input, invalid rows, missing columns, empty input, limits and safe CSV formula output. |
| `ml/model2/run_model2.py` seeded split/CV and permutation importance | Uses fixed random seeds for reproducibility. | A | Randomness is confined to reproducible sampling/model procedures; no random prediction result is generated. Training script is not run by website startup. |
| `tests/**` mocks/sample fixtures | Test-only stand-ins and sample inputs. | D | Not imported by the user application. |
| `utils/dashboard.py` unused `count_saved_model_files` helper | A missing directory could return zero; helper is not used for displayed metrics. | E | No user-facing fallback path. Consider deleting only if the helper gains a caller; no change needed for this audit. |
| `ml/model2/app.py` | The compatibility module was absent at audit start. | C → corrected | Restored as a wrapper around the integrated saved-pipeline renderer; direct execution explains the supported `streamlit run main.py` command. |

No runtime dummy dataset, mock prediction, random prediction, alternate saved model, fabricated chart, arbitrary user path loading, or fake download content was found in the inspected application paths. Model 1 and Model 2 remain independent populations; Layer 3 displays that limitation and does not merge their records.

## Dataset, artifact and metric verification

| Area | Status | Evidence |
|---|---|---|
| Model 1 source data | **PARTIAL** | `data/raw/01_original_dataset.csv` exists, has 41,188 records and the project model schema. Its recorded SHA-256 is unchanged. The audit confirms the project dataset but does not independently prove external UCI provenance from the file name alone. |
| Model 1 feature schema | **PASS** | Existing artifact/config uses 20 ordered input features. Existing backend tests check exact schema, transformation behavior and class-probability mapping. |
| Model 1 saved artifact and metrics | **PASS** | `ml/saved_models/duplicate_safe_v2/selected_model.joblib` remains byte-identical. Existing verified reference: Random Forest; CV F1 0.494130, holdout F1 0.493859, ROC-AUC 0.804671; 41,188 rows and 11.27% positive rate. The protected metrics and prediction references are hash-identical. |
| Model 2 raw dataset | **PASS** | `data/model2/raw/CODED_DATA(paper).csv`: 423 × 27; SHA-256 `98a782f559a786d6d50d4303b4c50f316f82b857ddd80d15f293f34ff151e9d0`, matching the recorded report hash. |
| Model 2 target/predictors | **PASS** | `ml/model2/run_model2.py`: `BI_SCORE = (BI1 + BI2) / 2`; predictors are `FQPB, PBC1–PBC4, RP1–RP3, RA1–RA3`. BI1/BI2 are not predictors. Derived data is written separately. |
| Model 2 preprocessing and comparison | **PASS** | Median imputation and standardization are inside every candidate Pipeline and therefore refit in each CV fold. One seeded 338/85 split and identical shuffled five-fold CV are used across eight estimators. GridSearchCV tunes on training data only using negative RMSE and refits the selected configuration on training data. Test results are not used to select the model. |
| Model 2 saved artifact | **PASS** | `ml/model2/artifacts/intention_pipeline.joblib` loads in a fresh `.venv` Python process; steps are `SimpleImputer`, `StandardScaler`, `Lasso`. Metadata model name, target, feature list/order, row counts and sklearn version correspond to the artifact. |
| Model 2 reported metrics | **PASS** | Independently recomputed from `reports/model2/test_predictions.csv`; MAE 0.8342308157, MSE 1.1192576834, RMSE 1.0579497547, R² 0.4807104342. Rounding matches reported values. CV RMSE winner is Lasso at approximately 1.0498. |

## Prediction, decision rules, application and pages

### Model 1 prediction and bulk

**PARTIAL.** Existing tests in `tests/test_prediction_backend.py` exercise valid individual predictions, output probabilities, schema order, missing/invalid categories and numeric values, boundary/guardrail values, unavailable/malformed artifact handling, transformation rules, multiple valid bulk rows, failed rows, missing columns, empty/header-only CSV, row/file limits and output sanitization. The multirow backend results match individual predictions. Model 1 remains byte-identical.

The UI upload widget and download click-through were **NOT TESTED**. Thus the displayed/downloaded UI file equivalence and actual browser file upload are not claimed as passed. Browser automation packages (Playwright and Selenium) are unavailable. AppTest did run the Customer Prediction page with a valid form and displayed an actual model prediction in earlier headless verification. Empty form validation is visible.

### Model 2 prediction

**PASS (pipeline contract); PARTIAL (full UI).** The fresh process loaded the saved artifact; suite tests check valid single and multirow inputs, schema order, missing feature, invalid text, nonfinite/out-of-range input, missing artifact/metadata, changed metadata invalidation, nonfinite model output, and finite sensible-range predictions including scale extrema. No clipping is applied. A documented median imputer accepts a missing cell in the lower-level model contract; the integrated form itself requires complete entries.

The prediction means estimated self-reported one-year intention on a 1–7 survey scale. It is not a guaranteed investment behavior or financial recommendation. The integrated prediction page was headlessly exercised with a valid profile and rendered a finite prediction; blank submission was rejected visibly.

### Layer 3 decision rules

**PASS.** `utils/integrated_pages.py` uses the six combinations of Model 1 YES/NO and intention bands `<3`, `3–<5`, and `≥5`. Test cases cover every combination, threshold boundaries 3 and 5, full scale coverage, overlap checks, unknown classes, nonfinite and out-of-scale values. Rule descriptions identify interpretation/next analytical step and preserve the limitation that the two models use different datasets and populations. It is explicitly rule-based decision support, not a trained third model; no personal financial advice is made.

### Streamlit startup and registered pages

**Startup: PASS.** Ran the existing project with `.venv` Python and `streamlit run main.py --server.headless true --server.port 8502`; the server started and `curl.exe` received HTTP 200. The process was stopped after the check. Headless `AppTest` of the main page had no exceptions and showed the live dashboard metrics.

**Registered page inventory: PASS. Rendering all routes: PARTIAL.** AppTest registered exactly 21 pages with 21 unique names. Integrated callable pages cannot all be independently routed through the current AppTest `switch_page` harness (it resolves callable pages as file paths); prior direct AppTest runs exercised the integration renderers, existing Model 1 pages, customer prediction, and bulk page without exceptions. A real browser navigation sweep was unavailable, so navigation clicks, visual blank-page behavior, and responsive layout are not marked fully verified.

| # | Registered page | Layer | Status |
|---:|---|---|---|
| 1 | Dashboard | Shared | PASS — AppTest no exception; live metrics rendered |
| 2 | Dataset Explorer | 1 | PARTIAL — headless renderer exercised; no browser navigation |
| 3 | EDA & Analytics | 1 | PARTIAL — headless renderer exercised; no browser navigation |
| 4 | Preprocessing | 1 | PARTIAL — headless renderer exercised; no browser navigation |
| 5 | Model Development | 1 | PARTIAL — headless renderer exercised; no browser navigation |
| 6 | Train/Test Split & Cross-Validation | 1 | PARTIAL — headless renderer exercised; no browser navigation |
| 7 | Model Evaluation | 1 | PARTIAL — headless renderer exercised; no browser navigation |
| 8 | Customer Prediction | 1 | PARTIAL — form rendered and prediction tested headlessly |
| 9 | Bulk Prediction | 1 | PARTIAL — page rendered; uploader/download interaction not tested |
| 10 | Investment Dataset Explorer | 2 | PARTIAL — callable renderer headlessly exercised |
| 11 | Investment EDA & Analytics | 2 | PARTIAL — callable renderer headlessly exercised |
| 12 | Investment Data Preprocessing | 2 | PARTIAL — callable renderer headlessly exercised |
| 13 | Investment Model Development | 2 | PARTIAL — callable renderer headlessly exercised |
| 14 | Investment Train/Test & Cross-Validation | 2 | PARTIAL — callable renderer headlessly exercised |
| 15 | Investment Model Evaluation | 2 | PARTIAL — callable renderer headlessly exercised |
| 16 | Investment Intention Prediction | 2 | PARTIAL — valid/empty form headless checks |
| 17 | Integrated Decision Support Center | 3 | PARTIAL — rules fully tested; browser navigation not tested |
| 18 | Algorithm Laboratory | Shared | PARTIAL — callable renderer headlessly exercised |
| 19 | Project Documentation | Shared | PARTIAL — callable renderer headlessly exercised |
| 20 | Viva Preparation | Shared | PARTIAL — callable renderer headlessly exercised |
| 21 | Ethical Considerations | Shared | PARTIAL — callable renderer headlessly exercised |

“Scenario Explorer” is presented within the Integrated Decision Support page and is not a separate registered route. The 21-page inventory matches the project navigation requirements.

## Graphs, dashboard, cache, dependencies and security

### Graphs

**Model 2 figures: PASS (file/source inspection and visual review).** All ten expected PNG files exist, have nonzero size, and were opened for visual inspection in the prior graph review. Titles, labels, data sources and readability were checked. They derive from the actual coded source, saved CV/tuning/comparison, holdout predictions or permutation outputs. The algorithm RMSE plot has somewhat crowded rotated labels; this is a readability limitation, not a data mismatch. Comparison rankings and metric charts agree with `model_comparison.csv`. No placeholder graph was found.

Files reviewed: `coded_value_frequencies.png`, `scale_item_correlation_heatmap.png`, `scale_item_boxplots.png`, `intention_item_distributions.png`, `features_vs_target.png`, `algorithm_rmse_comparison.png`, `mae_rmse_r2_comparison.png`, `best_model_diagnostics.png`, `cross_validation_rmse.png`, and `permutation_importance.png` in `reports/model2/figures/`.

**Model 1 and shared graphs: PARTIAL.** Reported figures reference saved Model 1 analysis/evaluation artifacts; the whole set was not freshly rendered through a browser at this final pass. Content-based cache keys prevent stale same-path figures/data. Existing EDA SVGs and saved evaluation plots exist; missing images surface as errors rather than substitute graphics.

### Dashboard metric verification

**PASS.** AppTest dashboard values match source/artifacts: Model 1 41,188 records, 20 input features, 11.27% target rate, six compared algorithms, selected Random Forest and verified CV/holdout results; Model 2 423 records, 27 columns, eight algorithms, selected Lasso, CV RMSE ~1.0498, holdout MAE/MSE/RMSE/R² as above. Values are loaded from local project results/configuration, not static constants offered as substitutes. Dashboard labels clarify feature count and percentages.

### Caching and resources

**PASS.** Dashboard cached readers include file content digests; preprocessing preview cache includes source digest; Model 2 cache is keyed on artifact and metadata content and checks required resources before returning. A main-app guard invalidates Model 1's existing loader cache on model/config/schema signature changes and errors on missing files. Cache refresh and missing-resource behaviors have regression tests. Website startup does not train either model.

### Dependencies and security

**PARTIAL.** `requirements.txt` pins the inspected runtime versions (Python 3.13.17, Streamlit 1.67.0, scikit-learn 1.9.1 and associated numerical/plotting packages). Fresh-process imports, artifact deserialization, and `compileall` succeeded in `.venv`. `requirements-dev.txt` lists pytest but pytest is not installed; no dependency was installed. Playwright/Selenium are not installed. Upload backend validation includes CSV format, size (10 MiB) and row limits (10,000); user-controlled file paths are not accepted. Joblib loads only project-owned fixed artifacts. No credentials were found in the inspected source scan; no secrets are reproduced here. Security review is source-level, not a penetration test.

## Automated test results

| Test / check | Result |
|---|---|
| Model 2-specific suite: `\.venv\Scripts\python.exe -m unittest discover -s ml\model2\tests -v` | **PASS — 11 tests** |
| Project unittest suite: `\.venv\Scripts\python.exe -m unittest discover -s tests -v` | **PASS — 22 tests** |
| Python syntax compilation: `\.venv\Scripts\python.exe -m compileall -q main.py utils ml\model2 pages` | **PASS — exit 0** |
| Six Layer 3 rules and boundaries | **PASS — included in project suite** |
| Model 1 prediction/bulk backend checks | **PASS — included in project suite** |
| Model 2 saved pipeline contract | **PASS — included in Model 2 suite** |
| Dynamic page route sweep with AppTest `switch_page` | **NOT TESTED — harness cannot resolve callable `st.Page` entries as script paths** |
| Browser/UI automation | **NOT TESTED — no Playwright/Selenium installed** |
| Actual upload widget and download click-through | **NOT TESTED — AppTest uploader state could not be exercised; backend is covered** |
| Existing pytest suite | **NOT RUN — pytest module is not installed** |
| Narrow viewport / responsive browser test | **NOT TESTED — no browser automation** |

No test failed in the executed suites. Streamlit emitted expected bare-mode context warnings during unit tests; they did not correspond to test failures. The default `python` launcher was inaccessible in the shell, so all Python checks used the project's `.venv` interpreter.

## Files modified in this QA work

The integration QA fixes were restricted to shared website integration and Model 2/report/test paths: `main.py`, `utils/integrated_pages.py`, `utils/dashboard.py`, `pages/3_Preprocessing.py`, Model 2 implementation/UI/report files, Model 2 and website regression tests, `reports/website_integration_report.md`, and this audit report. `ml/model2/app.py` was restored as a compatibility wrapper. No Model 1 training/evaluation source, data, saved model, prediction utility or established metrics/report file changed; the protected Model 1 hash comparison below is the integrity check.

## Model 1 hash comparison

**PASS — 22/22 exact matches.** The following protected set was compared byte-for-byte by SHA-256 against its pre-change inventory: original and preprocessed datasets; Model 1 training/evaluation source; prediction utility; current and historical saved model artifacts; selected model; current metrics, predictions, hyperparameters and comparison summary; Model 1 verification report; and the saved-model placeholder file. Every recorded path exists and matches. No Model 1 retraining was performed.

## Rubric and remaining limitations

The academic rubric estimates below concern evidence in the Model 2 project and are conservative; they are not an official grade.

| Section | Status | Evidence / supported estimate | Minimum remaining work |
|---|---|---|---|
| A. Data Collection and Description (2) | PARTIAL | 1/2 — `reports/model2/dataset_inspection.md`, raw CSV and implementation report document shape, coding, missingness and source note. | Attach authoritative questionnaire/codebook and resolve the paper’s 321 sample count versus 423 rows and BEH/MUTUAL_FUNDS discrepancy. |
| B. Descriptive Statistics (2) | COMPLETE | 2/2 — `descriptive_statistics.csv`, `column_profile.csv`, `value_frequencies.csv` and report interpretation. | No minimum correction for the current statistical evidence. |
| C. EDA and Visualization (2) | COMPLETE | 2/2 — ten inspected source/results-based figures and written interpretations. | Optional: reduce crowding on algorithm comparison labels. |
| D. Data Preparation (2) | COMPLETE | 2/2 — separate derived dataset, target construction, excluded predictors, documented pipeline imputation/scaling and leakage checks. | No required correction identified. |
| E. Train/Test Split and Cross-Validation (2) | COMPLETE | 2/2 — saved disjoint 338/85 indices, shared seeded five-fold CV and tuning records. | No required correction identified. |
| F. Model Implementation and Tuning (6) | COMPLETE | 6/6 — eight pipelines, parameter searches, tuning CSVs, comparison and selected saved pipeline; implementation report gives algorithms/formulas. | Search breadth is intentionally compact; broader search is optional. |
| G. Model Evaluation (8) | PARTIAL | 6/8 — holdout metrics independently recomputed, saved predictions/diagnostics and comparison are internally consistent. | Single 85-row holdout and close CV ranking limit precision; add repeated/nested evaluation or uncertainty intervals without reusing the final holdout for selection. |
| H. Deployment (4) | PARTIAL | 3/4 — saved artifact prediction is integrated and headlessly exercised; application starts. | Capture real-browser demonstration and navigation evidence. |
| I. Presentation and Viva (4) | PARTIAL | 3/4 — report has math, metric definitions, graph interpretations, limitations and viva Q&A. | Prepare a short slide/presentation artifact and rehearse with the app. |

Remaining system limitations: no full browser test, upload/download UI click-through, responsive viewport check, or pytest-runner result. External UCI provenance is not independently certified from the local filename. Model 2 data provenance/codebook discrepancies remain unresolved, and generalization evidence is limited by the holdout size. The standalone compatibility file only directs users to the main integrated entry point.

## Final checklist

| Check | Status |
|---|---|
| Model 1 integrity | **PASS** — 22/22 hashes unchanged |
| Model 1 prediction | **PASS** — backend and headless individual form exercised |
| Model 1 bulk prediction | **PARTIAL** — backend verified; upload/download UI not exercised |
| Model 2 pipeline | **PASS** |
| Model 2 prediction | **PASS** — saved artifact contract and integrated headless form |
| Model 2 evaluation | **PASS** — saved holdout recomputed |
| Layer 3 decision rules | **PASS** — all six combinations and boundaries |
| All registered pages | **PARTIAL** — 21 unique; no full browser sweep |
| All graphs | **PARTIAL** — all ten Model 2 figures reviewed; Model 1 full browser sweep not done |
| Dashboard metrics | **PASS** |
| No unintended silent fallbacks | **PASS** for audited application paths; corrections regression-tested |
| Application startup | **PASS** — Streamlit started and returned HTTP 200; headless dashboard AppTest passed |
| Existing test suite | **PASS** — project unittest suite; pytest runner unavailable |
| Browser UI testing | **NOT TESTED** |

## Exact run and test commands

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py
.\.venv\Scripts\python.exe -m unittest discover -s ml\model2\tests -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Normal app startup uses the saved artifacts and does not retrain. Do not run `ml/model2/run_model2.py` during a live demonstration unless intentionally regenerating the experiment outputs.

## Final readiness assessment

The application is **ready for a controlled local demonstration with explicit limits**: both saved models and all six Layer 3 rules are connected to the existing site, the dashboard and server startup work, and project tests pass. It is **not fully verified for academic submission** until browser navigation and upload/download interactions are demonstrated, the Model 2 codebook/provenance discrepancies are explained, and presentation evidence is prepared. Model 1's protected implementation and artifacts remain unchanged.
