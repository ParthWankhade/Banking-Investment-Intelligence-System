# Website Integration Report

## Summary

The existing Streamlit application now presents the **Banking & Investment Intelligence System** with the subtitle **An Integrated Machine Learning and Decision Support Platform**. The upgrade extends the existing `main.py` native navigation and retains the current Model 1 prediction services and pages. Model 2 uses its saved Lasso pipeline; it was not retrained for this integration. Layer 3 is explicitly rule-based and does not train a third model.

## Pages

The application registers 21 uniquely named routes:

- **Overview:** Dashboard.
- **Layer 1 — Bank Marketing Prediction:** Dataset Explorer; EDA & Analytics; Preprocessing; Model Development; Train/Test Split & Cross-Validation; Model Evaluation; Customer Prediction; Bulk Prediction.
- **Layer 2 — Investment Intention Prediction:** Investment Dataset Explorer; Investment EDA & Analytics; Investment Data Preprocessing; Investment Model Development; Investment Train/Test & Cross-Validation; Investment Model Evaluation; Investment Intention Prediction.
- **Layer 3 — Integrated Decision Support:** Integrated Decision Support Center.
- **Project Learning & Documentation:** Algorithm Laboratory; Project Documentation; Viva Preparation.
- **Ethics & guidance:** Ethical Considerations (covers all three layers).

The dashboard displays Model 1 dataset counts, feature count, subscription rate, six-algorithm comparison and current held-out metrics. Model 2 values load from its saved comparison CSV and data; the dashboard displays 423 records, 27 source columns, eight algorithms, Lasso, holdout R² 0.4807 and RMSE 1.0579. Both layers are visually separated, with objectives, architecture and shortcuts.

## Model 1 protection and retained behavior

The existing Model 1 source files, selected Random Forest artifact, feature ordering, preprocessing, metrics, prediction backend and individual/bulk prediction implementations were not modified. Existing Model 1 pages remain registered under the Layer 1 navigation groups. The shared project title/configuration, brand SVG, main dashboard/routing and new integration module were changed to support the requested site-wide integration.

The Model 1 individual predictor was exercised using a valid sample profile and displayed class scores. Bulk input validation and prediction are covered by the existing backend tests; the browser file-upload/download flow was not manually exercised.

## Model 2 integration

The new Layer 2 pages read files from `reports/model2/`, `data/model2/` and `ml/model2/artifacts/`. They show the dataset profile and documented fields, the five EDA charts, preprocessing and leakage controls, eight-model comparison, persisted train/test counts and CV results, holdout metrics, actual diagnostic figures, and a prediction form.

Prediction loads `ml/model2/artifacts/intention_pipeline.joblib` and verifies `model_metadata.json` against the runtime version, feature list and selected Lasso model. It uses the saved 11-feature order and 1–7 input controls. The output is an estimate of stated BI_SCORE; out-of-scale raw regression estimates are flagged without clipping. The standalone `ml/model2/app.py` is not launched by the integrated application and no second server or duplicate `set_page_config` call was added.

Displayed results come from saved project files. Model 2 dashboard values and the Algorithm Laboratory comparison values are read dynamically from CSV/JSON artifacts. Dataset caveats remain visible, including the unresolved 423 versus 321 record discrepancy and the BEH/MUTUAL_FUNDS documentation conflict.

## Layer 3 rule logic

The page offers two separate input forms. Model 1 uses the established `load_model_for_page`, `validate_model_values` and `predict_model_results` API and displays YES/NO plus the Random Forest class-1 score as **uncalibrated**. Model 2 calls the saved Lasso pipeline on an independent 11-item profile and displays BI_SCORE on its documented 1–7 scale. Both results persist while the other form is submitted.

The scenario rule crosses Model 1 YES/NO with illustrative Model 2 bands: `<3`, `3 to <5`, and `≥5`. These are exploration thresholds, not validated behavioral categories. Each of the six combinations has a rule description, plain-language interpretation and next analytical step. Users can independently explore outputs with the interactive controls. The page warns that source datasets and populations are independent, no people are linked or synthesized, the combined scenario is not a validated individual-level prediction, and it is not financial advice.

## Algorithm Laboratory and learning content

The Algorithm Laboratory covers the exact six Model 1 classifiers and all eight Model 2 regressors. Each expander includes a mathematical sketch, purpose, key parameters, advantages/limitations and a result read from the appropriate saved comparison output. The documentation section covers the abstract, problem/objectives, datasets, architecture, methodology/preprocessing, algorithms/evaluation, results, limitations, future scope and references. Viva preparation has ten requested topic groups with implementation-based questions and answers. The integrated Ethical Considerations page addresses imbalance, uncertainty, uncalibrated Model 1 scores, Model 2 sample/holdout size and provenance caveats, independent datasets and non-advice boundaries.

## Files created or modified

- Modified: `main.py` (dashboard content and native grouped routing), `config.py` (project branding/title), `assets/bank_marketing_analytics.svg` (shared logo text).
- Added: `utils/integrated_pages.py` (Model 2 pages, separate-profile forms, rules, laboratory, documentation, viva and integrated ethics content).
- Added: `reports/website_integration_report.md` (this report).
- No dependency file, Model 1 model/pipeline/training code, or Model 2 training artifact was changed for this integration.

## Quality assurance results

- Python compilation: `main.py`, `config.py` and `utils/integrated_pages.py` compiled successfully.
- Main dashboard `AppTest`: no exception; all 21 page names are unique; expected Model 1/2 metrics displayed.
- New page renderers: 12/12 passed isolated `AppTest` runs with no app exceptions.
- Existing Layer 1 analytical pages: 6/6 page-load `AppTest` runs passed. Customer prediction page also passed a valid submitted profile and displayed score values. Bulk page loaded without errors.
- Model 2 prediction form: submitted 11 defaults and displayed **4.44 / 7**, with no exception.
- Layer 3 form test: both independent profiles submitted without exception; displayed Model 1 `NO` and Model 2 `4.44 / 7` together. All six response/band combinations were exercised through the rule function.
- Model 2-specific unittest suite: **6 passed**.
- Existing project unittest suite: **15 passed**, including individual prediction and bulk prediction backend cases.
- Streamlit server: `streamlit run main.py --server.headless true --server.port 8502` started successfully and returned HTTP 200 at localhost; process was then stopped.
- Navigation has 21 unique routes; no duplicate page titles were found. Model 2 figure assets loaded through the tested EDA/evaluation pages. Shared CSS retains a mobile breakpoint at 760px; no real-device/browser viewport test was run.

AppTest emits the standard missing-ScriptRunContext warning in headless mode. No application exceptions were present in the successful checks.

## Remaining limits

- Browser-level interaction, visual inspection at multiple viewport sizes, and the Model 1 bulk file upload/download flow were not exercised. Existing backend bulk prediction tests passed.
- Layer 3 thresholds are illustrative and not empirically validated. Independent datasets do not support a shared-person or customer-level integrated claim.
- Model 2's small sample and source documentation discrepancies remain research limitations; this integration does not resolve them.

## Run command

From `BankMarketingPredictionSystem/`:

```powershell
streamlit run main.py
```
