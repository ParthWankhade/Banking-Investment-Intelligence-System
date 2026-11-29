# Project Resources Migration Report

**Date:** 27 November 2026  
**Project:** `BankMarketingPredictionSystem`

## Summary

Removed the **PROJECT LEARNING & DOCUMENTATION** group and its three pages from the existing Streamlit navigation. Their implementation-derived explanations and viva material are now available as Markdown files under `project_resources/`. The existing app remains `main.py`; no new application was created. The Model 1 and Model 2 prediction workflows, Layer 3 rules, and the dashboard overview remain in place.

## Website entries removed

Removed the sidebar group and page registrations:

- **Algorithm Laboratory**
- **Project Documentation**
- **Viva Preparation**

Also removed their `main.py` imports and the now-unused page render functions/data from `utils/integrated_pages.py`. No dashboard shortcut pointed to those pages. Search of `main.py`, `pages/`, `utils/`, `tests/`, `README.md`, and `.streamlit/` found no remaining reference to those page names or their removed renderer functions. The project-wide educational text has been preserved in the new resources directory. The **Ethical Considerations** page remains as a distinct responsible-use feature; it is not part of the removed navigation group. Essential dashboard objectives, architecture, and independent-dataset limitation remain visible.

The native navigation now registers 18 pages (21 before migration), with unique names. The three removed page names do not appear among the current registered pages. Scenario exploration is still embedded in the Layer 3 decision support page.

## Content preserved in `project_resources/`

| Resource | Preserved material |
|---|---|
| `project_resources/README.md` | Folder map, scope and run entry point |
| `project_resources/documentation/project_overview.md` | System purpose, three-layer distinction, verified scale/results and limitations |
| `project_resources/documentation/system_architecture.md` | Existing application structure, artifact locations, data flow and run command |
| `project_resources/documentation/model1_documentation.md` | Model 1 task, current artifact, schema, methodology, result summary and limits |
| `project_resources/documentation/model2_documentation.md` | Model 2 data, target, features, leakage controls, CV/tuning, metrics and source caveats |
| `project_resources/documentation/layer3_documentation.md` | Rule table, illustrative bands, independent-population warning and non-advice limit |
| `project_resources/documentation/methodology.md` | Validation design, preprocessing, evaluation definitions and exact commands |
| `project_resources/learning/algorithms_explained.md` | Mathematical/core explanations, project purpose and limitations for all 14 algorithms |
| `project_resources/learning/preprocessing_explained.md` | Model-specific preprocessing and leakage concepts |
| `project_resources/learning/evaluation_metrics.md` | Classification and regression metric definitions with correct interpretation |
| `project_resources/viva/viva_questions.md` | 20 implementation-grounded questions |
| `project_resources/viva/viva_answers.md` | Matching answer notes, including uncertainty and responsible-use limitations |

The original source reports and implementation evidence remain in their original `reports/` locations; they were not deleted. The new resource files are a curated, offline reference copy, not a replacement for executable source or authoritative saved metrics.

## Files changed

- `main.py`: removed the three learning-page imports and the `PROJECT LEARNING & DOCUMENTATION` navigation group.
- `utils/integrated_pages.py`: removed the now-unreachable algorithm lab, project documentation, and viva renderer code after preserving its substance in Markdown.
- Added the 12 files listed above under `project_resources/`.
- Added this migration report.

No model training code or parameters, saved model/pipeline, dataset, preprocessing implementation, evaluation results, Layer 3 rules, customer prediction, bulk prediction, or dashboard metrics were changed.

## Files intentionally preserved

The existing Model 1 and Model 2 implementation and result files remain in place, including `reports/model1_verification.md`, `reports/model2/final_audit_report.md`, `reports/model2/model2_implementation_report.md`, `reports/website_integration_report.md`, `README.md`, and `docs/dataset_description.md`. Model 1 training/prediction code, data and artifacts; Model 2 training source, artifact and results; Layer 3 rules; all other website page files; and dependencies were not modified.

## Verification

| Check | Result |
|---|---|
| Main app imports/compilation | PASS — `compileall` completed successfully after removing imports and renderer definitions. |
| Removed routes | PASS — app registration checked after migration; 18 routes remain, uniquely named, with none of the three removed route names. |
| Broken educational page references | PASS — source search found no references to removed page names/renderers in the app, page modules, utilities, tests, README, or Streamlit config. |
| Remaining application startup | PASS — existing `streamlit run main.py` server started from the project root and returned HTTP 200. |
| Remaining page renderers | PASS ? Streamlit AppTest exercised eight Model 1 page modules, seven Model 2 renderers, Layer 3, integrated Ethics, and the legacy `pages/9_Ethical_Considerations.py` module; no exceptions. Dashboard AppTest also passed. |
| Existing tests | PASS — Model 2 suite: 11 tests; project unittest suite: 22 tests. |
| Resource preservation | PASS — expected documentation, learning and viva Markdown files exist under `project_resources/`; concepts from the removed UI content are represented there. |
| Model 1 protected hash comparison | PASS — 22/22 tracked protected files match the pre-change SHA-256 baseline. |

The tested page renderers had no exceptions and the route registry was separately confirmed to contain 18 unique entries. The server check validates startup/HTTP response, not browser-based navigation or visual rendering at multiple viewport sizes. Browser automation is not installed. The previously identified limitation on actual bulk-upload/download UI interaction remains; the backend tests still exercise the CSV prediction path.

### Protected Model 1 hash scope

Hash comparison covered the original and preprocessed dataset; training and evaluation source; prediction service; selected and historical saved model artifacts; v2 metrics, predictions, hyperparameters, comparison report; Model 1 verification report; and saved-model placeholder. All paths existed and all hashes matched before and after this migration.

## Commands

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py
.\.venv\Scripts\python.exe -m unittest discover -s ml\model2\tests -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Remaining limitations

- No real-browser navigation/visual sweep was available; this migration was checked with Streamlit AppTest registration/startup and project tests.
- Pytest is not installed in the project's inspected environment; the existing unittest suites were used.
- Existing scientific limitations remain: Model 2 sample provenance/codebook discrepancies, an 85-row holdout, independent Model 1/Model 2 populations, and illustrative unvalidated Layer 3 bands.
