# Deployment blocker assessment

**Project:** Banking & Investment Intelligence System  
**Assessment date:** 2026-11-29  
**Target:** Streamlit Community Cloud  
**Scope:** Static deployment review and safe local Streamlit AppTest checks. No model, dataset, prediction logic, evaluation artifact, or dependency installation was changed. No GitHub push or deployment was performed.

## Executive decision

- **A. Can this project be uploaded to GitHub now? — YES, with one pre-upload precaution.** The app sources and required artifacts are present, and no single project file exceeds GitHub's 100 MB hard limit. Exclude `.venv.py315-blocked/`: it contains 14,696 files totaling about 0.52 GB and is not matched by the current `.gitignore`. The ordinary `.venv/` is ignored. This extra environment is not needed by Streamlit Cloud. The project directory does not currently have a Git repository (`git status` reports “not a git repository”), so a repository must be created/selected before using Git push workflows.
- **B. Can Streamlit Cloud deployment be attempted? — YES after the project is available in GitHub.** There is no confirmed application-code blocker in the inspected project. Deployment itself and Linux clean-environment startup have not been performed, so success is not guaranteed. Select Python 3.13 in Cloud settings to match the tested project environment.
- **C. Exact app errors that must be fixed first — NONE CONFIRMED.** No missing required app files, Python imports, model/data artifacts, API secrets, or Linux-incompatible absolute paths were found. The previous Windows Smart App Control block concerns the local Windows Python extension and does not establish a Streamlit Cloud Linux block.
- **D. Warnings that can safely be handled after a successful deployment —** confirm the first Cloud build and all prediction flows; improve Python version reproducibility; exclude the local blocked virtual environment before GitHub upload; review existing mojibake-looking UI strings and the model/documentation caveats already described in the pre-deployment audit. The environment exclusion should happen **before** uploading, not after.

## Findings by requested area

| Area | Status | Assessment |
|---|---|---|
| Python dependencies | **PASSED** | Root `requirements.txt` exists and pins `altair==6.3.0`, `joblib==1.6.0`, `matplotlib==3.11.2`, `numpy==2.5.5`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `scipy==1.18.1`, and `streamlit==1.67.0`. All direct third-party imports used by the app are represented. These imports are present in the existing Python 3.13.17 `.venv`. `requirements-dev.txt` only adds optional pytest and is not required to run the app. A dependency resolution/install on Cloud Linux was **NOT TESTED**. |
| Runtime version | **WARNING** | Python 3.13.17 is the project's exercised runtime and is the recommended Cloud selection. Streamlit Cloud permits choosing the Python version when creating an app; select 3.13. The repo does not otherwise pin the interpreter version. |
| Model 1 files and metadata | **PASSED** | `ml/saved_models/duplicate_safe_v2/selected_model.joblib` (about 18.1 MB), `reports/model_training/duplicate_safe_v2/training_configuration.json`, and `reports/splitting/duplicate_safe_v2/manifest.json` all exist. Model 1 loader paths are constructed from `Path(__file__).resolve()` and project-relative components. |
| Model 2 files and metadata | **PASSED** | `ml/model2/artifacts/intention_pipeline.joblib`, `ml/model2/artifacts/model_metadata.json`, and both Model 2 datasets (`data/model2/raw/CODED_DATA(paper).csv`, `data/model2/model2_ready.csv`) exist. The project pages loaded/rendered in local AppTest. |
| Model 1 datasets and reports | **PASSED** | The primary raw dataset, processed data, split data, and current v2 model training/evaluation/splitting report directories are present. |
| Absolute Windows paths | **PASSED** | No absolute Windows filesystem paths were found in app source/config/page files. App paths use project-relative paths derived from `__file__`. Search matches were external HTTPS citations, not filesystem references. |
| Files referenced by `main.py` and pages | **PASSED** | The listed CSV, JSON, SVG, image, model, and metadata inputs used by the application were found in the project. The `database/` folder contains only `.gitkeep` and is not required by the app. |
| GitHub file-size limits | **PASSED WITH WARNING** | Largest non-virtual-environment project artifact observed is about 21.83 MB; no project file is at least 25 MB or 100 MB. GitHub documents a 100 MB enforced single-object limit; these artifacts are below it. The extra `.venv.py315-blocked/` directory is not ignored and adds roughly 0.52 GB/14,696 files if someone stages the whole project. Exclude it before upload. GitHub warns on large repository objects and recommends Git LFS for large files; LFS is not required by the measured per-file size here. |
| API keys and secrets | **PASSED** | Application source has no API-key or external-service credential requirement. No `st.secrets`, environment-key lookup, or provider API call is used by the running app. `.streamlit/secrets.toml` is absent and ignored by `.gitignore`; no secrets are needed for this app. |
| Streamlit Community Cloud structure/config | **PASSED** | `main.py` is at the repository root, root `requirements.txt` is present, and `.streamlit/config.toml` is in the documented location. No `packages.txt` is required by the inspected imports. Cloud requires source to be available in GitHub and initializes from the repository root. |
| Windows Smart App Control error | **PASSED for Cloud relevance** | The prior Code Integrity event blocked SciPy's Windows `cp315` extension under Smart App Control. This is a Windows host policy finding; Streamlit Community Cloud uses Linux. It does not itself predict a Cloud failure. Cloud Linux startup remains **NOT TESTED**. |
| Layer 1 initialization | **PASSED locally** | The Model 1 pages rendered in AppTest and the saved model/data/metadata paths exist. Earlier safe prediction form checks passed. |
| Layer 2 initialization | **PASSED locally** | Model 2 pages rendered in AppTest and its saved pipeline plus metadata exist. Earlier questionnaire interaction check passed. |
| Layer 3 initialization | **PASSED locally** | Cross-Layer Decision Support rendered in AppTest; rules are implemented in the app and do not require an additional model artifact. |
| Registered pages | **PASSED locally** | All 18 registered pages rendered without exceptions in the earlier audit. In this assessment, 17 pages passed in the short-timeout script; the dashboard hit AppTest's default 3-second test timeout. A separate dashboard run with a 30-second timeout completed with no exception. This is a test-harness timeout, not an observed app exception. |
| Clean environment from committed files | **NOT TESTED** | There is no `.git` repository in this project folder, so the committed file set cannot be inspected. No clean Linux environment was created and no dependency installation was attempted. A successful local Windows `.venv` run is not a substitute for the Cloud build. |
| Live Cloud deployment | **NOT TESTED** | No repository was pushed, and no Cloud deployment was attempted, per instruction. |

## Upload/deploy cautions

1. Before using `git add .` or uploading the full folder, exclude `.venv.py315-blocked/`. It is a local, failed Python 3.15 environment, is unnecessary for Cloud, and is currently not covered by the `.gitignore` rule that excludes `.venv/`. I left `.gitignore` unchanged because this is upload hygiene, not a confirmed application deployment blocker, and the instruction was to fix only confirmed blockers.
2. Choose Python 3.13 for the Cloud app to match the tested `.venv` and the serialized model's scikit-learn version. The app has no separate `runtime.txt`; choose the version in Streamlit's app setup/advanced settings.
3. Once uploaded, inspect Cloud build logs and test Dashboard, individual predictions for both models, bulk CSV prediction, and Cross-Layer Decision Support. Those Cloud-specific checks remain unverified.
4. Existing quality warnings are not launch-blocking errors: UI strings include some mojibake-looking characters; Model 1 has a moderate precision/F1 tradeoff and an MLP convergence warning; Model 2 is stated intention (not actual behavior) with documentation/sample-count discrepancies. They should be clearly described for college evaluation and addressed before consequential use.

## Evidence and external references

- Local page and interaction evidence: `reports/pre_deployment_audit/evidence/streamlit_apptest_pages.log`, `streamlit_interactions.log`, `bulk_ui_test.log`.
- Dependency inventory: root `requirements.txt`; environment: `.venv/pyvenv.cfg` (Python 3.13.17).
- GitHub limits: [GitHub repository limits](https://docs.github.com/en/repositories/creating-and-managing-repositories/repository-limits).
- Community Cloud dependencies and Linux environment: [Streamlit Community Cloud app dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).
- Cloud file layout and required local files: [Streamlit Community Cloud file organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization).
- Python version selection: [Upgrade/configure Python for Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python).
