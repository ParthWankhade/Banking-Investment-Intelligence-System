# Pre-deployment audit summary

Audit date: 2026-11-29 (local machine time, Asia/Kolkata)  
Project: Banking & Investment Intelligence System (`BankMarketingPredictionSystem`)  
Scope: read-only review and safe local application tests. No app logic, data, models, metrics, security policy, or deployment configuration was changed.

## Decision

**Not ready for external/public deployment.** The application is available locally (HTTP 200) and 18/18 registered Streamlit pages rendered under AppTest. Recommend a controlled local academic demonstration only while addressing the runtime block and review items in the checklist. AppTest is not browser visual/responsive testing.

## Windows Application Control finding

Code Integrity Operational event 3077 at 2026-11-29 13:55:15 local time (record 345962) identifies the blocked file as `C:\Users\parth\AppData\Local\Python\pythoncore-3.15-64\Lib\site-packages\scipy\special\_special_ufuncs.cp315-win_amd64.pyd`, loaded by `...\Python\bin\streamlit.exe`. It reports requested signing level 2, validated level 1, status `0xc0e90002`, and policy name `VerifiedAndReputableDesktop`, GUID `{0283ac0f-fff1-49ae-ada1-8a933130cad6}`. Event 3033 for the same path corroborates the signing-level failure. Microsoft documents this inbox policy as Smart App Control enforcement. AppLocker EXE/DLL log had policy-applied information events (8001), not this block. This is not evidence of Defender antivirus quarantine. `CiTool -lp` was attempted read-only but access was denied, so broader policy enumeration was unavailable; the event itself is decisive for SAC on this block. A virtual environment isolates packages but does not exempt native extensions from host Code Integrity policy; another venv on the same machine can be blocked too.

## Runtime and dependencies

The failing user runtime is Python 3.15.0 with SciPy 1.18.1 and a CPython 3.15 extension (`cp315`). The extension was blocked by Windows policy; the event does not show a Python/SciPy ABI incompatibility. SciPy 1.18.1 and scikit-learn 1.9.1 publish Python 3.15 wheel artifacts, so Python 3.15 can be viable when the exact interpreter/build, wheels and host policy are compatible. The project’s own existing `.venv` is Python 3.13.17 with NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, Streamlit 1.67.0, Altair 6.3.0, joblib 1.6.0 and matplotlib 3.11.2; it is the tested project runtime. Its saved Model 1 pipeline metadata requires scikit-learn 1.9.1. Recommend Python 3.13.17 with the repository’s pinned versions as the stable deployment baseline for this project because that exact environment has been exercised. A venv alone is not a policy workaround. Keep the project’s pinned versions together; use an approved runtime and package provenance accepted by the device’s Code Integrity policy. If Python 3.13 native modules are blocked too, ask the administrator/security owner for an approved build/runtime rather than changing policy.

## Test and model results

41 tests/checks passed (23 project unittest tests, 11 Model 2 tests, 7 pytest-style checks run directly without pytest); 18 pages rendered. `pytest` CLI itself was unavailable. Interactive safe form and synthetic bulk upload checks passed. Artifact/data inspection validated 106 manifest files with zero mismatches and 33 saved chart files (28 PNGs and 5 SVGs); inventory also lists 8 dynamic UI chart types. The manifest is a pre-existing baseline and does not cover all ignored temporary/cache outputs.

Model 1 (41,188 rows; 11.27% positive): selected Random Forest; 5-fold group-aware CV F1 0.4941 (SD 0.0112); held-out accuracy 0.8589, precision 0.4143, recall 0.6113, F1 0.4939, ROC AUC 0.8047, average precision 0.4725. Confusion matrix TN 10,847; FP 1,336; FN 601; TP 945. Review operating threshold, costs, calibration and fairness before operational decisions. The model score was not validated as calibrated probability. Six candidate models include an MLP with 16 convergence warnings at iteration limit.

Model 2: Lasso on 11 questionnaire features, train 338/test 85; RMSE 1.0579 and R² 0.4807; CV RMSE 1.0498 (SD 0.0721). Target is stated investment intention on a 1–7 response scale, not actual investment behavior or probability. Source documentation discrepancy: supplied data has 423 records while linked article reports 321, and BEH duplicates MUTUAL_FUNDS across every row despite the dataset description calling BEH reverse coded. Exact RP/RA item wording and response anchors were not verified; do not invent these in a user-facing interpretation.

Layer 3 is a rule-based combination of two separate models/populations, not a third trained model and not linked-person evidence. Tested thresholds: `<3` lower, `3–<5` middle, `>=5` higher. Treat output as illustrative, not a validated combined outcome.

## Recommendation

1. Keep Windows protection enabled. Ask the device administrator/security owner to review the event 3077 and approved Python/SciPy package provenance. Do not disable or modify policy.
2. Use Python 3.13.17 and the repository’s pinned dependencies as the deployment baseline after confirming the target machine accepts the native modules. Python 3.15 package compatibility is not the cause shown in this event; policy acceptance is. If blocked, use an administrator-approved, signed/recognized deployment build/runtime. A new venv by itself will not resolve host policy enforcement.
3. Before release, complete browser layout/responsiveness, clean deployment, fairness/calibration/external validity, model threshold, MLP convergence, source-data discrepancy, and user-visible encoding review.

## Evidence and citations

Detailed inventories and captured test logs are adjacent to this file. Microsoft references: [Inbox App Control policies](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/inbox-appcontrol-policies), [event ID explanations](https://learn.microsoft.com/en-us/windows/security/application-security/application-control/app-control-for-business/operations/event-id-explanations), [Smart App Control overview](https://learn.microsoft.com/en-us/windows/apps/develop/smart-app-control/overview). Package release evidence: [SciPy 1.18.1](https://pypi.org/project/scipy/1.18.1/), [scikit-learn 1.9.1](https://pypi.org/project/scikit-learn/1.9.1/). Research context: [Mendeley dataset](https://data.mendeley.com/datasets/5mwtm4d25g/1), [linked article](https://www.researchgate.net/publication/361556703_Do_Emotions_Desires_and_Habits_influence_mutual_fund_investing_A_study_using_the_Model_of_Goal-Directed_Behavior).
