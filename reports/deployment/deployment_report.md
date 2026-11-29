# Section H: Deployment, Reliability, and Ethical Considerations

## Selected model

The application uses the existing `ml/saved_models/svm_model.joblib` pipeline.
It was selected from the completed Section G comparison because Linear SVM had
the highest held-out test F1-score (0.448564), recall (0.617098), and ROC-AUC
(0.781769) among the four evaluated models. Its training-set 5-fold
cross-validation F1-score was 0.454044. These figures are the existing reported
results; this deployment work did not retrain, tune, or reevaluate a model.

The model is a fitted scikit-learn pipeline, so its saved preprocessing and
classifier are used together. The application calls `predict()` for the class.
LinearSVC does not provide `predict_proba`; its decision score is not shown as a
probability or confidence percentage.

## Required inputs

The individual form and bulk CSV require the following 19 raw input fields:

- Numeric: `age`, `campaign`, `pdays`, `previous`, `emp.var.rate`,
  `cons.price.idx`, `cons.conf.idx`, `euribor3m`, `nr.employed`.
- Categorical: `job`, `marital`, `education`, `default`, `housing`, `loan`,
  `contact`, `month`, `day_of_week`, `poutcome`.

The required category values are read from the categories fitted into the saved
pipeline. The literal `unknown` is retained wherever the fitted category list
supports it. Blank required values, non-finite numeric values, invalid numeric
ranges, and unsupported categories are rejected before prediction.

The pipeline also expects `previously_contacted`, which the application derives
from `pdays` using the training contract:

- `pdays=999` is changed to `pdays=0`, with `previously_contacted=0`.
- Any other accepted `pdays` value keeps its value, with
  `previously_contacted=1`.

Neither `duration` nor target `y` is a model input. They are not requested in
the individual form. If present in a bulk CSV, they are preserved in the
downloaded output but excluded from the prediction input.

## Individual prediction

The Customer Prediction page validates the entered values against the saved
pipeline schema and category lists. On explicit form submission, it prepares a
one-row input in the pipeline's original named feature order and calls the
pipeline's `predict()` method. The page displays either “Likely to Subscribe
(yes)” or “Unlikely to Subscribe (no)” and explains that this is an estimate,
not a guarantee. It does not show probabilities or decision scores.

## Bulk prediction

The Bulk Prediction page accepts a UTF-8 CSV with a header row and every
required raw input field. It checks duplicate/blank headers, required columns,
missing cells, numeric values and ranges, and categorical values. Each valid row
is predicted with the same saved pipeline and input preparation used for
individual prediction.

Rows that fail validation are not silently discarded: the output retains each
row, marks it `Invalid`, and adds the row number and validation reason. Valid
rows are marked `Predicted` and receive the predicted class. All original
uploaded columns are retained; extra cells beyond a row's header are also
reported and preserved in a diagnostic output column. The page displays a
preview and yes/no/invalid counts and provides a CSV download. No model is
trained or tuned during prediction.

The model resource is cached by Streamlit rather than reloaded on each page
interaction. Missing, unreadable, or schema-incompatible model artifacts
produce a user-facing error without displaying an internal path. Model loading
and prediction do not write to model or dataset files.

## Privacy and reliability

There is no prediction-history database or persistence feature in this project.
Uploaded data is processed by the active Streamlit process and is not
intentionally persisted by the application. This is not a substitute for
deployment-level access control, transport security, storage controls, or
organizational approval. Use only the minimum data needed and do not upload
unnecessary direct identifiers.

The application has not been deployed to a public server or cloud service.
Operational use would require a separately reviewed hosting environment,
monitoring, access controls, incident handling, and a process for reviewing
model and dependency changes.

## Ethical considerations and limitations

- Predictions are decision-support estimates, not guarantees. A human should
  review consequential business decisions; model output should not be the sole
  basis for eligibility, pricing, or access to services.
- The target classes are imbalanced, with substantially more `no` outcomes than
  `yes` outcomes. Aggregate performance can obscure class-specific errors.
- Historical campaign data can reflect selection effects, past contact
  practices, or other biases. The model has not been established as fair or
  unbiased.
- Performance and input distributions can change over time. Monitor drift and
  relevant error patterns, and periodically reassess the model using a governed
  evaluation design.
- `duration` is known only after a call. Using it for a prospective decision
  would introduce target leakage, so it is excluded from prediction.
- The Section G held-out test set has already been used for final evaluation.
  Do not reuse it for training, tuning, threshold selection, or iterative
  development. Future reassessment needs appropriately governed new evaluation
  data.
- LinearSVC's class decision is not a probability. Do not interpret it as a
  percentage or calibrated confidence.

## Running the application

The project requires Python 3.10 or later and the packages listed in
`requirements.txt` (`streamlit`, `numpy`, `pandas`, `scikit-learn`, `joblib`,
and `matplotlib`). From the project root on Windows:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run main.py
```

The deployment pages use the existing saved SVM pipeline. Do not run training,
Section G evaluation, or threshold selection as part of normal prediction use.
