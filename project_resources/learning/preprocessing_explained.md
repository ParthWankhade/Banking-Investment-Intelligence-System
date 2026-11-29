# Preprocessing concepts in this project

## Model 1

The current v2 model uses a saved `ColumnTransformer`/classification pipeline with numeric and categorical handling. It enforces the model's ordered 20-feature input contract. The inference service performs the same `pdays` normalization/derived `previously_contacted` handling as training and rejects missing/invalid input rather than silently substituting a profile. Categorical encoding is configured to handle unseen values as documented in the pipeline. Refer to the saved v2 artifact and `reports/model1_verification.md` for exact details.

## Model 2

All selected Model 2 predictors are documented ordinal 1–7 survey response scales. The candidate Pipeline applies median imputation followed by standardization before the estimator. GridSearchCV receives the complete Pipeline, so each fold fits imputation and scaling from that fold's training rows, avoiding preprocessing leakage. Integrated prediction forms require values in the documented scale; the saved pipeline's imputer handles missing cells if called through its lower-level DataFrame contract.

## General principles

- Build preprocessing from training data, not from the full dataset before splitting.
- Keep feature names and ordering consistent between training and prediction.
- Do not treat coded nominal categories or concatenated code fields as continuous measurements without a valid codebook.
- Do not use target components as predictors; BI1 and BI2 define Model 2's BI_SCORE.
- Preserve raw source datasets; write derived data separately.
