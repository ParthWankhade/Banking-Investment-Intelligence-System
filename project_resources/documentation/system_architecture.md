# System architecture

The existing application is launched from `main.py` and uses Streamlit's native grouped navigation. Shared page components, input validation, artifact loading, and caching live under `utils/`. Model 1's source pages remain under `pages/`; Model 2's integrated page renderers and Layer 3 decision support are in `utils/integrated_pages.py`.

```text
Model 1 source data -> saved Model 1 preprocessing/classifier -> campaign response estimate
                                                                    \
                                                                     -> Layer 3 rules -> illustrative interpretation
                                                                    /
Model 2 source data -> saved Model 2 imputer/scaler/Lasso -> intention score estimate
```

The two input datasets are independent; the diagram does not indicate joined rows or same-customer estimates. The rule layer accepts separate profiles and classifies Model 2 scores into `<3`, `3 to <5`, or `>=5` on a 1–7 scale. Those bands are exploratory and not validated behavioral thresholds.

The website loads saved artifacts during prediction. Normal startup does not train either model. Model 1's selected artifact is `ml/saved_models/duplicate_safe_v2/selected_model.joblib`; Model 2's is `ml/model2/artifacts/intention_pipeline.joblib` with its adjacent `model_metadata.json` contract.

## Relevant source locations

- Application/navigation: `main.py`
- Model 1 prediction services: `utils/prediction.py`
- Model 1 customer and bulk pages: `pages/7_Customer_Prediction.py`, `pages/8_Bulk_Prediction.py`
- Model 2 and Layer 3: `utils/integrated_pages.py`
- Model 2 experiment source: `ml/model2/run_model2.py`
- Saved metrics, split indices, tuning outputs and figures: `reports/`

## Run

From the project root, run `streamlit run main.py`. Use the project's documented environment/dependencies. Model training scripts are separate experiment workflows and are not required to launch the website.
