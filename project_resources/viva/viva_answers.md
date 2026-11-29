# Viva answer notes

1. Layer 1 classifies bank campaign subscription response; Layer 2 estimates a two-item self-reported intention score from an independent survey; Layer 3 applies transparent rules to illustrative combinations of separate outputs.
2. Layer 3 has no fitted estimator or training data. Its fixed conditions make it rule-based decision support, not a trained model.
3. Model 1 has 41,188 source records and a 20-input pipeline. Model 2 has 423 rows, 27 original columns and 11 selected predictors.
4. The datasets represent independent populations and contain no linked records. The app does not merge people or establish a shared individual outcome.
5. It is an estimated self-reported one-year intention score on a 1–7 scale. It does not represent actual investment, guarantee future behavior, or provide financial advice.
6. BI1 and BI2 are used to calculate BI_SCORE. Feeding them back as predictors would directly leak the target.
7. The full preprocessing pipeline is fitted separately on each fold's training rows, so transformations do not use that fold's validation rows.
8. Ridge uses an L2 squared-coefficient penalty and shrinks coefficient magnitudes. Lasso uses L1 absolute-value penalty and can set coefficients to zero.
9. Random Forest averages randomized bootstrap trees built independently; Gradient Boosting adds trees sequentially to address remaining loss.
10. `predict_proba` provides model scores, but calibration requires a separate empirical assessment; that is not established by saved evaluation.
11. MAE is mean absolute residual; MSE is mean squared residual; RMSE is its square root in target units; R² compares residual sum of squares with variation around the target mean.
12. Accuracy can be dominated by the majority class. Precision, recall and F1 expose positive-class detection and its false-positive tradeoff.
13. Tuning on test data makes final evaluation optimistic and compromises the holdout's independent role.
14. The experiment selected by the prespecified lowest mean training-CV RMSE. Holdout metrics evaluate models; choosing by holdout MAE would change selection after seeing test results.
15. A small holdout's metrics may vary with sampled records. Repeated/external evaluation and uncertainty intervals would improve understanding while preserving a final untouched test.
16. The data record reports 423 rows while the linked paper reports a 321-person sample; their relationship is unknown. The record calls BEH reverse-coded, but BEH equals MUTUAL_FUNDS row-for-row in this CSV. Several category mappings are also unavailable.
17. The app partitions scores as `<3`, `3 to <5`, and `>=5`. These are illustrative exploration bands, not validated behavior cutoffs.
18. The models use independent data and populations; a combined result is only a scenario, not a validated prediction about one customer. It should not drive personal financial decisions.
19. Resolve provenance/codebook questions, validate on larger representative independent data, assess subgroup performance and calibration where relevant, and establish governance before consequential use.
20. From the project root run `streamlit run main.py`; the site loads saved models. Run the two unittest commands in `documentation/methodology.md`. Do not execute training scripts unless intentionally regenerating an experiment.
