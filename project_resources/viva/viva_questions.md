# Viva questions

Use `viva_answers.md` for answer notes. Distinguish measured results, implementation choices, and unresolved limitations.

## System and data

1. What problem does each of the three layers address?
2. Why is Layer 3 not a third machine-learning model?
3. How many records and model inputs are used by Model 1 and Model 2?
4. Why can the two models not be interpreted as predictions for the same customer?
5. What does a Model 2 prediction mean, and what does it not mean?

## Method and algorithms

6. Why are BI1 and BI2 excluded from Model 2 predictors?
7. How does putting imputation and scaling inside a pipeline prevent CV leakage?
8. What is the difference between Ridge and Lasso penalties?
9. How does Random Forest differ from Gradient Boosting?
10. Why can a Random Forest class score not be called calibrated without evidence?

## Evaluation and limitations

11. Define MAE, MSE, RMSE and R².
12. Why are precision, recall and F1 useful under class imbalance?
13. Why is the final test set kept out of model tuning?
14. Why does Lasso remain selected if another model has lower holdout MAE?
15. What does a single 85-row holdout leave uncertain?
16. What Model 2 source documentation discrepancies remain unresolved?

## Decision support and responsible use

17. What do the three illustrative score bands mean, and are they validated categories?
18. What are the responsible-use limits of the integrated scenario?
19. What evidence would be needed before operational use?
20. How can the existing website and tests run without retraining?
