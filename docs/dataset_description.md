# Bank Marketing Dataset Description

## Scope and status

This document describes the supplied CSV and its fields. The counts below come
from a preliminary CSV-based inspection, not from the later Pandas-based
statistical analysis. No preprocessing, visualizations, or machine-learning
models have been performed.

## A. Project problem statement

The project aims to predict whether a customer will subscribe to the bank's
term deposit offer (`y`) as part of a marketing campaign. A useful prospective
prediction must use information available before or when deciding to make the
marketing call. Information that only becomes available after the call, such
as its duration, must not be used as a predictor.

## B. Dataset source and overview

- **File:** `data/raw/01_original_dataset.csv`
- **Records:** 41,188
- **Attributes:** 21
- **Target attribute:** `y`

The project materials identify the supplied CSV as the dataset used here, but
do not document its original publisher or a source URL. No URL is assumed in
this description. The file was not modified during inspection; its SHA-256
checksum was identical before and after the inspection.

## C. Target variable and prediction type

`y` records whether the customer subscribed to the term deposit:

- `no` = 0 (did not subscribe)
- `yes` = 1 (subscribed)

The project treats this as a **binary classification** problem with two
possible outcomes. The raw CSV stores the labels as `no` and `yes`; the mapping
above describes their meaning and does not change the original data.

## D. Recorded `unknown` categories

In categorical fields, `unknown` is a recorded category in the CSV. It is not
automatically an empty or missing value, and this inspection does not assume
why the information is unknown. Preserve this category during initial
analysis rather than silently converting it to missing data. The inspection
found literal `unknown` values in `job` (330), `marital` (80), `education`
(1,731), `default` (8,597), `housing` (990), and `loan` (990).

## E. Special handling of `pdays`

`pdays` records the number of days since the customer was contacted in an
earlier campaign. The value `999` indicates that the customer was not
previously contacted in that earlier campaign. Although the CSV stores this
field numerically, `999` is a special code, not an ordinary elapsed number of
days. It must not be interpreted as meaning that 999 days passed. The
inspection found `pdays = 999` in 39,673 records. The original values remain
unchanged.

## F. Data leakage: `duration`

`duration` is the duration of the current marketing contact, recorded in
seconds. It can be useful for describing a completed call, but its final value
is only known after the call has taken place. Using it to predict subscription
before the call would give the model information from the future and cause
data leakage. Therefore, exclude `duration` from a prospective prediction
model, while retaining it in the original dataset and in this documentation.

## G. Class imbalance

The inspected target distribution is:

| `y` value | Records | Share |
|---|---:|---:|
| `no` | 36,548 | 88.73% |
| `yes` | 4,640 | 11.27% |

The classes are imbalanced: there are many more `no` outcomes than `yes`
outcomes. Accuracy alone can therefore be misleading; a model may appear
accurate by often predicting the more common class while failing to identify
subscribers. Later model evaluation should also consider how well each class
is identified. No model metrics have been calculated in this documentation
phase.

## H. Initial dataset quality

The preliminary CSV inspection found:

- **Empty cells:** 0.
- **Missing-width fields:** 0.
- **Duplicate records beyond the first occurrence:** 12, across 12 repeated
  row groups.

These are inspection counts, not results from statistical analysis. The
inspection also counted `unknown` as a recorded category, as described above.
Detailed counts and sample rows are available in
[`reports/dataset_analysis/dataset_inspection.md`](../reports/dataset_analysis/dataset_inspection.md),
with per-column counts in
[`reports/dataset_analysis/column_summary.csv`](../reports/dataset_analysis/column_summary.csv)
and the target distribution in
[`reports/dataset_analysis/target_distribution.csv`](../reports/dataset_analysis/target_distribution.csv).

## Dataset attributes

The data types below describe the values stored in the CSV. “Numerical” and
“categorical” describe how each field represents information; a numeric code
such as `pdays = 999` can still have a special meaning rather than an ordinary
numeric one.

### 1. `age`

- **Represents:** Customer age in years.
- **Data type:** Integer.
- **Kind:** Numerical.
- **Prediction relevance:** Age may help describe differences in subscription
  behavior across customer age groups.

### 2. `job`

- **Represents:** The customer's occupation or job category.
- **Data type:** Text label.
- **Kind:** Categorical (nominal).
- **Prediction relevance:** Occupation may be associated with customer
  circumstances and response to the offer.

### 3. `marital`

- **Represents:** The customer's marital status.
- **Data type:** Text label.
- **Kind:** Categorical (nominal).
- **Prediction relevance:** Marital status provides a customer characteristic
  that may relate to subscription behavior.

### 4. `education`

- **Represents:** The customer's education category.
- **Data type:** Text label.
- **Kind:** Categorical.
- **Prediction relevance:** Education category may help describe differences
  in responses among customers.

### 5. `default`

- **Represents:** Whether the customer has credit in default; recorded
  categories include `yes`, `no`, and `unknown`.
- **Data type:** Text label.
- **Kind:** Categorical.
- **Prediction relevance:** This customer credit-status category may be
  associated with the decision to subscribe.

### 6. `housing`

- **Represents:** Whether the customer has a housing loan; recorded
  categories include `yes`, `no`, and `unknown`.
- **Data type:** Text label.
- **Kind:** Categorical.
- **Prediction relevance:** Housing-loan status provides financial context
  that may relate to a customer's response.

### 7. `loan`

- **Represents:** Whether the customer has a personal loan; recorded
  categories include `yes`, `no`, and `unknown`.
- **Data type:** Text label.
- **Kind:** Categorical.
- **Prediction relevance:** Personal-loan status provides additional financial
  context for the prediction.

### 8. `contact`

- **Represents:** The communication type used to contact the customer, such
  as cellular or telephone.
- **Data type:** Text label.
- **Kind:** Categorical (nominal).
- **Prediction relevance:** The contact method may be associated with whether
  the offer reaches or engages the customer.

### 9. `month`

- **Represents:** The month of the current campaign contact.
- **Data type:** Text label.
- **Kind:** Categorical (calendar category, not a measured number).
- **Prediction relevance:** Campaign timing may be associated with customer
  response.

### 10. `day_of_week`

- **Represents:** The weekday of the current campaign contact.
- **Data type:** Text label.
- **Kind:** Categorical (calendar category).
- **Prediction relevance:** The day of contact may relate to the likelihood of
  a response.

### 11. `duration`

- **Represents:** Duration of the current contact, in seconds.
- **Data type:** Integer.
- **Kind:** Numerical.
- **Prediction relevance:** It describes the completed contact, but its value
  is only known after the call. Exclude it from prospective prediction to
  prevent data leakage; keep it in the original dataset.

### 12. `campaign`

- **Represents:** Number of contacts made for this customer during the current
  campaign, including the current contact.
- **Data type:** Integer count.
- **Kind:** Numerical.
- **Prediction relevance:** It describes the campaign contact history
  available up to the current contact and may relate to customer response.

### 13. `pdays`

- **Represents:** Days since the customer was contacted in an earlier
  campaign; `999` means the customer was not previously contacted.
- **Data type:** Integer-coded field with a special sentinel value.
- **Kind:** Numerical field with a non-ordinary code; interpret `999`
  separately, not as 999 elapsed days.
- **Prediction relevance:** It distinguishes prior campaign contact history,
  which may relate to the customer's response.

### 14. `previous`

- **Represents:** Number of contacts made for this customer before the current
  campaign.
- **Data type:** Integer count.
- **Kind:** Numerical.
- **Prediction relevance:** It summarizes prior campaign contact history.

### 15. `poutcome`

- **Represents:** Outcome of the previous marketing campaign for the
  customer, such as success, failure, or no previous outcome (`nonexistent`).
- **Data type:** Text label.
- **Kind:** Categorical (nominal).
- **Prediction relevance:** A previous campaign outcome may provide useful
  context about the customer's response.

### 16. `emp.var.rate`

- **Represents:** Employment variation rate, recorded as a quarterly
  economic indicator.
- **Data type:** Decimal number.
- **Kind:** Numerical.
- **Prediction relevance:** It provides economic context that may coincide
  with differences in campaign response.

### 17. `cons.price.idx`

- **Represents:** Consumer price index, recorded as a monthly economic
  indicator.
- **Data type:** Decimal number.
- **Kind:** Numerical.
- **Prediction relevance:** It represents economic conditions at the time of
  the campaign.

### 18. `cons.conf.idx`

- **Represents:** Consumer confidence index, recorded as a monthly economic
  indicator.
- **Data type:** Decimal number.
- **Kind:** Numerical.
- **Prediction relevance:** It provides information about the broader
  economic context during the campaign.

### 19. `euribor3m`

- **Represents:** The 3-month Euribor rate, recorded as a daily economic
  indicator.
- **Data type:** Decimal number.
- **Kind:** Numerical.
- **Prediction relevance:** It captures an economic condition that may vary
  over the campaign period.

### 20. `nr.employed`

- **Represents:** The number of employees, recorded as a quarterly economic
  indicator.
- **Data type:** Decimal number.
- **Kind:** Numerical.
- **Prediction relevance:** It provides broader employment context for the
  period when the campaign took place.

### 21. `y`

- **Represents:** Whether the customer subscribed to the term deposit.
- **Data type:** Text label (`no` or `yes`).
- **Kind:** Categorical, binary target; mapped as `no = 0` and `yes = 1` for
  the problem definition.
- **Prediction relevance:** This is the outcome the project aims to predict,
  not a predictor input.
