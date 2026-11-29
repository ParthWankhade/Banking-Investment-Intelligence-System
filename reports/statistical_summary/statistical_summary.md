# Statistical Summary

**Scope:** Statistical summaries computed directly from the original CSV using Python built-in modules only. This is not EDA: no visualizations, preprocessing, or ML models were created.

## Method

- Numeric values were parsed safely from the CSV; empty, invalid, or non-finite numeric values are counted as parsing failures and excluded from that column's statistics.
- Standard deviation is the **sample standard deviation** (denominator `n - 1`).
- If a column has tied modes, every tied mode is reported, separated by `|` in the CSV.
- Categorical summaries preserve `unknown` as a valid category.

Measure meanings: **count** is the number of successfully parsed values; **mean** is the arithmetic average; **median** is the middle value; **mode** is the most frequent value; **minimum/maximum** are the endpoints; **range** is maximum minus minimum; **standard deviation** describes spread around the mean.

## Numeric summary

| Column | Count | Mean | Median | Mode(s) | Minimum | Maximum | Range | Sample standard deviation | Parse failures |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `age` | 41,188 | 40.02406040594348 | 38.0 | 31 | 17 | 98 | 81 | 10.421249980934046 | 0 |
| `duration` | 41,188 | 258.2850101971448 | 180.0 | 85, 90 | 0 | 4918 | 4918 | 259.27924883646483 | 0 |
| `campaign` | 41,188 | 2.567592502670681 | 2.0 | 1 | 1 | 56 | 55 | 2.770013542902328 | 0 |
| `pdays` | 41,188 | 962.4754540157328 | 999.0 | 999 | 0 | 999 | 999 | 186.9109073447418 | 0 |
| `previous` | 41,188 | 0.17296299893172767 | 0.0 | 0 | 0 | 7 | 7 | 0.49490107983928966 | 0 |
| `emp.var.rate` | 41,188 | 0.0818855006312518 | 1.1 | 1.4 | -3.4 | 1.4 | 4.8 | 1.5709597405170257 | 0 |
| `cons.price.idx` | 41,188 | 93.57566436826261 | 93.749 | 93.994 | 92.201 | 94.767 | 2.566 | 0.5788400489541262 | 0 |
| `cons.conf.idx` | 41,188 | -40.50260027192386 | -41.8 | -36.4 | -50.8 | -26.9 | 23.9 | 4.628197856174544 | 0 |
| `euribor3m` | 41,188 | 3.621290812858114 | 4.857 | 4.857 | 0.634 | 5.045 | 4.411 | 1.7344474048512668 | 0 |
| `nr.employed` | 41,188 | 5167.0359109449355 | 5191.0 | 5228.1 | 4963.6 | 5228.1 | 264.5 | 72.25152766826106 | 0 |

## Categorical summary

| Column | Total records | Distinct categories | Mode(s) | Mode frequency | Mode percentage |
|---|---:|---:|---|---:|---:|
| `job` | 41,188 | 12 | `admin.` | 10,422 | 25.30% |
| `marital` | 41,188 | 4 | `married` | 24,928 | 60.52% |
| `education` | 41,188 | 8 | `university.degree` | 12,168 | 29.54% |
| `default` | 41,188 | 3 | `no` | 32,588 | 79.12% |
| `housing` | 41,188 | 3 | `yes` | 21,576 | 52.38% |
| `loan` | 41,188 | 3 | `no` | 33,950 | 82.43% |
| `contact` | 41,188 | 2 | `cellular` | 26,144 | 63.47% |
| `month` | 41,188 | 10 | `may` | 13,769 | 33.43% |
| `day_of_week` | 41,188 | 5 | `thu` | 8,623 | 20.94% |
| `poutcome` | 41,188 | 3 | `nonexistent` | 35,563 | 86.34% |
| `y` | 41,188 | 2 | `no` | 36,548 | 88.73% |

## Special observations

### Target distribution (`y`)

| Class | Records | Percentage |
|---|---:|---:|
| `no` | 36,548 | 88.73% |
| `yes` | 4,640 | 11.27% |

The target classes are imbalanced, with many more `no` outcomes than `yes` outcomes. Accuracy alone may be misleading: a predictor that mostly selects the majority class can have a seemingly strong accuracy while still failing to identify many customers who subscribe. Later evaluation should examine performance for both classes; no model has been trained here.

### `pdays = 999`

| Records | Percentage |
|---:|---:|
| 39,673 | 96.32% |

`999` is the dataset code for a customer who was not previously contacted in an earlier campaign. It is included as stored in the numeric summary, but it does not mean that 999 days elapsed.

### Duplicate rows

There are **12 duplicate row occurrences beyond the first copy**, across **12 repeated row groups**. Duplicates were counted from complete row values and were not removed.

### `duration` and prospective prediction

The numeric table includes descriptive statistics for `duration` in seconds. Its value is only known after the marketing call, so it must be excluded from a prospective model that predicts subscription before the call. The original source column is retained and was not changed.

## Parsing and source verification

- Numeric parsing failures by column are reported in `numeric_summary.csv`; all source rows are included in the category counts.
- Source record count: 41,188; source columns: 21.
- Source SHA-256 verified before and after report generation: `5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475`.
- The original CSV was not modified.
