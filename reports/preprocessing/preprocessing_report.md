# Data Preprocessing Report

**Scope:** A reproducible preprocessing demonstration using Python built-in modules only. It does not include train/test splitting or model training.

## Data quality checks

- Original source: `data/raw/01_original_dataset.csv` (41,188 records, 21 columns).
- Empty cells: 0; malformed row widths: 0.
- Invalid/non-finite numeric values: 0 across the numeric source columns.
- Duplicate rows: 12 extra occurrences across 12 repeated row groups. They are retained; no row was automatically removed.
- `unknown` is kept as a valid category, not converted to missing data.

| Categorical input | Distinct categories | `unknown` records |
|---|---:|---:|
| `job` | 12 | 330 |
| `marital` | 4 | 80 |
| `education` | 8 | 1,731 |
| `default` | 3 | 8,597 |
| `housing` | 3 | 990 |
| `loan` | 3 | 990 |
| `contact` | 2 | 0 |
| `month` | 10 | 0 |
| `day_of_week` | 5 | 0 |
| `poutcome` | 3 | 0 |

## Preprocessing decisions

### Special values and excluded fields

- `pdays=999` occurred in 39,673 records. Before scaling, this sentinel is recoded to 0 in `pdays`; the new `previously_contacted` feature is 0 for those records and 1 for the other 1,515 records. This preserves the distinction that would otherwise be lost by the recoding.
- `duration` is omitted from the processed prediction inputs because it is only known after the call and would leak future information. It remains unchanged in the original CSV.
- Duplicate rows are retained pending a justified decision; the source and processed record counts are unchanged.
- The target `y` is excluded from the input features and stored separately in the processed file as `no=0`, `yes=1`.

### Categorical one-hot encoding

The categorical input columns are `job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `day_of_week`, and `poutcome`. Each observed category has its own 0/1 column. `unknown` categories are included like other categories. The per-category mapping and frequency are in `encoding_summary.csv`.

### Numeric scaling

The numerical input features are `age`, `campaign`, `pdays`, `previous`, `emp.var.rate`, `cons.price.idx`, `cons.conf.idx`, `euribor3m`, and `nr.employed`. Each is standardized with `z = (value - mean) / population_standard_deviation`; population standard deviation (`statistics.pstdev`, `ddof=0`) is used. For `pdays`, the sentinel replacement happens before calculating its mean and standard deviation. The binary `previously_contacted` feature, one-hot columns, and binary target are not scaled. Scaling parameters are recorded in `scaling_parameters.csv`.

**Important limitation:** These demonstration parameters use all dataset records, independent of any training split. They are not suitable as final model-evaluation parameters because using all records would leak information from future test data. For final evaluation, fit scaling parameters on training data only and apply them to held-out data.

## Output shape

- Processed records: 41,188.
- Input features (excluding `y`): 63 total: 9 standardized numeric features, 53 one-hot columns, and 1 unscaled binary `previously_contacted` feature.
- Processed columns including the separate target: 64.
- Target counts: `no` = 36,548 (0); `yes` = 4,640 (1).
- The processed file retains the source row order, including all duplicate occurrences.

## Generated files

- `data/processed/02_preprocessed_dataset.csv`
- `reports/preprocessing/encoding_summary.csv`
- `reports/preprocessing/scaling_parameters.csv`
- `reports/preprocessing/preprocessing_report.md`

The original CSV was not modified. No train/test split or model was created.
