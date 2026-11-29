# Section E: Train/Test Split and Cross-Validation

**Scope:** Split assignments and fold metadata only. No model was trained, no algorithms were compared, and no feature data was transformed in this section.

- Source: `data/raw/01_original_dataset.csv` (41188 records, 21 columns).
- The stratified split uses fixed random seed **42** and a **70:30 train:test ratio**. The training count is rounded to the nearest whole record separately within each target class.
- Target labels are represented as `no=0` and `yes=1` in output metadata. Original indices are zero-based, excluding the header, and trace to rows in the source file.
- Only target labels were used to create assignments. The globally scaled `data/processed/02_preprocessed_dataset.csv` was not used.
- `duration` is excluded from prospective prediction features because it is known only after the call. `pdays=999` remains the no-previous-contact sentinel, and `unknown` source categories are unchanged; this task creates index files only.

## Train/test distribution

| Split | Records | `no` count | `no` percent | `yes` count | `yes` percent |
|---|---:|---:|---:|---:|---:|
| Train | 28,832 | 25,584 | 88.73% | 3,248 | 11.27% |
| Test | 12,356 | 10,964 | 88.73% | 1,392 | 11.27% |

Stratification matters because `no` is much more common than `yes` in this imbalanced dataset. Splitting each class separately keeps both outcomes represented in similar proportions in train and test, rather than allowing a random split to produce an unbalanced sample by chance.

## Stratified 5-fold cross-validation on training records only

A second fixed-seed shuffle assigns each training record to exactly one validation fold. Class-specific fold counts differ by at most one, and per-class remainders are assigned to keep total fold sizes as even as possible. Each fold is used as validation once; the remaining training records would form that CV iteration's training portion. The test set is not included.

| Validation fold | Records | `no` count | `no` percent | `yes` count | `yes` percent |
|---:|---:|---:|---:|---:|---:|
| 1 | 5,766 | 5,116 | 88.73% | 650 | 11.27% |
| 2 | 5,766 | 5,117 | 88.74% | 649 | 11.26% |
| 3 | 5,767 | 5,117 | 88.73% | 650 | 11.27% |
| 4 | 5,767 | 5,117 | 88.73% | 650 | 11.27% |
| 5 | 5,766 | 5,117 | 88.74% | 649 | 11.26% |

## Preprocessing and evaluation boundary

The existing processed dataset has scaling parameters calculated from all records and is for demonstration only. It must not be used for final evaluation. For cross-validation, fit every preprocessing parameter (including scaling means and standard deviations) independently inside each iteration's training folds, then apply those fitted parameters to that iteration's validation fold. Do not let the validation fold influence preprocessing. Keep the final test set completely separate: it must not influence preprocessing, fold construction, or model selection, and should be used only for final evaluation after those choices are fixed.

## Validation and outputs

- Every original index occurs once across train and test, with no overlap or duplicate index.
- Every training index is assigned to exactly one validation fold; no test index appears in the fold file.
- Index rows are sorted by original row number for traceability; assignment membership is reproducible with seed 42.
- Train/test target counts and fold-level counts are provided above and in `train_test_distribution.csv`.

Files created:

- `data/splits/train_indices.csv`
- `data/splits/test_indices.csv`
- `reports/splitting/train_test_distribution.csv`
- `reports/splitting/cross_validation_folds.csv`
- `reports/splitting/split_summary.md`

No train/test feature matrices, preprocessing transforms, or models were created.
