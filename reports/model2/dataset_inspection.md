# Model 2 Dataset Inspection

## Source and quality

- Source: `data/model2/raw/CODED_DATA(paper).csv` (preserved unchanged).
- Shape: 423 rows × 27 columns.
- Missing cells: 0; exact duplicate rows: 0.
- SHA-256: `98a782f559a786d6d50d4303b4c50f316f82b857ddd80d15f293f34ff151e9d0`.
- All 27 columns parse as integer codes. Their declared storage dtype is `int64`; code labels should not be interpreted as quantities without a mapping.

## Column inventory

See `column_profile.csv`, `descriptive_statistics.csv`, and `value_frequencies.csv` for every column's data type, range, full statistics, and all code counts.

| Column | Unique codes | Observed minimum | Observed maximum |
|---|---:|---:|---:|
| `AGE` | 5 | 2 | 6 |
| `GENDER` | 2 | 1 | 2 |
| `MARITAL_STATUS` | 3 | 1 | 3 |
| `GROSS_ANNUAL_INCOME` | 6 | 1 | 6 |
| `EDUCATION` | 5 | 1 | 5 |
| `OCCUPATION` | 7 | 1 | 7 |
| `CASH` | 6 | 1 | 6 |
| `EQUITY` | 6 | 1 | 6 |
| `INSURANCE` | 6 | 1 | 6 |
| `FIXED_DEPOSIT` | 6 | 1 | 6 |
| `GOLD` | 6 | 1 | 6 |
| `MUTUAL_FUNDS` | 6 | 1 | 6 |
| `BEH` | 6 | 1 | 6 |
| `RP1` | 7 | 1 | 7 |
| `RP2` | 7 | 1 | 7 |
| `RP3` | 7 | 1 | 7 |
| `RA1` | 7 | 1 | 7 |
| `RA2` | 7 | 1 | 7 |
| `RA3` | 7 | 1 | 7 |
| `FQPB` | 7 | 1 | 7 |
| `PBC1` | 7 | 1 | 7 |
| `PBC2` | 7 | 1 | 7 |
| `PBC3` | 7 | 1 | 7 |
| `PBC4` | 7 | 1 | 7 |
| `GOAL` | 223 | 1 | 876 |
| `BI1` | 7 | 1 | 7 |
| `BI2` | 7 | 1 | 7 |

## Data issues and interpretation limits

Sparse demographic codes: GENDER=1 (61 records); MARITAL_STATUS=3 (3); EDUCATION=1 (2) and 5 (1); OCCUPATION=7 (2). `GOAL` contains 223 distinct codes between 1 and 876; dataset documentation says it concatenates three goal responses and does not provide a decomposition map. Mendeley states BEH is reverse coded, but MUTUAL_FUNDS and BEH are exactly equal in all 423 rows (r=1.0); this is a documentation inconsistency. No exact duplicate rows or missing values were observed.

Variable types: six demographic fields are coded categories with undocumented labels; CASH/EQUITY/INSURANCE/FIXED_DEPOSIT/GOLD/MUTUAL_FUNDS/BEH are coded investment fields with unclear direction; FQPB, PBC, RP, RA, and BI fields are documented ordinal response scales; GOAL is a concatenated code. No continuous measurement was identified, so frequency charts and ordinal boxplots are used rather than interpreting codes quantitatively.

The paper's measurement table and data record identify BI1 and BI2 as 1–7 intention responses. Their observed ranges are both 1–7; Pearson r is 0.6257 and sample two-item Cronbach alpha is 0.7697. The paper reports BI construct alpha 0.75 and composite reliability 0.89. Accordingly, a separately derived BI_SCORE is supported. The dataset's 423 rows differ from the linked paper's described 321 investor sample; why the counts differ is undocumented and remains a limitation. The highest absolute Spearman input-item correlation is RP1–RP2 at 0.776.

## Sources

- [Mendeley Data record](https://data.mendeley.com/datasets/5mwtm4d25g/1).
- [Linked author manuscript with item wording and scale table](https://www.researchgate.net/publication/361556703_Do_Emotions_Desires_and_Habits_influence_mutual_fund_investing_A_study_using_the_Model_of_Goal-Directed_Behavior).
