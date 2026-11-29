# Preliminary CSV Dataset Inspection

**Scope:** CSV-based descriptive inspection only. This is not the later Pandas-based statistical analysis.

- Source: `data/raw/01_original_dataset.csv`
- Records: 41,188
- Columns: 21
- SHA-256 unchanged: `True` (`5797716d254c8259177486baf6b0695df48c2fa8e33bda4c40c2fbf5cf34e475`)
- Row width mismatches: 0
- Empty values: 0; missing fields: 0
- Duplicate rows beyond first occurrence: 12 across 12 repeated row groups
- `pdays = 999`: 39,673

## Columns and unique values

| Column | Unique values | Empty values | Missing fields |
|---|---:|---:|---:|
| `age` | 78 | 0 | 0 |
| `job` | 12 | 0 | 0 |
| `marital` | 4 | 0 | 0 |
| `education` | 8 | 0 | 0 |
| `default` | 3 | 0 | 0 |
| `housing` | 3 | 0 | 0 |
| `loan` | 3 | 0 | 0 |
| `contact` | 2 | 0 | 0 |
| `month` | 10 | 0 | 0 |
| `day_of_week` | 5 | 0 | 0 |
| `duration` | 1,544 | 0 | 0 |
| `campaign` | 42 | 0 | 0 |
| `pdays` | 27 | 0 | 0 |
| `previous` | 8 | 0 | 0 |
| `poutcome` | 3 | 0 | 0 |
| `emp.var.rate` | 10 | 0 | 0 |
| `cons.price.idx` | 26 | 0 | 0 |
| `cons.conf.idx` | 26 | 0 | 0 |
| `euribor3m` | 316 | 0 | 0 |
| `nr.employed` | 11 | 0 | 0 |
| `y` | 2 | 0 | 0 |

## Target distribution (`y`)

| Value | Records | Percent |
|---|---:|---:|
| `no` | 36,548 | 88.73% |
| `yes` | 4,640 | 11.27% |

## Categorical `unknown` values

Categorical columns were inferred as columns containing at least one non-empty, non-numeric value. Counts below are records whose value is exactly `unknown` (case-insensitive).

| Column | Unknown records |
|---|---:|
| `job` | 330 |
| `marital` | 80 |
| `education` | 1,731 |
| `default` | 8,597 |
| `housing` | 990 |
| `loan` | 990 |
| `contact` | 0 |
| `month` | 0 |
| `day_of_week` | 0 |
| `poutcome` | 0 |
| `y` | 0 |

## Sample records (first five)

```csv
age,job,marital,education,default,housing,loan,contact,month,day_of_week,duration,campaign,pdays,previous,poutcome,emp.var.rate,cons.price.idx,cons.conf.idx,euribor3m,nr.employed,y
56,housemaid,married,basic.4y,no,no,no,telephone,may,mon,261,1,999,0,nonexistent,1.1,93.994,-36.4,4.857,5191.0,no
57,services,married,high.school,unknown,no,no,telephone,may,mon,149,1,999,0,nonexistent,1.1,93.994,-36.4,4.857,5191.0,no
37,services,married,high.school,no,yes,no,telephone,may,mon,226,1,999,0,nonexistent,1.1,93.994,-36.4,4.857,5191.0,no
40,admin.,married,basic.6y,no,no,no,telephone,may,mon,151,1,999,0,nonexistent,1.1,93.994,-36.4,4.857,5191.0,no
56,services,married,high.school,no,no,yes,telephone,may,mon,307,1,999,0,nonexistent,1.1,93.994,-36.4,4.857,5191.0,no
```

Generated using Python built-ins: `csv`, `collections`, `pathlib`, and `hashlib`. No preprocessing, visualization, or machine-learning algorithms were performed.
