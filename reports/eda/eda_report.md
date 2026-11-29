# Exploratory Data Analysis (EDA)

**Scope:** Descriptive analysis of the supplied raw CSV only. No preprocessing, encoding, scaling, data splitting, or model training was done.

- Source: `data/raw/01_original_dataset.csv`
- Records: 41,188; columns: 21.
- The original CSV was not modified.

## 1. Target distribution

![Target distribution](target_distribution.svg)

| Outcome | Customers | Percentage |
|---|---:|---:|
| `no` | 36,548 | 88.73% |
| `yes` | 4,640 | 11.27% |

There are many more `no` outcomes than `yes` outcomes. This class imbalance means overall accuracy alone could hide weak detection of subscribers; class-specific evaluation will matter in a later modeling phase.

## 2. Age distribution

A histogram of ten-year age intervals is shown below.

![Age distribution](age_distribution.svg)

| Age interval (years) | Customers | Percentage |
|---|---:|---:|
| 10-19 | 75 | 0.18% |
| 20-29 | 5,594 | 13.58% |
| 30-39 | 16,938 | 41.12% |
| 40-49 | 10,526 | 25.56% |
| 50-59 | 6,862 | 16.66% |
| 60-69 | 724 | 1.76% |
| 70-79 | 319 | 0.77% |
| 80-89 | 140 | 0.34% |
| 90-99 | 10 | 0.02% |

The most represented interval is **30-39 years** with **16,938 customers (41.12%)**. The interval frequencies show which age ranges occur more often in this dataset; they do not explain why those customers subscribed.

## 3. Job-wise subscription analysis

The chart compares the share of customers in each job category whose target is `yes`. The table also gives the group size and number of subscriptions, so rates can be read with their sample sizes.

![Subscription rate by job](job_subscription_rate.svg)

| Job category | Customers | `yes` customers | Subscription rate |
|---|---:|---:|---:|
| `admin.` | 10,422 | 1,352 | 12.97% |
| `blue-collar` | 9,254 | 638 | 6.89% |
| `entrepreneur` | 1,456 | 124 | 8.52% |
| `housemaid` | 1,060 | 106 | 10.00% |
| `management` | 2,924 | 328 | 11.22% |
| `retired` | 1,720 | 434 | 25.23% |
| `self-employed` | 1,421 | 149 | 10.49% |
| `services` | 3,969 | 323 | 8.14% |
| `student` | 875 | 275 | 31.43% |
| `technician` | 6,743 | 730 | 10.83% |
| `unemployed` | 1,014 | 144 | 14.20% |
| `unknown` | 330 | 37 | 11.21% |

Observed rates differ across job categories. In this dataset, **student** has the highest rate (31.43%, n=875) and **blue-collar** the lowest (6.89%, n=9,254). These are descriptive differences only; they do not show that a job category causes subscription, and rates should be considered alongside group sizes.

## 4. Month-wise subscription analysis

Months are shown in calendar order. Each rate is the percentage of that month's customer records with `y=yes`.

![Subscription rate by month](month_subscription_rate.svg)

| Month | Customers | `yes` customers | Subscription rate |
|---|---:|---:|---:|
| mar | 546 | 276 | 50.55% |
| apr | 2,632 | 539 | 20.48% |
| may | 13,769 | 886 | 6.43% |
| jun | 5,318 | 559 | 10.51% |
| jul | 7,174 | 649 | 9.05% |
| aug | 6,178 | 655 | 10.60% |
| sep | 570 | 256 | 44.91% |
| oct | 718 | 315 | 43.87% |
| nov | 4,101 | 416 | 10.14% |
| dec | 182 | 89 | 48.90% |

The highest observed rate is in **mar** (50.55%, n=546); the lowest is in **may** (6.43%, n=13,769). The chart describes this dataset and does not establish that the month itself caused the difference.

## 5. Numeric correlation analysis

The heatmap shows Pearson correlation coefficients (`r`) for numeric columns with meaningful ordinary numeric values. `pdays` is excluded because `999` is a sentinel for no earlier contact, not a number of days. The target `y` is categorical and was not encoded. `duration` is included for descriptive correlation only; because its value is known only after the call, it must be excluded from prospective prediction features.

![Numeric correlation heatmap](numeric_correlation_heatmap.svg)

The coefficient ranges from -1 (strong negative linear association) through 0 (little linear association) to +1 (strong positive linear association). Correlation describes a linear association and does not establish causation.

### Correlation matrix

| Numeric field | `age` | `duration` | `campaign` | `previous` | `emp.var.rate` | `cons.price.idx` | `cons.conf.idx` | `euribor3m` | `nr.employed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `age` | 1.000 | -0.001 | 0.005 | 0.024 | -0.000 | 0.001 | 0.129 | 0.011 | -0.018 |
| `duration` | -0.001 | 1.000 | -0.072 | 0.021 | -0.028 | 0.005 | -0.008 | -0.033 | -0.045 |
| `campaign` | 0.005 | -0.072 | 1.000 | -0.079 | 0.151 | 0.128 | -0.014 | 0.135 | 0.144 |
| `previous` | 0.024 | 0.021 | -0.079 | 1.000 | -0.420 | -0.203 | -0.051 | -0.454 | -0.501 |
| `emp.var.rate` | -0.000 | -0.028 | 0.151 | -0.420 | 1.000 | 0.775 | 0.196 | 0.972 | 0.907 |
| `cons.price.idx` | 0.001 | 0.005 | 0.128 | -0.203 | 0.775 | 1.000 | 0.059 | 0.688 | 0.522 |
| `cons.conf.idx` | 0.129 | -0.008 | -0.014 | -0.051 | 0.196 | 0.059 | 1.000 | 0.278 | 0.101 |
| `euribor3m` | 0.011 | -0.033 | 0.135 | -0.454 | 0.972 | 0.688 | 0.278 | 1.000 | 0.945 |
| `nr.employed` | -0.018 | -0.045 | 0.144 | -0.501 | 0.907 | 0.522 | 0.101 | 0.945 | 1.000 |

Largest absolute pairwise correlations (listed as descriptive patterns):

- `emp.var.rate` and `euribor3m`: r = 0.972.
- `euribor3m` and `nr.employed`: r = 0.945.
- `emp.var.rate` and `nr.employed`: r = 0.907.
- `emp.var.rate` and `cons.price.idx`: r = 0.775.
- `cons.price.idx` and `euribor3m`: r = 0.688.

These relationships may reflect shared economic trends or other data structure. They do not prove one field causes another or causes subscription. Correlations involving `duration` are not a basis for prospective model recommendations because it leaks information from after the call.

## Chart and calculation files

- `target_distribution.svg`
- `age_distribution.svg`
- `job_subscription_rate.svg`
- `month_subscription_rate.svg`
- `numeric_correlation_heatmap.svg`

All counts, rates, interval frequencies, and coefficients above were calculated from the original CSV. SVG charts were generated from those same calculated values using Python string generation.
