# Experiment results

Artifact `667cd4d0a9cd`. Threshold 0.1.

### Random split versus time split

| split | model | base_rate_pct | pr_auc | lift | roc_auc |
| --- | --- | --- | --- | --- | --- |
| random | logistic_regression | 11.7 | 0.3773 | 3.2247 | 0.7567 |
| random | random_forest | 11.7 | 0.4202 | 3.5911 | 0.7845 |
| random | heuristic_baseline | 11.7 | 0.2464 | 2.1062 | 0.6147 |
| time | logistic_regression | 40.71 | 0.5162 | 1.2681 | 0.6234 |
| time | random_forest | 40.71 | 0.4864 | 1.195 | 0.6176 |
| time | heuristic_baseline | 40.71 | 0.5488 | 1.3481 | 0.6168 |

### Models on the time-split test partition

| model | lift | pr_auc | roc_auc | threshold |
| --- | --- | --- | --- | --- |
| logistic_regression | 1.2897 | 0.525 | 0.6282 | 0.1 |
| random_forest | 1.195 | 0.4864 | 0.6176 | 0.1 |
| heuristic_baseline | 1.3481 | 0.5488 | 0.6168 | 0.1 |

### Performance by age band

| group | rows | base_rate_pct | lift | recall | reportable |
| --- | --- | --- | --- | --- | --- |
| 31-40 | 2028 | 37.62 | 1.3554 | 0.6907 | True |
| <=30 | 1629 | 38.98 | 1.3629 | 0.7638 | True |
| 41-50 | 955 | 44.29 | 1.26 | 0.6147 | True |
| 60+ | 954 | 43.08 | 1.2049 | 0.7348 | True |
| 51-60 | 912 | 44.41 | 1.2362 | 0.6543 | True |

### Performance by job

| group | rows | base_rate_pct | lift | recall | reportable |
| --- | --- | --- | --- | --- | --- |
| management | 1562 | 43.66 | 1.2812 | 0.7214 | True |
| technician | 967 | 41.05 | 1.2729 | 0.6826 | True |
| admin. | 879 | 36.29 | 1.2401 | 0.6614 | True |
| retired | 856 | 43.34 | 1.1652 | 0.7817 | True |
| blue-collar | 600 | 34.17 | 1.498 | 0.6 | True |
| student | 470 | 43.19 | 1.279 | 0.7488 | True |
| services | 364 | 40.93 | 1.6043 | 0.6242 | True |
| unemployed | 228 | 50.0 | 1.1983 | 0.7719 | True |
| self-employed | 204 | 40.69 | 1.5026 | 0.7108 | True |
| housemaid | 174 | 33.91 | 1.4102 | 0.5085 | True |
| entrepreneur | 115 | 33.04 | 1.0428 | 0.4737 | True |
| unknown | 59 | 28.81 | 1.8446 | 0.7059 | True |

### Performance by marital

| group | rows | base_rate_pct | lift | recall | reportable |
| --- | --- | --- | --- | --- | --- |
| married | 3382 | 40.8 | 1.2565 | 0.6428 | True |
| single | 2494 | 40.26 | 1.3145 | 0.755 | True |
| divorced | 602 | 42.03 | 1.3915 | 0.7668 | True |

### Performance by education

| group | rows | base_rate_pct | lift | recall | reportable |
| --- | --- | --- | --- | --- | --- |
| secondary | 2872 | 40.15 | 1.3147 | 0.6565 | True |
| tertiary | 2521 | 42.36 | 1.2725 | 0.7556 | True |
| primary | 704 | 35.23 | 1.2456 | 0.6694 | True |
| unknown | 381 | 44.09 | 1.3336 | 0.6488 | True |

### Evaluation population audit

- source_rows: 45211
- rows_in_train: 31671
- rows_in_validation: 7062
- rows_held_out_for_test: 6478
- held_out_dropped_for_unknown_category: 0
- held_out_served_by_model: 5899
- held_out_served_by_fallback: 579
- held_out_scored_in_headline_metric: 6478
- of_those_contacted_at_threshold: 3800
- reconciles: True
- headline_metric_covers: all held-out rows, including those served by the fallback path
- headline_metric_excludes: nothing; no test row is dropped, and unknown-category rows are scored by the fallback and counted
