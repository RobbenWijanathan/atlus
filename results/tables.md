# Development results

These tables reproduce the recorded aggregates. Values use the original precision. The first two sections use observed outcomes. Subsequent sections report simulation studies where real refers to the source of the road geometry. A lower error is better. See [observed traffic](../docs/origins.md) and [simulation](../docs/study.md) for definitions and populations.

## Observed index by geographic holdout

| Holdout | Model | Country-balanced MAE | City-weighted MAE |
| --- | --- | ---: | ---: |
| Metro | Median | 40.59 | 41.58 |
| Metro | Graph-only ExtraTrees | 37.01 | 36.40 |
| Country | Median | 40.80 | 42.11 |
| Country | Graph-only ExtraTrees | 38.59 | 39.93 |

| Candidate | Country-balanced MAE | City-weighted MAE |
| --- | ---: | ---: |
| **Fixed ExtraTrees, context + road quantity and class mix** | **31.62** | **34.29** |
| Fixed ExtraTrees, add layout | 32.70 | 34.98 |
| Nested direct gradient boosting family | 32.74 | 36.00 |
| Fixed Ridge, add layout | 32.91 | 41.55 |
| Fixed Ridge, context only | 33.16 | 37.03 |
| Nested direct selection across families | 33.59 | 36.87 |
| Nested component-only selection | 33.64 | 37.56 |
| Nested selection allowing component blends | 34.20 | 39.78 |
| Fixed Ridge, context + road quantity and class mix | 35.15 | 40.57 |
| Graph-only ExtraTrees, 47 features | 38.59 | 39.93 |
| Training median | 40.80 | 42.11 |

## Observed congestion on 42 US metros

| Model | MAE, all 42 metros | RMSE, all 42 metros | MAE, 39 markets new to this pilot | MAE, 36 metros with at least 5 stations |
| --- | ---: | ---: | ---: | ---: |
| Training median | 9.83 | 12.31 | 9.18 | 10.06 |
| Commute proxy | 9.51 | 11.73 | 8.80 | 9.65 |
| Measured vehicle counts | **7.08** | **9.21** | **6.55** | **6.08** |

## Bank reliability

| Metric across 24 maps | 1,000 requested/hour | 4,000 requested/hour |
|---|---:|---:|
| Median of estimated mean scores | 69.49 | 28.52 |
| Median approximate 95% interval half-width | 0.80 | 2.48 |
| Maps meeting ±2-point screen | 22 | 11 |
| Maps with a simulator-seed gap above five points on any fixed bank | 2 | 13 |
| RMS estimated standard error of ten-run labels | 0.88 | 1.82 |
| RMSE predicting an excluded run from the other four banks | 2.85 | 5.29 |
| Median rank agreement across independent bank pairs | 0.973 | 0.937 |
| Range of bank-pair rank agreement | 0.941–0.991 | 0.867–0.989 |
| Rank agreement between mean score and static inbound directness | 0.977 | 0.163 |
| Individual bank ranking versus static directness | 0.960–0.983 | 0.081–0.190 |

## First inbound predictions

I0 includes graph features and access flags. I1 adds directness and reachability. Brier is mean squared probability error for the severe-queue event.

| Model | 1,000 RMSE | 4,000 RMSE | 4,000 MAE | 4,000 Brier |
|---|---:|---:|---:|---:|
| Training mean | 9.40 | 20.16 | 17.36 | 0.2560 |
| Directness ridge | 2.07 | 19.82 | 17.92 | 0.2626 |
| Ridge I0 | 7.45 | 17.71 | 15.55 | 0.2854 |
| Ridge I1 | 2.59 | 17.44 | 15.19 | 0.2625 |
| Boosted trees I0 | 7.71 | 18.31 | 15.51 | 0.2748 |
| Boosted trees I1 | 2.68 | 18.32 | 15.48 | 0.2788 |
| Dense I0 | 7.96 | 22.78 | 19.22 | 0.3165 |
| Dense I1 | 4.74 | 22.82 | 18.65 | 0.3335 |
| Deep Sets I0 | 7.90 | 20.92 | 18.20 | 0.3367 |
| Deep Sets I1 | 3.37 | 19.66 | 16.45 | 0.2914 |

## R1 grouped evaluation

Tail is the mean of the ten largest metro high-load RMSEs. Brier measures squared probability error for severe backlog.

| Method | High RMSE | High MAE | Inbound MAE | Low MAE | Tail | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Boosted trees | 10.504 | 8.83 | 6.91 | 4.54 | 19.64 | 0.153 |
| CNN | 10.994 | 8.64 | 6.64 | 5.52 | 22.26 | 0.168 |
| Directness regression | 12.190 | 10.17 | 7.28 | 3.82 | 22.25 | 0.172 |
| Training mean | 12.250 | 10.12 | 8.06 | 7.05 | 23.18 | 0.171 |
| Route-aware GNN | 12.908 | 10.60 | 7.51 | 5.02 | 25.27 | 0.210 |
| Road–turn GNN | 12.949 | 10.61 | 7.45 | 5.14 | 25.36 | 0.207 |
| Dense ANN | 14.029 | 11.51 | 8.30 | 5.35 | 26.70 | 0.229 |
| Ridge regression | 14.910 | 12.25 | 8.73 | 5.41 | 28.52 | 0.208 |

## R2 and R3 stopping bounds

| Candidate | Lower bound on final high-demand RMSE | Interpretation |
|---|---:|---|
| R2 auxiliary stopping supervision | 10.20 | Above the 9.454 screen |
| R2 combined | 10.32 | Above the screen |
| R2 demand only | Unresolved | Insufficient evidence |
| R3 graph | 10.244 | Bound after 58 groups |
| R3 vision | 10.326 | Bound after 77 groups |

These bounds assign zero error to unfinished groups. They cannot rank the final models.

## Synthetic development

| Average absolute error | Static routes | CatBoost |
|---|---:|---:|
| Service on the primary panel | 9.496 | 1.365 |
| Change from an edit on the primary panel | 0.702 | 0.627 |
| Completion on the primary panel, percentage points | 0.742 | 0.942 |
| Service across the full mix | 11.544 | 1.847 |
| Change across the full mix | 1.144 | 0.908 |
| Completion across the full mix, percentage points | 2.518 | 1.776 |

## Geometry and routing transfer

A uses geometry and scenario. B adds routing descriptors and an offset. The reported intervals are for B on real districts.

| Family | Synthetic A | Synthetic B | Real A | Real B | Real B 95% interval |
|---|---:|---:|---:|---:|---:|
| CatBoost | 6.41 | 1.52 | 11.02 | 3.01 | 2.29–3.90 |
| Numerical ANN | 6.17 | 1.59 | 9.82 | 5.08 | 4.38–5.87 |
| CNN | 7.00 | 1.59 | 11.45 | 3.47 | 2.85–4.20 |
| GNN | 6.38 | 1.58 | 10.35 | 3.39 | 2.59–4.30 |

## Revised geometry convention

| Model | Real [95% interval] | Light | Heavy | Bias | City p90 | Completion | Synthetic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static routing | 10.31 | 6.79 | 13.83 | +10.31 | 16.69 | 4.26 | 7.66 |
| Fitting scenario mean | 10.70 | 9.37 | 12.03 | +0.53 | 16.73 | 10.54 | 12.36 |
| CatBoost | 3.57 [2.67, 4.62] | 1.49 | 5.65 | +0.38 | 7.49 | 6.21 | 1.88 |
| Numerical ANN | 3.68 [2.73, 4.80] | 1.66 | 5.71 | +0.53 | 8.47 | 5.72 | 1.86 |
| CNN | 3.47 [2.46, 4.67] | 1.44 | 5.50 | +1.56 | 9.20 | 5.08 | 1.88 |
| Directed GNN | 3.44 [2.42, 4.64] | 1.52 | 5.36 | +1.22 | 8.45 | 5.32 | 1.83 |

## Standstill diagnostic

The strata use outcomes. They describe the error distribution and cannot be supplied as predictor inputs.

| Standstills in two high-load repeats | Districts | Weight | True service loss | Absolute difference between repeat scores | GNN high-load MAE | Share of GNN high-load error |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 47 | 81.25% | 3.69 | 0.67 | 2.62 | 39.7% |
| One | 4 | 6.25% | 16.56 | 26.66 | 12.18 | 14.2% |
| Both | 6 | 12.50% | 24.04 | 6.97 | 19.77 | 46.1% |

## Pressure propagation

| Model | Service MAE | Light | Heavy | Bias | City p90 | Completion MAE | Synthetic service | Synthetic edit MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static routing | 10.779 | 6.714 | 14.844 | 10.78 | 16.944 | 4.931 | 7.660 | 0.729 |
| T · CatBoost | 3.531 | 1.115 | 5.946 | +0.654 | 7.380 | 6.378 | 2.019 | 0.783 |
| W · CatBoost with window summaries | 3.487 | 1.083 | 5.890 | +0.625 | 7.431 | 6.748 | 1.885 | 0.706 |
| G · refreshed GNN | 3.513 | 1.130 | 5.896 | +1.495 | 8.812 | 6.076 | 1.788 | 0.694 |
| L · local pressure | 3.465 | 1.178 | 5.753 | +1.542 | 8.424 | 5.804 | 1.771 | 0.692 |
| Q · downstream pressure | 3.518 | 1.170 | 5.866 | +1.451 | 8.451 | 5.880 | 1.768 | 0.692 |

## Queue localization

| Measurement | J0 totals | J with locations |
|---|---:|---:|
| Full count loss per request | 0.21529 | 0.14670 |
| Location component | 0.11210 | 0.05389 |
| Total component | 0.10319 | 0.09282 |
| Queued vehicles captured by top 5% of roads | 47.03% | 59.43% |
| Absolute error in total queued vehicles | 123.07 | 144.31 |
| Overall service MAE | 3.486 | 3.982 |
| Heavy service MAE | 5.873 | 6.624 |
| Completion MAE in percentage points | 6.877 | 7.562 |
| H probability squared error | 0.17355 | 0.18786 |

## C1 source transfer

Real, synthetic and mixed are service MAE by assessment population. Mixed weights groups equally. The 50/50 column gives each source half the weight. Whole refers to the initial two footprints. Positive improvement means lower error after adding the complementary source. Intervals resample groups with the fitted models fixed.

| Model | Training | Selected / epochs | Real | Synthetic | Mixed | 50/50 | High real | Whole | Completion |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Numerical ANN | real | 30 / 45 | 2.13 | 3.08 | 2.81 | 2.60 | 2.74 | 4.05 | 3.54 |
| Numerical ANN | synthetic | 47 / 62 | 2.95 | 2.47 | 2.60 | 2.71 | 3.77 | 6.72 | 12.94 |
| Numerical ANN | mixed | 30 / 45 | 2.21 | 2.34 | 2.30 | 2.28 | 2.96 | 6.32 | 4.33 |
| CNN | real | 36 / 51 | 2.54 | 3.77 | 3.42 | 3.16 | 3.67 | 8.06 | 3.91 |
| CNN | synthetic | 49 / 64 | 4.98 | 3.14 | 3.66 | 4.06 | 6.25 | 10.82 | 21.05 |
| CNN | mixed | 37 / 52 | 2.53 | 2.83 | 2.74 | 2.68 | 3.72 | 8.86 | 5.12 |
| GNN | real | 30 / 45 | 2.40 | 3.01 | 2.83 | 2.70 | 3.40 | 9.50 | 3.66 |
| GNN | synthetic | 33 / 48 | 3.68 | 2.11 | 2.56 | 2.89 | 5.07 | 9.90 | 16.63 |
| GNN | mixed | 13 / 30 | 2.73 | 1.93 | 2.16 | 2.33 | 4.04 | 7.72 | 5.00 |
| CatBoost | real | 200 trees | 2.89 | 4.58 | 4.10 | 3.74 | 3.88 | 6.67 | 3.80 |
| CatBoost | synthetic | 200 trees | 3.31 | 3.66 | 3.56 | 3.49 | 4.42 | 8.73 | 3.89 |
| CatBoost | mixed | 200 trees | 3.01 | 3.61 | 3.44 | 3.31 | 4.02 | 8.73 | 3.85 |

| Model | Evaluation source | Service improvement [95% interval] | Completion improvement [95% interval] |
|---|---|---:|---:|
| Numerical ANN | real | -0.08 [-0.53, +0.33] | -0.79 [-1.44, -0.24] |
| Numerical ANN | synthetic | +0.13 [-0.10, +0.35] | -0.52 [-0.80, -0.21] |
| CNN | real | +0.02 [-0.33, +0.37] | -1.21 [-1.46, -0.98] |
| CNN | synthetic | +0.30 [-0.27, +0.87] | -0.70 [-1.00, -0.26] |
| GNN | real | -0.33 [-0.80, +0.05] | -1.34 [-1.90, -0.82] |
| GNN | synthetic | +0.18 [-0.43, +0.79] | -0.59 [-1.05, -0.01] |
| CatBoost | real | -0.12 [-0.70, +0.46] | -0.05 [-0.80, +0.67] |
| CatBoost | synthetic | +0.06 [-0.28, +0.39] | -0.12 [-0.30, +0.06] |

## C1 whole footprints

| Model | Low service | High service | Overall service | Overall completion |
|---|---:|---:|---:|---:|
| Numerical ANN (mixed) | 1.92 | 10.94 | 6.43 | 10.95 |
| Numerical ANN (synthetic) | 2.43 | 11.50 | 6.96 | 9.87 |
| Numerical ANN (real) | 1.97 | 12.19 | 7.08 | 6.23 |
| CatBoost (real) | 1.14 | 13.28 | 7.21 | 7.73 |
| CatBoost (mixed) | 1.33 | 13.29 | 7.31 | 7.92 |
| CatBoost (synthetic) | 1.42 | 13.89 | 7.66 | 8.65 |
| GNN (mixed) | 0.85 | 16.15 | 8.50 | 10.20 |
| CNN (real) | 1.09 | 17.40 | 9.24 | 11.69 |
| CNN (mixed) | 1.07 | 18.60 | 9.83 | 11.50 |
| GNN (synthetic) | 0.84 | 21.34 | 11.09 | 12.38 |
| GNN (real) | 0.73 | 21.62 | 11.18 | 12.11 |
| CNN (synthetic) | 3.02 | 20.84 | 11.93 | 12.32 |
| Routing alone | 5.26 | 28.24 | 16.75 | 12.52 |

## C1 heavy-load closures

| City at high workload | SUMO repeat 1 | SUMO repeat 2 | Mean | Real-only numerical ANN | Learned predictions |
|---|---:|---:|---:|---:|---:|
| Chișinău | +4.61 | +24.56 | +14.59 | −1.80 | −3.09 to −1.78 |
| Yerevan | −6.37 | −13.33 | −9.85 | −0.08 | −0.10 to −0.07 |
| Riga | −0.11 | −2.21 | −1.16 | −0.09 | −0.11 to −0.08 |
