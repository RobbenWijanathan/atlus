# From city indices to a controlled road experiment

The original task was to predict the numeric Traffic Index supplied for a city. The later task was to score the service a drawing provides under specified conditions. The distinction matters because the first target includes influences that a new road drawing cannot specify. This chapter follows the evidence that motivated the change. Error units remain local to each study.

## 1. Can streets alone predict a city's index?

The baseline represents intersections and directed road segments as a graph. The cohort contains 342 cities with major-road graphs. A graph's extent, omission of minor streets and treatment of crossings all affect derived connectivity. Metro-grouped holdout prevents neighboring examples in the same group from straddling a split.

Given index $y_i$ and prediction $\hat y_i$, city mean absolute error is $\sum_i|y_i-\hat y_i|/N$. A constant median minimizes the training version of this loss. Ridge regression on descriptors $X$ instead minimizes $\|y-X\beta\|_2^2+\lambda\|\beta\|_2^2$, with the intercept left unpenalized. It tests whether an additive combination captures most of the signal. [ExtraTrees](https://link.springer.com/article/10.1007/s10994-006-6226-1) averages predictions from trees with randomized split choices. A multilayer perceptron learns nonlinear combinations of the same feature vector. [GraphSAGE](https://arxiv.org/abs/1706.02216) learns local descriptions from neighborhoods before graph-level pooling. This is an information comparison as well as an architecture comparison.

| Predictor | Index MAE |
|---|---:|
| Training median | 38.32 |
| Ridge | 34.76 |
| ExtraTrees | 33.14 |
| Feature neural network | 33.82 |
| GraphSAGE | 33.83 |

ExtraTrees reduced average error by 5.18 points using the displayed rounded values. The 16 cities with index at least 240 averaged 270.8 observed versus 170.5 predicted. This 100.3-point mean shortfall is signed bias on a subgroup selected by its outcome. It is neither the group MAE nor an unbiased estimate for all future cities. The large residuals motivated tests of target resolution and omitted context.

### Does lower resolution help?

The ordinal study computed quintile boundaries within training folds, assigning held-out labels to five ordered classes using those same boundaries. With confusion counts $n_{ij}$, balanced accuracy is $\frac15\sum_i n_{ii}/\sum_j n_{ij}$ when all classes are represented. The pooled result was about 0.33, against 0.20 for predicting one class. Quantization makes an error just across a threshold count as a miss while discarding severity within a class. A classifier can separate extremes weakly without producing dependable numeric scores. This justified retaining the continuous target for the next tests.

## 2. Separate geography from predictive information

For a matched cohort of 189 cities from 79 countries, define $e_i=|y_i-\hat y_i|$ and let $I_c$ be the cities in country $c$. The country-balanced estimate is

$$E_C=\frac{1}{79}\sum_{c=1}^{79}\frac{1}{|I_c|}\sum_{i\in I_c}e_i.$$

A country with ten represented cities has the same total weight as a country with one. Holding out metros alone left another city from the same country available during training for 120 of 189 predictions. Switching to country holdout increased graph-only ExtraTrees error from 37.01 to 38.59. Under country holdout the median scored 40.80. Adding population, density, road quantity, crop coverage and class mix yielded 31.62 country-balanced and 34.29 city-weighted MAE. The reduction against the matched median was $(40.80-31.62)/40.80=22.5\%$. Comparisons to the original 342-city experiment mix changes in cohort, weighting and split.

### Can the missing upper tail be recovered?

A target-weighted regression leaf predicts $\sum_i w_i y_i/\sum_i w_i$. Doubling weights for high outcomes moves the leaf mean upward whenever it contains both classes. This may reduce underprediction while worsening predictions elsewhere. The experiments used a threshold of 240. The matched development cohort contains 15 such cities.

| Intervention | Observation | Interpretation |
|---|---|---|
| Double high-index leaf weight | High-city MAE fell 4.65, country-balanced MAE rose 0.25 | The improvement came with an aggregate cost. |
| Add transport mode shares | On 126 matched cities, error moved from 32.77 to 32.80 | The added coverage requirement did not improve transfer. |
| Weight routes by population | Eleven of 15 high cities improved. High-city MAE fell 3.03, overall error rose 0.16 | Better representation of residential demand alone was insufficient. |
| Add the DDL speed correction | Overall MAE fell from 31.62 to 29.71 and high-city MAE from 80.53 to 63.17 | An observation related to actual mobility helped in development. |
| Check new labels | Three eligible cities, mean improvement 0.70, all from Tijuana | No eligible new city reached 240. Tail performance remained unconfirmed. |

On the subset of 152 cities with verified DDL inputs, the corrected pipeline scored 26.84 overall and 52.80 on the upper tail. The smaller denominator precludes attributing the entire difference from 29.71 to a better model. The source edition of the original index was unresolved. These figures are historical development results, not an evaluation against a known contemporary survey.

## 3. Compare against measured traffic

A separate line of inquiry used observed congestion and speed. Matching 19 distinct DDL urban areas in a 24-city pilot showed that nominal city names and measurement footprints need explicit reconciliation. A 26-area transfer study found that the road models lost the absolute comparison. Subtracting a metro mean can remove a shared offset, but estimating that mean in a new city requires local observations.

On seven US areas, combining roads and commuting flows reduced free-flow speed MAE from 24.295 to 5.115 km/h. Congestion MAE instead favored the median, 4.554 versus 10.564 percentage points. On 42 matched metros a separate count-based comparison produced the following results.

| Input | Congestion MAE, percentage points | RMSE |
|---|---:|---:|
| Training median | 9.83 | 12.31 |
| Commuting proxy | 9.51 | 11.73 |
| Measured counts and peak share | 7.08 | 9.21 |

A road without traffic measurements can still convey free-flow speed information. Peak demand relative to capacity is much harder to recover. Station coverage, commuting estimates and local calibration change what information is available at prediction time. The historical segment-data feasibility check did not produce a segment model. No such result enters the comparison.

## 4. Why reformulate the problem?

For a drawing $G$, let $Z$ collect operating conditions, demand and land use. With finite variance and squared error the best graph-only predictor of a city outcome $Y$ is $m(G)=E[Y\mid G]$. For any function $f$,

$$E[(Y-f(G))^2]=E[\operatorname{Var}(Y\mid G)]+E[(m(G)-f(G))^2].$$

The cross term vanishes by conditioning on $G$. A more expressive network can reduce the second term. It cannot identify which realization of $Z$ generated a particular observed outcome from identical inputs. The experiments do not estimate the first term or prove that more geometry would be useless. They do show why importing measured counts into a tool for a hypothetical drawing would change its input contract.

A corridor experiment provided a complementary warning about objectives. In the synthetic Kingsland Road comparison, delaying the Middleton Road program by two seconds saved an estimated 0.207 s per requested trip overall, while side-street trips took 0.332 s longer. The comparison did not support a reliable corridor-wide benefit. Keeping only the aggregate would obscure who lost service.

The next design fixed journey generation and varied the drawing. Four workloads with 10,000 proposals each produced 13,680,000 proposed trips across 342 cities. For the area-based request sample the audit reconciled all three outcomes.

| Outcome | Proposed trips |
|---|---:|
| At least one endpoint outside the 500 m access limit | 7,379,487 |
| Nearby roads but no directed route | 298,376 |
| Connected | 6,002,137 |

Over half of the proposed trips failed the initial access check. That reflects the interaction between the street inventory and the sampling area. It does not imply that half of residents lack street access. The alternative on-road sample retained 5,780,764 pairs after projection and eligibility checks. Of these, 270,881 had no directed path. A pure path directness ratio compares straight-line distance with shortest directed travel distance. It cannot account for vehicles competing at the same junction. This motivated distinguishing static access from service under load.

Static checks covered all 342 catalog graphs. The early simulation panel contained 192 runs, followed by a four-load inbound investigation and repeated sampling. Those counts refer to simulations, not additional cities. The [simulation study](study.md) develops the new target, evaluates the successive models and tests whether small errors on original drawings translated to useful edit predictions.

### Evidence trail

The [direct prediction guide](../DIRECT_PREDICTION.md) describes the original graph pipeline. The [results appendix](../results/tables.md) records the matched comparisons. The direct studies used the supplied index, separate public traffic measurements and nested geographic comparisons. Their numerical values cannot be converted into the subsequent 0–100 simulation scale. Historical estimates are transcribed from the recorded studies. Reproducing the external-data work requires the matching source editions and inventory.
