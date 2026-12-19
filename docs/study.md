# Estimating mobility from directed road drawings

**Research question.** Given a road drawing, a service area and a specified travel workload, how closely can a model approximate a microscopic simulator without running it for each prediction? Can the same model identify a beneficial change to one street?

This account follows the experimental questions in dependency order. It synthesizes development studies with different populations and targets. The sequence includes unsuccessful hypotheses because they change how the results should be interpreted. The [numerical appendix](../results/tables.md) retains the comparison tables. The [implementation guide](implementation.md) connects each measurement to its source.

## 1. Choose the quantity to predict

Let $G=(V,E,M)$ consist of junctions, directed metric polylines and permitted consecutive arc pairs. A crossing in a drawing only connects roads if the graph includes a junction and a permitted movement. Let $D$ describe the request polygon and anchor, $p$ a journey pattern, $n$ the offered requests in the injection hour and $\pi$ an infrastructure policy. The input is $x=(G,D,p,n,\pi)$. Distances are in metres. No city name, population, recorded travel time or realized vehicle state enters the final predictor.

A city traffic index also reflects the realized distribution of jobs, residences and transport modes. Even a perfect conditional traffic model $f(G,z)$ gives different averages under two context distributions $P$ and $Q$ whenever $\int f(G,z)\,d(P-Q)(z)\ne0$. To compare layouts, choose a common distribution of scenarios first. For fixed weights $w_j\ge0$ summing to one, report $\sum_j w_j F(x_j)$ and the scenario scores. The weights express a design choice. In particular, the earlier inbound mixture and the later equal endpoint average answer different questions.

### Service and completion

C1 uses the generated priority policy PFA, a common speed of 40 km/h and a 500 m access limit. For request $i$, let $d_i>0$ be direct distance. Its reference time is $b_i=d_i/(40/3.6)=0.09d_i$ seconds. Let $a_i$ denote a recorded arrival strictly before the evaluation cutoff. For arrivals, elapsed time $t_i$ includes arrival minus **scheduled** departure and both access walks at 0.72 s/m. Waiting before road entry therefore counts. The subsequent 1,800 s diagnostic extension does not earn service.

$$
u_i=\begin{cases}
0 & a_i=0,\\
\min(1,\max(0,(4-t_i/b_i)/3)) & a_i=1.
\end{cases}
\qquad
(S,C)=\frac{100}{n}\sum_{i=1}^{n}(u_i,a_i).
$$

The slope follows from fixing full credit at $b_i$ and zero at $4b_i$. A trip lasting $2.5b_i$ earns half credit. The factor four is a benchmark preference. Every offered request stays in the denominator, including requests that cannot reach the network. Otherwise deleting a poorly served neighborhood could raise the score just by removing its trips.

Since $0\le u_i\le a_i$, $0\le S\le C\le100$. For $C>0$, $S/C$ is the mean utility among completed trips. For example, 50% completion with full credit and 100% completion with half credit both give service 50. This ambiguity requires reporting both outcomes. Long delays past the utility threshold remain invisible to service. Completion and residual queues help expose that failure.

### Why physical scale matters

Under uniform dilation by $k$, direct distance and unobstructed driving time can both scale by $k$. Their ratio then stays fixed. The walking radius, vehicle length, injection hour and junction discharge rates remain in physical units. If $n$ also grows as $k$, requested vehicle-metres grow as $k^2$ while total road storage at fixed topology grows roughly as $k$. A normalized image alone cannot encode this distinction. A larger territory with more junctions is a different operation from a dilation. C1 retains metric frame descriptors and demand alongside the network representation.

## 2. Determine whether labels are stable enough to learn

The simulator supplies a stochastic response $Y(x,\omega)=(S,C)$ for a sampled request bank and driver realization $\omega$. The target is $F(x)=E_\omega[Y(x,\omega)]$. Simulator choices delimit the meaning of the observations. See [López et al., Microscopic Traffic Simulation using SUMO](https://doi.org/10.1109/ITSC.2018.8569938).

For independently sampled banks with variance $\sigma^2$, the variance of the mean of $R$ banks is $\sigma^2/R$. With $m$ driver replicates nested within each of $B$ independent banks, the law of total variance instead gives

$$
\operatorname{Var}(\bar Y)=
\frac{\operatorname{Var}_b(E[Y\mid b])}{B}
+\frac{E_b[\operatorname{Var}(Y\mid b)]}{Bm}.
$$

This assumes independent driver draws conditional on each bank. More drivers cannot remove the first term. Repeated journeys on one layout cannot establish generalization to another layout.

In the 24-map reliability study, 480 simulations covered 1.2 million inbound requests. Median approximate 95% half-widths were 0.80 points at 1,000 requests and 2.48 at 4,000. Only nine maps passed the provisional two-point precision screen at both loads. Median independent-bank rank agreement remained high at 0.973 and 0.937. Thus stable ordering coexisted with uncertain point estimates. Subsequent studies paired workloads and retained repeated observations.

For a fixed independent forecast $q$, $E[(q-\bar Y)^2]=(q-F)^2+\operatorname{Var}(\bar Y)$. This explains why a noisy target inflates squared error. There is no analogous subtraction of standard error from absolute error. The conditional mean minimizes expected squared loss, while the conditional median minimizes expected absolute loss. This distinction matters when runs alternate between clearance and collapse. See [Gneiting, Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902).

## 3. Learn the response to demand

![Ten-run means at each of two workloads across 51 additional layouts](../results/repeats.svg)

The [next 1,020 runs](../dataset/reports/mobility_data_pilot/ann_block_01_runs.csv) add 51 independent map identities to the initial 24. Each vertical segment compares the same map at two workloads. Sorting on the lower workload makes changes in ordering visible at the higher workload. The segment measures a workload difference, not an uncertainty interval. Two endpoints cannot locate the onset of congestion.

An initial out-of-group study assessed 51 new drawings from 48 groups. A regression using route directness achieved root mean squared error (RMSE) 2.07 at 1,000 requests and 19.82 at 4,000. The corresponding training-mean errors were 9.40 and 20.16. A geometric path proxy explained much of the low-demand response but lost most of that advantage when congestion mattered.

**R1.** Five grouped folds covered 102 drawings from 96 metro groups. The primary high-demand outcome averaged eight infrastructure policies and two request samples for a fixed driver stream. At 4,000 requests, boosted trees had the lowest RMSE at 10.504. The CNN achieved 10.994 and slightly lower mean absolute error (8.64 versus 8.83). Since squaring gives more weight to extreme misses, these rankings can coexist. The route-aware and road–turn graph networks recorded 12.908 and 12.949 RMSE. The four-load inbound measure used weights $(1,2,2,1)/6$ before taking absolute error. It can conceal offsetting errors across loads.

**R2 and R3.** The next hypotheses were that demand-dependent messages, auxiliary stopping supervision or richer spatial encoders could recover those large misses. Demand multiplication by $n/4000$ equals one at the primary endpoint, so any endpoint benefit from that factor alone had to arise through sharing across loads. An aggregate stopping label also discards the order in which queues form.

The screening threshold was a 10% reduction from the R1 tree RMSE, approximately 9.454 points. If $e_g^2$ is the mean squared error for a completed group and $K$ the planned number of equal-weight groups, the final RMSE is bounded below by $\sqrt{\sum_{g\in A} e_g^2/K}$ for the completed set $A$. This follows by assigning zero error to every missing group. The argument requires final predictions for the included groups and unchanged weights. It does not establish that training a different model for longer would fail.

R2's auxiliary-only and combined lower bounds reached 10.20 and 10.32. The demand-only result remained unresolved. R3's graph and vision bounds reached 10.244 after 58 groups and 10.326 after 77 groups respectively. These are **bounds from incomplete screens**, never finished model scores. The next question was whether a controlled training distribution could separate errors in path accessibility from errors due to interacting traffic.

## 4. Control geometry, demand and transfer

Synthetic layouts allow related drawings to share a common parent and vary one modification at a time. Keep each parent and its derivatives in one partition. Vary the journey pattern as well as size. A ring road, for example, may serve cross-city and center-bound traffic differently. Hold requests fixed within a design comparison. Retain isolated streets, invalid access and failures in the coverage record.

**Synthetic development, Phase 4.** Across the full mixture the routed tree obtained service MAE 1.847, compared with 2.776 for vision and 3.029 for the graph network. On the primary panel the tree reduced static route error from 9.496 to 1.365. Its edit error improved much less, from 0.702 to 0.627, and completion error worsened from 0.742 to 0.942. Absolute service alone was already an inadequate selection criterion.

**Transfer, Phase 5.** Training and stopping used synthetic data. The controlled comparison added static route information and offsets to geometry and scenario inputs. In the neural spatial models this also added a numerical branch, so the contrast measures a package of changes. On real geometry the tree improved from 11.02 to 3.01 MAE. The numerical model improved from 9.82 to 5.08, the CNN from 11.45 to 3.47 and the GNN from 10.35 to 3.39. Static accessibility was valuable across families. This cannot isolate the contribution of any individual feature.

Only 23 of 63 simulated districts passed the original checks, covering 20 development cities. Thirty-seven had unresolved turnaround classifications and three other geometry warnings. Only nine candidate confirmation cities remained against a requirement of fifteen. Selection could favor simpler layouts. The response was to audit conversion and improve the sampling frame before attributing differences to architecture.

**Revised benchmark, Phase 6.** External lanes used trimmed shape lengths, endpoint positions retained their fractions along the lane, and internal junction paths were retained. Distinct-road returns were distinguished from reversing along the same physical road. Reconstructed completed distances agreed within $10^{-6}$ m on included cases. This checks simulator accounting, not surveyed curb positions. The revised release included 3,288 runs, 462 two-load synthetic drawings, 57 real districts and 582 auxiliary records. Three development folds separated city groups from fitting and stopping.

The directed GNN scored 3.44 real service MAE, the CNN 3.47, CatBoost 3.57 and the numerical ANN 3.68. The GNN's city-bootstrap interval was 2.42–4.64 and the CNN's 2.46–4.67. A 0.03 point difference in estimates does not establish superiority. A paired contrast is required because predictions share cities. Different geometry conventions and eligible cities prevent direct comparison with Phase 5.

### Check whether better levels imply better changes

Phase 6C evaluated 58 separate synthetic reserve bases with 76 matched design pairs. The directed GNN had change MAE 0.664. Its 0.067-point advantage over CatBoost had paired 95% interval [−0.018, +0.166]. This missed both the 0.10 improvement margin and the 0.50 absolute target. Static routing had a 0.048-point advantage over the GNN, also uncertain. This closed synthetic comparison supplies no independent confirmation on real streets.

The real development errors suggested a specific mechanism. A standstill required vehicles still active, every active vehicle halted after the additional 1,800 s and no arrival during the extension. Of 57 districts, 47 had no standstill in either high-load repeat, four had one and six had two. GNN heavy-load MAE was 2.62, 12.18 and 19.77 respectively. The ten affected districts contributed 60.3% of weighted GNN heavy-load error. The one-event group had an average 26.66-point gap between repeat scores. These groups are defined by outcomes and cannot be used to screen cases before prediction.

Phase 6D examined robustness to junction construction and new demand banks. Among four paired trials in Chennai the standstill count fell from four to one under the altered junction geometry. In Doha all four remained standstills. Changing radius also changes connector lengths, occupancy and possible turning speeds. The experiment therefore cannot identify a single physical cause. It supports retaining the network conversion convention as part of the target definition and checking whether queues can be predicted from geometry.

## 5. Test congestion mechanisms

For an approach with queue $q_t$, arrivals $a_t$ and discharge $d_t$, conservation gives $q_{t+1}=q_t+a_t-d_t$. Discharge is bounded by available vehicles, junction capacity and receiving space downstream. A constrained receiver can therefore reduce flow on a different incoming street. The [link-based kinematic wave formulation](https://arxiv.org/abs/1208.5141) supplies physical motivation. Learned exposure terms are proxies for this mechanism.

**Phase 7.** The local-pressure model obtained heavy service MAE 5.753. Adding downstream exchange raised it to 5.866. The paired difference of +0.113 had a 95% interval of +0.031 to +0.219. The whole interval falls within the chosen practical tie region of ±0.25. That excludes the desired half-point gain for this implementation. It does not disprove physical spillback.

**Phase 8.** Aggregate counts do not identify spatial allocation. Write road counts as $q_e=Qp_e$ for total $Q>0$ and allocation probabilities $p_e$. Under a Poisson count model with fitted total $\hat Q$ and proportions $\hat p_e$, the negative log likelihood up to constants is

$$\hat Q-Q\log\hat Q-\sum_e q_e\log\hat p_e.$$

The first two terms depend on total scale. The third depends on allocation and vanishes for an empty target. This decomposition explains how localization can improve without reliable counts. With location supervision the busiest predicted 5% of roads captured 59.43% of queued vehicles versus 47.03%. Mean absolute queue-count error rose from 123.07 to 144.31 vehicles. Heavy service MAE rose from 5.873 to 6.624. The auxiliary metric and the design decision diverged. This motivated testing actual changes to drawings at multiple scales.

## 6. Compare representations on a common multiscale panel

A boosted ensemble adds trees to correct residuals, $f_m(x)=f_{m-1}(x)+\eta h_m(x)$. Thresholds readily express interactions among supplied measurements. A strong result can reflect the feature representation as well as the learner. [Prokhorenkova et al.](https://arxiv.org/abs/1706.09516) describe CatBoost. C1 uses numerical features, so categorical encoding is not the explanation for its performance here.

The numerical control uses area, request count, density, four journey indicators, frame width, two anchor coordinates and domain diameter. Two static routing estimates are supplied separately. C1 uses two independent banks of 1,024 probes. Let $s,c$ be static service and completion as fractions. Define $L(z)=\operatorname{logit}(\operatorname{clip}(z,0.02,0.98))$. With learned corrections $\alpha,\beta$,

$$\hat C=\sigma(L(c)+\beta),\quad
\hat S=\hat C\,\sigma(L(s/\max(c,10^{-6}))+\alpha).$$

This enforces $0\le\hat S\le\hat C\le1$. The tree predicts residuals directly. If its raw service exceeds completion, the least-squares projection onto the boundary replaces both values by their arithmetic mean before clipping. These readouts encode different assumptions.

The CNN receives spatially rasterized roads. Convolution shares weights across physical neighborhoods, including nearby disconnected roads. The GNN aggregates messages over directed relationships. A generic layer has the form $h'_i=\phi(h_i,\sum_{j\in N(i)}\psi(h_i,h_j,e_{ji}))$. Two streets far apart on the grid can be connected by a route, while an apparent crossing may be grade-separated. Aggregation can also discard distinctions among neighborhoods. See [Xu et al.](https://arxiv.org/abs/1810.00826) and [Yehudai et al.](https://arxiv.org/abs/2010.08853) on expressiveness and size transfer. Neither predicts the winning model here.

**C1.** Cross four model families with three training sources. The frozen comparison contains 96 real and 109 synthetic training drawings. Every crop and whole footprint inherits its city group. Each synthetic base has one vote. For group $g$, first average absolute errors over endpoint loads and then drawings. The real MAE is the mean over real groups. Pooled MAE weights each group equally. The equal-source statistic is $(E_\mathrm{real}+E_\mathrm{synthetic})/2$. This distinction changes the winner.

The real-trained numerical ANN led real service at 2.13 and completion at 3.54. Mixed training gave 2.21 and 4.33. For service the paired improvement was −0.08 with interval [−0.53, +0.33]. For completion it was −0.79 [−1.44, −0.24]. The mixed GNN led pooled service at 2.16, while the mixed numerical ANN led equal-source service at 2.28. Adding data changes sample size as well as composition. These are single-seed development comparisons. Reusing validation cities for stopping and design choices prevents treating the estimates as independent confirmation.

## 7. Challenge the model with whole cities and road edits

![C1 source transfer and four-footprint service errors](../results/transfer.svg)

For the mixed numerical ANN, averaging the low and high errors gives $(1.92+10.94)/2=6.43$. For the real-trained GNN the corresponding errors are 0.73 and 21.62. Selecting on light traffic alone would reverse their order. All four footprints contribute to this comparison. The two-footprint column in the [development table](../results/tables.md#c1-source-transfer) uses a smaller population.

![Two simulated changes per closure and the real-trained numerical prediction](../results/edits.svg)

In Chișinău both simulated changes are positive, yet they differ by 19.95 points. The negative prediction disagrees with each repeat separately. In Riga the direction agrees, but the estimated magnitude depends strongly on the repeat. These are three paired cases with two draws each. The observed ranges do not provide population confidence intervals.

The original whole-city panel contained two footprints. On the expanded four-city panel the mixed numerical model had 1.92 light and 10.94 heavy service MAE, averaging 6.43. The real-trained numerical model averaged 7.08. The larger validation footprints differed in size, demand and journey pattern. Four cities cannot separate these effects. The difference from 2.13 on the broader panel is a warning against using a crop-dominated average to certify a city.

For a parent drawing $G$ and variant $G'$, define the change as edited minus original. Matching the request bank across designs gives

$$\operatorname{Var}(Y'-Y)=\operatorname{Var}(Y')+\operatorname{Var}(Y)-2\operatorname{Cov}(Y',Y).$$

Pairing helps when covariance is positive. It does not remove sensitivity to which trips were drawn. See [Pearce et al. on common random numbers](https://arxiv.org/abs/1910.09259). With just two independent paired effects $d_1,d_2$, the estimated standard error is $|d_1-d_2|/2$ with one degree of freedom. Report both values before drawing conclusions about direction.

The numerical model has a structural limitation. Hold the context and static completion fixed. Then $\alpha,\beta,\hat C$ are fixed. In the unclipped interior, writing $r=s/c$ and $v=\sigma(L(r)+\alpha)$ gives $\partial\hat S/\partial s=\hat C v(1-v)/(c r(1-r))>0$. Clipping adds flat regions. The model cannot predict a gain when only static service falls under these conditions. This is a testable constraint on this readout, not a claim about every neural network.

Of 30 planned modifications, 29 were comparable. A high-load Chișinău closure improved simulated service by 4.61 and 24.56 points, while the model predicted −1.80. Yerevan lost 6.37 and 13.33 points against a prediction of −0.08. Riga lost 0.11 and 2.21 points against −0.09. A road edit can redistribute competing traffic even for travelers who keep their routes. These comparisons do not establish the causal mechanism or justify any real closure.

**Conclusion.** Retain the numerical control for expected scores within represented conditions. Test any future interaction model on matched edits with the same absolute examples and a separate comparison of change supervision. Report heavy-load and whole-city errors independently. The two-point target for both service and completion remains unmet. No study here establishes field accuracy or reliable automatic design recommendations.
