# JLWR Method Notes

This document summarizes how the code implements the JLWR pipeline and notes the concrete defaults chosen for details left open in the paper.

## Candidate generation

HCR and PRR each propose one eligible leader. For each leader, JLWR builds two ranked shortlists of up to five eligible workers after excluding that leader from the worker pool (a person can still take different roles on different plans):

| Index | Name | Leader | Worker scores |
| --- | --- | --- | --- |
| 0 | `a00` | HCR | Base HCR |
| 1 | `a01` | HCR | HCR + HCR-leader correction |
| 2 | `a10` | PRR | Base HCR |
| 3 | `a11` | PRR | HCR + PRR-leader correction |

All four indices are kept even when two candidates contain the same leader and worker set. Revision checks compare leader identity and worker set membership (so reordering the same five workers under the same leader does not count as a change), while the rank order still determines Worker NDCG@5.

For a proposed leader, let $n$ be the number of distinct fitting task groups with at least one nonempty roster under that leader. Let $L_G = \log(P_G / a_w)$ and $L_Q = \log(P_Q / P_M)$ be the global and local log-probability ratios relative to the corresponding worker marginals. The co-assignment score is:

$$
C = \frac{n}{n+10}\frac{1}{2}\,\mathrm{clip}\!\left(\frac{L_G + L_Q}{2},\, 0,\, 2\right).
$$

When $n \ge 10$, each of the top 20 eligible workers under the base HCR ranking receives the additive correction $0.75\,\sigma\,C\,\mathrm{ESS}/(\mathrm{ESS}+3)$, where $\sigma$ is the standard deviation of base scores over eligible workers (excluding the leader) and $\mathrm{ESS} = (\sum_j r_j)^2 / \sum_j r_j^2$ is the effective sample size of matching local retrieval weights (0 if none match).

## Candidate features

Each candidate vector has 185 dimensions:

| Columns (0-based) | Symbol | Contents |
| --- | --- | --- |
| `0:47` | $f_i$ | 47 plan-level numerical features (rank gaps, historical support, shortlist overlaps, leader diagnostics) |
| `47:55` | $c_{ia}$ | Leader cosine, mean/min worker cosine, mean/min pair cosine, and 3 binary history-availability flags |
| `55:183` | $v_{\mathrm{graph}}$ | Mean of available 128-dim role-specific Node2Vec vectors for the leader and shortlisted workers |
| `183:185` | $b, c$ | Leader-source flag (`0` HCR, `1` PRR) and worker-ranking flag (`0` base, `1` corrected) |

In the bipartite collaboration graph, a person who has served as both leader and worker has separate leader and worker nodes. Missing nodes and `-1` worker padding are ignored when averaging; if no team member appears in the graph, $v_{\mathrm{graph}}$ is the zero vector. History availability for revision gating is read from the three binary flags in $c_{ia}$ (so a matched record with zero cosine similarity still counts as available history).

Each ensemble member fits its own feature standardizer on its fitting groups and clips standardized inputs to `[-5, 5]`. Both the worker recall head and the preference head take the 185-dim vector above. The conditional leader classifier takes 307 inputs: the 47 shared features, leader similarity and availability for both proposals, and one 128-dim vector per branch (averaging that branch's base and corrected team embeddings). All neural heads use a single hidden layer of 16 `tanh` units.

## Fitting and selection stages

**Initial Joint Allocator (IJA).** When HCR and PRR propose different leaders, IJA provisionally selects PRR if its predicted leader-hit probability is higher than HCR's and its estimated base joint utility exceeds HCR's by more than `0.002`. Within each branch, the leader-adjusted shortlist is selected if it changes the worker set and its predicted recall gain exceeds `0.002`. Next, five group-bootstrap ridge regressors predict the PRR-minus-HCR utility gap for the chosen shortlist pair. A leader switch passes the ensemble check if at least four regressors favor the switch by more than `0.002` and the directional mean exceeds `0.002` plus the sample standard deviation. Switching from HCR to PRR additionally requires local neighborhood support (`local_net - 2 * local_uncertainty > 0.002`), computed over up to 32 nearest fitting-group centroids with two pseudo-groups at `+0.5` and `-0.5`. The bundled allocator uses a multinomial linear leader classifier and ridge regressors; external predictors can be passed directly to `jlwr.reference.ija_reference`.

**Conditional utility heads.** Five models estimate $q_i(a) = p_i(a)\hat{r}_i(a)$. During training, the leader classifier uses three classes (null, HCR, PRR); if both proposals match the recorded leader, the likelihood sums the HCR and PRR class probabilities. At inference, identical HCR and PRR proposals receive that same summed probability in both branches. Leader NLL uses all training plans with group-balanced weights; conditional worker-recall MSE uses observed-roster plans where the candidate leader hits; joint-utility MSE covers all four candidates on observed-roster plans against $H_i(a)R_i(a)$. Weight regularization adds `0.1 * mean(theta^2)`.

**Utility-Driven Reference Selector (URS).** Starting from the IJA choice $d_i^F$, each of the five conditional models computes the gain $q_i(a) - q_i(d_i^F)$ if the leader is unchanged, or $q_i(a) - \rho\,q_i(d_i^F)$ ($\rho \ge 1$) if the leader changes. A candidate qualifies if it changes the leader or worker set, both teams have historical support, at least four models predict a positive gain, and the mean gain minus calibrated dispersion penalty exceeds the URS cutoff. URS picks the highest-scoring eligible candidate or keeps $d_i^F$, producing the reference $d_i$.

**Preference ensemble and final gate.** On each observed-roster plan, the four candidates form 12 ordered pairs $(a, a')$. Pairs with utility gap $\Delta = U_i(a) - U_i(a')$ receive weight proportional to the plan's group weight times $|\Delta|/12$ (tied pairs get zero weight) and hinge loss $\max(0, 1 - \mathrm{sign}(\Delta)[v(a) - v(a')])$. The loss is normalized by total pair weight and regularized by `mean(theta^2)`. In this release, the five preference heads are trained on group bootstraps drawn from five disjoint pools of observed-roster training groups. Both conditional and preference ensembles default to 600 AdamW updates at learning rate `0.003`.

At inference, each preference head computes $t_i^{(m)}(a) = v_m(a) - v_m(d_i)$ and aggregates $S_i(a) = \bar{t}_i(a) - \kappa s_i(a)$. A candidate qualifies if it alters the leader or worker set, both teams have historical support, at least four heads give $t_i^{(m)}(a) > 0$, and $S_i(a) > \tau$. JLWR returns the eligible candidate with the largest $S_i(a)$ (breaking ties by candidate index), or retains $d_i$ if none qualify.

## Split protocol and metrics

The outer split picks the valid chronological cutoff closest to 80/20 by task-group count without splitting any group or allowing temporal overlap. In ranker-score mode, Node2Vec is fitted once on the earliest training block and kept fixed across later folds, calibration, and testing, while the retrieval bank grows forward across blocks. Calibration selects the final gate policy by maximizing mean group gain over URS minus its standard error across observed-roster calibration groups, requiring a criterion strictly above `1e-12` to enable revision.

Leader Hit@1 is scored on all test plans. Worker Recall@5, Worker NDCG@5, and Joint@5 are scored on test plans with nonempty recorded rosters. Recall divides by the full recorded roster size (even when larger than 5), Joint@5 equals `Hit@1 * Recall@5`, and NDCG@5 normalizes by an ideal ranking of length `min(5, |W_i|)`. Each metric is averaged within each eligible group and then macro-averaged across groups as a percentage.

## Local GBG defaults

`GradientBoostedGating` trains three LightGBM regressors on the 47 numerical features over observed-roster training plans to predict utility gains of `a01`, `a10`, and `a11` over `a00`. Because the paper does not fix the boosting hyperparameters, the bundled trainer uses equal group weights, 100 boosting rounds, and a gain cutoff of `0.002`. To score an externally trained GBG model, pass `gbg_choice` or full team predictions.
