# Group 183 — Multi-Armed Bandit: Credit-Card Fraud Investigation

## Executive summary

The task was modeled as a stationary investigation-scheduling bandit using 555,719 transactions, 14 merchant categories, 42 valid arms, and 5 independent runs of 50,000 rounds per strategy. Greedy had the highest mean reward (47,020.80) and the lowest mean pseudo-regret (38.59) in this seeded dataset. The result is dataset- and seed-specific.

## Problem formulation

Each pull allocates one investigation to an amount-cluster/category segment and reveals a binary fraud outcome. There is no evolving state that controls future transition dynamics, so a sequential MDP is unnecessary. This is not transaction classification: the objective is to schedule investigation effort toward segments with higher empirical fraud probability.

For arm *k*, the environment samples a transaction uniformly with replacement and returns reward +1 for fraud and 0 otherwise. The policy updates its sample-average estimate after each observation: `Q(k) ← Q(k) + (R − Q(k))/N(k)`, with the current pull included in `N(k)`. The empirical `μₖ` values are environment/evaluation data only and are not provided to learning policies. Pseudo-regret is `Σ(μ* − μ_selected)`; it is not calculated from realized rewards.

## Data preparation and privacy

Only `amt`, `category`, and `is_fraud` were loaded from the source. The index and all identifying or unrelated fields were excluded. The privacy-safe processed table contains only transaction amount, amount cluster, merchant category, fraud label, and arm index. The original CSV was not modified. 0 rows were removed for missing or invalid values.

Amounts were discretized with quantile cuts. The requested and actual cluster counts were 3 and 3; duplicate cuts did not reduce the count. The cut edges were `[1.0, 20.89, 70.41, 22768.11]`. Categories were encoded from zero in sorted order; arm index is `cluster_index × M + category_index`, with `M=14`. All 42 nonempty arms were retained.

### First 10 privacy-safe processed rows

| Transaction amount | Amount cluster | Merchant category | Fraud label | Arm index |
| --- | --- | --- | --- | --- |
| 2.86 | 0 | personal_care | 0 | 10 |
| 29.84 | 1 | personal_care | 0 | 24 |
| 41.28 | 1 | health_fitness | 0 | 19 |
| 60.05 | 1 | misc_pos | 0 | 23 |
| 3.19 | 0 | travel | 0 | 13 |
| 19.55 | 0 | kids_pets | 0 | 7 |
| 133.93 | 2 | health_fitness | 0 | 33 |
| 10.37 | 0 | personal_care | 0 | 10 |
| 4.37 | 0 | shopping_pos | 0 | 12 |
| 66.54 | 1 | food_dining | 0 | 15 |

### Amount-cluster ranges

| Cluster | Observed amount range |
| --- | --- |
| 0 | [1.00, 20.89) |
| 1 | [20.89, 70.41) |
| 2 | [70.41, 22,768.11] |

### Transaction counts and empirical fraud probabilities by arm

These probabilities are reported for evaluation and environment definition; they are hidden from all policies.

| Arm | Cluster | Category index | Merchant category | Transactions | Frauds | μₖ |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | entertainment | 11,445 | 0 | 0.000000 |
| 1 | 0 | 1 | food_dining | 13,153 | 0 | 0.000000 |
| 2 | 0 | 2 | gas_transport | 153 | 144 | 0.941176 |
| 3 | 0 | 3 | grocery_net | 1,030 | 41 | 0.039806 |
| 4 | 0 | 4 | grocery_pos | 36 | 0 | 0.000000 |
| 5 | 0 | 5 | health_fitness | 10,701 | 32 | 0.002990 |
| 6 | 0 | 6 | home | 13,023 | 0 | 0.000000 |
| 7 | 0 | 7 | kids_pets | 11,153 | 43 | 0.003855 |
| 8 | 0 | 8 | misc_net | 15,558 | 0 | 0.000000 |
| 9 | 0 | 9 | misc_pos | 18,475 | 39 | 0.002111 |
| 10 | 0 | 10 | personal_care | 14,679 | 27 | 0.001839 |
| 11 | 0 | 11 | shopping_net | 26,822 | 0 | 0.000000 |
| 12 | 0 | 12 | shopping_pos | 34,129 | 0 | 0.000000 |
| 13 | 0 | 13 | travel | 14,897 | 40 | 0.002685 |
| 14 | 1 | 0 | entertainment | 13,702 | 0 | 0.000000 |
| 15 | 1 | 1 | food_dining | 16,844 | 0 | 0.000000 |
| 16 | 1 | 2 | gas_transport | 38,494 | 10 | 0.000260 |
| 17 | 1 | 3 | grocery_net | 14,362 | 0 | 0.000000 |
| 18 | 1 | 4 | grocery_pos | 8,663 | 0 | 0.000000 |
| 19 | 1 | 5 | health_fitness | 13,847 | 20 | 0.001444 |
| 20 | 1 | 6 | home | 20,931 | 0 | 0.000000 |
| 21 | 1 | 7 | kids_pets | 23,854 | 22 | 0.000922 |
| 22 | 1 | 8 | misc_net | 3,875 | 0 | 0.000000 |
| 23 | 1 | 9 | misc_pos | 8,805 | 16 | 0.001817 |
| 24 | 1 | 10 | personal_care | 14,604 | 43 | 0.002944 |
| 25 | 1 | 11 | shopping_net | 3,719 | 0 | 0.000000 |
| 26 | 1 | 12 | shopping_pos | 3,408 | 0 | 0.000000 |
| 27 | 1 | 13 | travel | 148 | 0 | 0.000000 |
| 28 | 2 | 0 | entertainment | 14,957 | 59 | 0.003945 |
| 29 | 2 | 1 | food_dining | 9,271 | 54 | 0.005825 |
| 30 | 2 | 2 | gas_transport | 17,723 | 0 | 0.000000 |
| 31 | 2 | 3 | grocery_net | 4,034 | 0 | 0.000000 |
| 32 | 2 | 4 | grocery_pos | 43,854 | 485 | 0.011059 |
| 33 | 2 | 5 | health_fitness | 12,126 | 0 | 0.000000 |
| 34 | 2 | 6 | home | 18,391 | 67 | 0.003643 |
| 35 | 2 | 7 | kids_pets | 13,685 | 0 | 0.000000 |
| 36 | 2 | 8 | misc_net | 7,934 | 267 | 0.033653 |
| 37 | 2 | 9 | misc_pos | 7,294 | 17 | 0.002331 |
| 38 | 2 | 10 | personal_care | 10,044 | 0 | 0.000000 |
| 39 | 2 | 11 | shopping_net | 11,238 | 506 | 0.045026 |
| 40 | 2 | 12 | shopping_pos | 12,254 | 213 | 0.017382 |
| 41 | 2 | 13 | travel | 2,404 | 0 | 0.000000 |

The maximum empirical arm probability was μ* = 0.941176. Optimal arm(s): 2. All ties at the maximum are counted in optimal-arm pull percentages.

## Policies and experiment settings

- **Uniform:** sample a valid arm uniformly beginning on round one.
- **Greedy:** pull every valid arm once in seeded random order, then select a maximum estimated-value arm.
- **Epsilon-greedy:** ε = 0.01, 0.05, and 0.10; every valid arm is pulled once before exploitation/exploration.
- **UCB:** `Q(k) + c√(ln(t)/N(k))` using pre-selection estimates/counts; c = 2 and 4. Every valid arm is initialized once.

Group configuration: G=183, `random.seed(183)`, and `numpy.random.seed(183)`. Each configuration ran 5 independent streams for 50,000 rounds including initialization. The loop uses zero-based indices t=0,…,49,999; for initialized policies, rounds t=0,…,41 pull each arm once, and UCB is first evaluated at t=42 using ln(t+1), the 1-based round count. UCB counts and estimates are read before the current selection. Seed schedule: `group*100000 + config_index*1000 + run_index*37 + 1`. Estimates/counts and environment counts reset before each independent run. Ties were broken uniformly at random. Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, Pillow 13.0.0.

## Results

| Strategy | Mean final cumulative reward | Mean final cumulative pseudo-regret | Pulls to any optimal arm |
| --- | --- | --- | --- |
| Uniform | 1,347.60 | 45,710.30 | 2.40% |
| Greedy | 47,020.80 | 38.59 | 99.92% |
| Epsilon-greedy 0.01 | 46,572.40 | 488.43 | 98.96% |
| Epsilon-greedy 0.05 | 44,755.60 | 2,316.32 | 95.05% |
| Epsilon-greedy 0.1 | 42,373.40 | 4,660.71 | 90.05% |
| UCB c=2 | 45,280.40 | 1,794.77 | 96.17% |
| UCB c=4 | 40,406.20 | 6,660.01 | 85.78% |

![Mean cumulative reward by round](outputs/mab/mab_mean_reward.png)

![Mean cumulative pseudo-regret by round](outputs/mab/mab_mean_pseudo_regret.png)

### Interpretation

Greedy achieved both the highest mean final reward (47,020.80) and lowest mean final pseudo-regret (38.59). It identified the maximum-risk segment (arm 2: cluster 0, gas_transport; μ=0.941176) and allocated 99.92% of pulls to an optimal arm. Uniform allocation spent most pulls on lower-risk segments. Here the seeded initialization exposed a highly informative segment early, which let Greedy perform very well. Greedy can fail when fraud is rare: an early zero can suppress a truly risky arm while a lucky arm receives most later pulls. Increasing epsilon consumed more rounds on exploration and reduced reward in these runs. UCB with c=4 explored more broadly and had greater regret than c=2 in this dataset.

If fraud probabilities change over time, stationary sample averages may lag behind the current rates. Fixed epsilon continues to explore; Greedy and ordinary UCB may need discounted estimates, sliding windows, or change detection to adapt.

## Reproducibility and artifacts

- Complete executable implementation and generated tables/figures: [`Python notebooks consolidated/Team_183_MAB.ipynb`](Python%20notebooks%20consolidated/Team_183_MAB.ipynb).
- Privacy-safe processed data: [`outputs/mab/processed_fraud_safe.csv`](outputs/mab/processed_fraud_safe.csv).
- Arm statistics: [`outputs/mab/arm_statistics.csv`](outputs/mab/arm_statistics.csv).
- Strategy table and learning-curve series: `outputs/mab/mab_comparison.csv` and `outputs/mab/mab_mean_curves.csv`. The standalone modular implementation is in [`Modular Project/src/mab.py`](Modular%20Project/src/mab.py) and [`Modular Project/src/plots.py`](Modular%20Project/src/plots.py).

## Lab evidence

Local execution was used for these results. A genuine Prayogshala execution timestamp, VM ID, and timestamped screenshots remain required; no virtual-lab run is claimed.
