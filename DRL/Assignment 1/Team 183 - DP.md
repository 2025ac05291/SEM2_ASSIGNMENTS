# Group 183 — Dynamic Programming: Inventory Management

## Executive summary

Two independent finite-horizon inventory MDPs were solved for Asus Z10PE-D16 WS, Crucial. Value Iteration (VI) and Policy Iteration (PI) produced matching values and policies for both products under the tested tie rule. The model used 100 shared demand trajectories for policy comparison; the mean total costs were 134,131.40 and 191,261.00, respectively.

## Data preparation and product selection

The dataset fields were mapped as follows: `ProductName` → Product, `OrderItemQuantity` → Quantity Ordered, `PerUnitPrice` → Cost per Unit, and `OrderDate` was parsed as the usable date field with format `%d-%b-%y`. The date range was 2013-06-21 through 2017-11-01, covering 25 observed calendar months. All mapped dates parsed successfully; missing demand values: 0; missing cost values: 0.

Demand was summed by product and month; monthly average unit cost was computed over observed rows. Missing demand values would be filled with zero, while missing costs would use the product median. In the 12-month model horizon, absent product-month observations were assigned zero demand and their cost was carried from the nearest observed product-month. Product selection used `random.Random(183)` to sample without replacement from the sorted product list; selected names were then sorted for display. Each product was modeled independently, with no shared warehouse capacity or budget.

The model horizon is the latest 12 contiguous calendar months present: 2016-12 through 2017-11.

### Monthly demand and average unit cost

| Product | Month | Monthly demand | Average unit cost |
| --- | --- | --- | --- |
| Asus Z10PE-D16 WS | 2016-12 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-01 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-02 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-03 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-04 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-05 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-06 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-07 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-08 | 134.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-09 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-10 | 0.00 | 704.99 |
| Asus Z10PE-D16 WS | 2017-11 | 0.00 | 704.99 |
| Crucial | 2016-12 | 210.00 | 494.47 |
| Crucial | 2017-01 | 0.00 | 494.47 |
| Crucial | 2017-02 | 0.00 | 494.47 |
| Crucial | 2017-03 | 0.00 | 494.47 |
| Crucial | 2017-04 | 0.00 | 494.47 |
| Crucial | 2017-05 | 0.00 | 494.47 |
| Crucial | 2017-06 | 0.00 | 494.47 |
| Crucial | 2017-07 | 0.00 | 494.47 |
| Crucial | 2017-08 | 0.00 | 494.47 |
| Crucial | 2017-09 | 0.00 | 494.47 |
| Crucial | 2017-10 | 0.00 | 494.47 |
| Crucial | 2017-11 | 0.00 | 494.47 |

## Inventory MDP

State is `(month i, opening inventory a)` for i=1,…,12; month 13 is terminal with value zero. Inventory and order quantities lie on multiples of Δ. Feasible action x satisfies `0 ≤ x ≤ min(Xmax, C − a)`. Capacity is twice the maximum observed monthly demand, Xmax is the floor-to-Δ multiple of the ceiling of 75% of average monthly demand, initial inventory is 50% of average monthly demand rounded to the nearest multiple, and demand outcomes are rounded to the nearest multiple. Δ=10 unless a capacity or order bound would round to zero, in which case Δ is reduced as needed. Values use Python nearest rounding (ties to even).

For nominal demand dᵢ, low/normal/high demand is 0.8dᵢ/dᵢ/1.2dᵢ with probabilities 0.2/0.6/0.2; identical rounded outcomes have their probabilities combined. Transition: `a′ = max(0, a + x − w)`. Ending inventory `I=max(0,a+x−w)`, unmet demand `U=max(0,w−a−x)`, holding rate `hᵢ=0.05cᵢ`, and shortage penalty `pᵢ=2cᵢ`. Immediate cost is `cᵢx + hᵢI + pᵢU`; reward is negative cost, γ=1.

### Product parameters

| Product | Capacity C | Initial inventory | Xmax | Δ | Average monthly demand | Maximum monthly demand |
| --- | --- | --- | --- | --- | --- | --- |
| Asus Z10PE-D16 WS | 261 | 9 | 9 | 9 | 11.17 | 134.00 |
| Crucial | 420 | 10 | 10 | 10 | 17.50 | 210.00 |

Asus Z10PE-D16 WS uses Δ=9 because Δ=10 would round the Xmax bound to zero; Crucial uses Δ=10. Capacity and Xmax are rounded down to multiples of Δ. These selected product histories are sparse: each has a single nonzero monthly demand in the chosen horizon.

## Environment checks

The following checks were computed against the transition model, including the assignment’s expected immediate reward example.

| Case | Expected reward | Next inventory | Unmet demand |
| --- | --- | --- | --- |
| assignment example | -8,460.00 | — | — |
| shortage at zero inventory | -20,000.00 | 0.0 | 100.0 |
| remaining inventory after demand | -8,150.00 | 30.0 | 0.0 |

For the assignment example, opening inventory=50, order=80, unit cost=100, holding cost=5, shortage penalty=200, and demand outcomes 100/120/140 with probabilities 0.2/0.6/0.2 yield expected immediate reward −8,460.

## Value Iteration and Policy Iteration

VI starts from zero, applies synchronous Bellman optimality updates over all nonterminal states/actions, keeps terminal values zero, and stops when the maximum absolute value change is below θ=10⁻³. PI starts with a feasible zero-order policy, alternates iterative policy evaluation and improvement, uses the same tolerance, and stops when the policy is stable. Both use deterministic smallest-order tie-breaking.

| Product | Algorithm | Bellman/evaluation sweeps | PI improvements | Runtime (s) | Final VI change | Optimal initial-state value |
| --- | --- | --- | --- | --- | --- | --- |
| Asus Z10PE-D16 WS | VI | 13 | — | 0.0572 | 0.000000 | -134,512.09 |
| Asus Z10PE-D16 WS | PI | 32 | 3.0 | 0.0738 | — | -134,512.09 |
| Crucial | VI | 13 | — | 0.0831 | 0.000000 | -192,843.30 |
| Crucial | PI | 15 | 2.0 | 0.0529 | — | -192,843.30 |

### VI-versus-PI comparison table

The following table combines the metrics explicitly requested for the algorithm comparison. “Sweeps” is VI Bellman sweeps for VI and total policy-evaluation sweeps for PI. Wall-clock runtimes are from the recorded modular run and may change across machines.

| Product | Algorithm | Bellman/evaluation sweeps | PI improvement iterations | Runtime (s) | Optimal initial-state value | Mean total cost | Mean unmet demand | Fulfillment |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Asus Z10PE-D16 WS | VI | 13 | — | 0.0565 | -134,512.09 | 134,131.40 | 44.73 | 66.80% |
| Asus Z10PE-D16 WS | PI | 32 | 3.0 | 0.0721 | -134,512.09 | 134,131.40 | 44.73 | 66.80% |
| Crucial | VI | 13 | — | 0.0833 | -192,843.30 | 191,261.00 | 188.40 | 9.60% |
| Crucial | PI | 15 | 2.0 | 0.0533 | -192,843.30 | 191,261.00 | 188.40 | 9.60% |

### Generated convergence and state heatmaps

**Asus Z10PE-D16 WS — convergence**

![Asus Z10PE-D16 WS VI and PI convergence](outputs/dp/Asus%20Z10PE-D16%20WS_convergence.png)

**Asus Z10PE-D16 WS — optimal order quantity by month and opening inventory**

![Asus Z10PE-D16 WS optimal order heatmap](outputs/dp/Asus%20Z10PE-D16%20WS_order.png)

**Asus Z10PE-D16 WS — optimal state value by month and opening inventory**

![Asus Z10PE-D16 WS optimal value heatmap](outputs/dp/Asus%20Z10PE-D16%20WS_value.png)

**Crucial — convergence**

![Crucial VI and PI convergence](outputs/dp/Crucial_convergence.png)

**Crucial — optimal order quantity by month and opening inventory**

![Crucial optimal order heatmap](outputs/dp/Crucial_order.png)

**Crucial — optimal state value by month and opening inventory**

![Crucial optimal value heatmap](outputs/dp/Crucial_value.png)

## Policy evaluation

VI and PI were tested on the exact same 100 demand trajectories for each product, using common random numbers and seed 183. Fulfillment is fulfilled units divided by total demand × 100; it would be reported as N/A if total demand were zero. Total demand is positive for both products.

| Product | Algorithm | Mean purchasing cost | Mean holding cost | Mean shortage cost | Mean total cost | Mean unmet demand | Fulfillment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Asus Z10PE-D16 WS | VI | 57,104.19 | 13,958.80 | 63,068.41 | 134,131.40 | 44.73 | 66.80% |
| Asus Z10PE-D16 WS | PI | 57,104.19 | 13,958.80 | 63,068.41 | 134,131.40 | 44.73 | 66.80% |
| Crucial | VI | 4,944.70 | 0.00 | 186,316.30 | 191,261.00 | 188.40 | 9.60% |
| Crucial | PI | 4,944.70 | 0.00 | 186,316.30 | 191,261.00 | 188.40 | 9.60% |

### Ordering-pattern interpretation

The selected demand histories are sparse, and the known monthly demand profile matters. For Asus Z10PE-D16 WS, nominal demand is 134 units in month 9 (August 2017) and zero in the preceding months; the policy orders up to Xmax=9 in earlier months to build stock because the per-month order cap prevents waiting until month 9 to accumulate enough inventory. For Crucial, nominal demand is 210 units in month 1 (December 2016), but initial inventory plus the month-1 Xmax=10 order is far below demand, so shortage is unavoidable; the policy orders zero in later zero-demand months. These explanations are for the nominal forecast; realized low/normal/high demand is stochastic.

## Shortage-penalty sensitivity

For Asus Z10PE-D16 WS, VI was recomputed with shortage penalty 5× purchase cost. The order policy changed in 0 of 360 nonterminal states. The selected demand series is sparse, and maximum order is constrained; in this case, the larger penalty did not alter the feasible optimal orders.

![Order heatmap with five-times shortage penalty](outputs/dp/Asus%20Z10PE-D16%20WS_order_shortage5.png)

## Full state value function and ordering policy

The table below includes all 876 nonterminal product/month/opening-inventory states, with VI and PI order quantities and values. It is included in full to make the policy auditable.

| Product | Month | Opening inventory | VI order | PI order | VI value | PI value |
| --- | --- | --- | --- | --- | --- | --- |
| Asus Z10PE-D16 WS | 1 | 0 | 9 | 9 | -144,663.948 | -144,663.948 |
| Asus Z10PE-D16 WS | 1 | 9 | 9 | 9 | -134,512.092 | -134,512.092 |
| Asus Z10PE-D16 WS | 1 | 18 | 9 | 9 | -124,360.236 | -124,360.236 |
| Asus Z10PE-D16 WS | 1 | 27 | 9 | 9 | -114,208.380 | -114,208.380 |
| Asus Z10PE-D16 WS | 1 | 36 | 9 | 9 | -106,848.284 | -106,848.284 |
| Asus Z10PE-D16 WS | 1 | 45 | 9 | 9 | -99,488.189 | -99,488.189 |
| Asus Z10PE-D16 WS | 1 | 54 | 9 | 9 | -92,128.093 | -92,128.093 |
| Asus Z10PE-D16 WS | 1 | 63 | 0 | 0 | -85,783.183 | -85,783.183 |
| Asus Z10PE-D16 WS | 1 | 72 | 0 | 0 | -79,755.519 | -79,755.519 |
| Asus Z10PE-D16 WS | 1 | 81 | 0 | 0 | -74,045.100 | -74,045.100 |
| Asus Z10PE-D16 WS | 1 | 90 | 0 | 0 | -68,651.926 | -68,651.926 |
| Asus Z10PE-D16 WS | 1 | 99 | 0 | 0 | -63,575.998 | -63,575.998 |
| Asus Z10PE-D16 WS | 1 | 108 | 0 | 0 | -58,817.316 | -58,817.316 |
| Asus Z10PE-D16 WS | 1 | 117 | 0 | 0 | -54,375.879 | -54,375.879 |
| Asus Z10PE-D16 WS | 1 | 126 | 0 | 0 | -50,251.687 | -50,251.687 |
| Asus Z10PE-D16 WS | 1 | 135 | 0 | 0 | -46,444.741 | -46,444.741 |
| Asus Z10PE-D16 WS | 1 | 144 | 0 | 0 | -47,459.927 | -47,459.927 |
| Asus Z10PE-D16 WS | 1 | 153 | 0 | 0 | -48,475.112 | -48,475.112 |
| Asus Z10PE-D16 WS | 1 | 162 | 0 | 0 | -49,490.298 | -49,490.298 |
| Asus Z10PE-D16 WS | 1 | 171 | 0 | 0 | -53,297.244 | -53,297.244 |
| Asus Z10PE-D16 WS | 1 | 180 | 0 | 0 | -57,104.190 | -57,104.190 |
| Asus Z10PE-D16 WS | 1 | 189 | 0 | 0 | -60,911.136 | -60,911.136 |
| Asus Z10PE-D16 WS | 1 | 198 | 0 | 0 | -64,718.082 | -64,718.082 |
| Asus Z10PE-D16 WS | 1 | 207 | 0 | 0 | -68,525.028 | -68,525.028 |
| Asus Z10PE-D16 WS | 1 | 216 | 0 | 0 | -72,331.974 | -72,331.974 |
| Asus Z10PE-D16 WS | 1 | 225 | 0 | 0 | -76,138.920 | -76,138.920 |
| Asus Z10PE-D16 WS | 1 | 234 | 0 | 0 | -79,945.866 | -79,945.866 |
| Asus Z10PE-D16 WS | 1 | 243 | 0 | 0 | -83,752.812 | -83,752.812 |
| Asus Z10PE-D16 WS | 1 | 252 | 0 | 0 | -87,559.758 | -87,559.758 |
| Asus Z10PE-D16 WS | 1 | 261 | 0 | 0 | -91,366.704 | -91,366.704 |
| Asus Z10PE-D16 WS | 2 | 0 | 9 | 9 | -148,470.894 | -148,470.894 |
| Asus Z10PE-D16 WS | 2 | 9 | 9 | 9 | -138,001.793 | -138,001.793 |
| Asus Z10PE-D16 WS | 2 | 18 | 9 | 9 | -127,532.691 | -127,532.691 |
| Asus Z10PE-D16 WS | 2 | 27 | 9 | 9 | -117,063.590 | -117,063.590 |
| Asus Z10PE-D16 WS | 2 | 36 | 9 | 9 | -106,594.488 | -106,594.488 |
| Asus Z10PE-D16 WS | 2 | 45 | 9 | 9 | -98,917.147 | -98,917.147 |
| Asus Z10PE-D16 WS | 2 | 54 | 9 | 9 | -91,239.806 | -91,239.806 |
| Asus Z10PE-D16 WS | 2 | 63 | 9 | 9 | -83,562.465 | -83,562.465 |
| Asus Z10PE-D16 WS | 2 | 72 | 0 | 0 | -77,217.555 | -77,217.555 |
| Asus Z10PE-D16 WS | 2 | 81 | 0 | 0 | -71,189.890 | -71,189.890 |
| Asus Z10PE-D16 WS | 2 | 90 | 0 | 0 | -65,479.471 | -65,479.471 |
| Asus Z10PE-D16 WS | 2 | 99 | 0 | 0 | -60,086.298 | -60,086.298 |
| Asus Z10PE-D16 WS | 2 | 108 | 0 | 0 | -55,010.370 | -55,010.370 |
| Asus Z10PE-D16 WS | 2 | 117 | 0 | 0 | -50,251.687 | -50,251.687 |
| Asus Z10PE-D16 WS | 2 | 126 | 0 | 0 | -45,810.250 | -45,810.250 |
| Asus Z10PE-D16 WS | 2 | 135 | 0 | 0 | -41,686.059 | -41,686.059 |
| Asus Z10PE-D16 WS | 2 | 144 | 0 | 0 | -42,383.999 | -42,383.999 |
| Asus Z10PE-D16 WS | 2 | 153 | 0 | 0 | -43,081.939 | -43,081.939 |
| Asus Z10PE-D16 WS | 2 | 162 | 0 | 0 | -43,779.879 | -43,779.879 |
| Asus Z10PE-D16 WS | 2 | 171 | 0 | 0 | -47,269.579 | -47,269.579 |
| Asus Z10PE-D16 WS | 2 | 180 | 0 | 0 | -50,759.280 | -50,759.280 |
| Asus Z10PE-D16 WS | 2 | 189 | 0 | 0 | -54,248.981 | -54,248.981 |
| Asus Z10PE-D16 WS | 2 | 198 | 0 | 0 | -57,738.681 | -57,738.681 |
| Asus Z10PE-D16 WS | 2 | 207 | 0 | 0 | -61,228.382 | -61,228.382 |
| Asus Z10PE-D16 WS | 2 | 216 | 0 | 0 | -64,718.082 | -64,718.082 |
| Asus Z10PE-D16 WS | 2 | 225 | 0 | 0 | -68,207.782 | -68,207.782 |
| Asus Z10PE-D16 WS | 2 | 234 | 0 | 0 | -71,697.483 | -71,697.483 |
| Asus Z10PE-D16 WS | 2 | 243 | 0 | 0 | -75,187.184 | -75,187.184 |
| Asus Z10PE-D16 WS | 2 | 252 | 0 | 0 | -78,676.884 | -78,676.884 |
| Asus Z10PE-D16 WS | 2 | 261 | 0 | 0 | -82,166.585 | -82,166.585 |
| Asus Z10PE-D16 WS | 3 | 0 | 9 | 9 | -152,595.085 | -152,595.085 |
| Asus Z10PE-D16 WS | 3 | 9 | 9 | 9 | -141,808.739 | -141,808.739 |
| Asus Z10PE-D16 WS | 3 | 18 | 9 | 9 | -131,022.392 | -131,022.392 |
| Asus Z10PE-D16 WS | 3 | 27 | 9 | 9 | -120,236.044 | -120,236.044 |
| Asus Z10PE-D16 WS | 3 | 36 | 9 | 9 | -109,449.698 | -109,449.698 |
| Asus Z10PE-D16 WS | 3 | 45 | 9 | 9 | -98,663.351 | -98,663.351 |
| Asus Z10PE-D16 WS | 3 | 54 | 9 | 9 | -90,668.764 | -90,668.764 |
| Asus Z10PE-D16 WS | 3 | 63 | 9 | 9 | -82,674.177 | -82,674.177 |
| Asus Z10PE-D16 WS | 3 | 72 | 9 | 9 | -74,679.591 | -74,679.591 |
| Asus Z10PE-D16 WS | 3 | 81 | 0 | 0 | -68,334.681 | -68,334.681 |
| Asus Z10PE-D16 WS | 3 | 90 | 0 | 0 | -62,307.016 | -62,307.016 |
| Asus Z10PE-D16 WS | 3 | 99 | 0 | 0 | -56,596.597 | -56,596.597 |
| Asus Z10PE-D16 WS | 3 | 108 | 0 | 0 | -51,203.424 | -51,203.424 |
| Asus Z10PE-D16 WS | 3 | 117 | 0 | 0 | -46,127.496 | -46,127.496 |
| Asus Z10PE-D16 WS | 3 | 126 | 0 | 0 | -41,368.813 | -41,368.813 |
| Asus Z10PE-D16 WS | 3 | 135 | 0 | 0 | -36,927.376 | -36,927.376 |
| Asus Z10PE-D16 WS | 3 | 144 | 0 | 0 | -37,308.071 | -37,308.071 |
| Asus Z10PE-D16 WS | 3 | 153 | 0 | 0 | -37,688.765 | -37,688.765 |
| Asus Z10PE-D16 WS | 3 | 162 | 0 | 0 | -38,069.460 | -38,069.460 |
| Asus Z10PE-D16 WS | 3 | 171 | 0 | 0 | -41,241.915 | -41,241.915 |
| Asus Z10PE-D16 WS | 3 | 180 | 0 | 0 | -44,414.370 | -44,414.370 |
| Asus Z10PE-D16 WS | 3 | 189 | 0 | 0 | -47,586.825 | -47,586.825 |
| Asus Z10PE-D16 WS | 3 | 198 | 0 | 0 | -50,759.280 | -50,759.280 |
| Asus Z10PE-D16 WS | 3 | 207 | 0 | 0 | -53,931.735 | -53,931.735 |
| Asus Z10PE-D16 WS | 3 | 216 | 0 | 0 | -57,104.190 | -57,104.190 |
| Asus Z10PE-D16 WS | 3 | 225 | 0 | 0 | -60,276.645 | -60,276.645 |
| Asus Z10PE-D16 WS | 3 | 234 | 0 | 0 | -63,449.100 | -63,449.100 |
| Asus Z10PE-D16 WS | 3 | 243 | 0 | 0 | -66,621.555 | -66,621.555 |
| Asus Z10PE-D16 WS | 3 | 252 | 0 | 0 | -69,794.010 | -69,794.010 |
| Asus Z10PE-D16 WS | 3 | 261 | 0 | 0 | -72,966.465 | -72,966.465 |
| Asus Z10PE-D16 WS | 4 | 0 | 9 | 9 | -157,036.523 | -157,036.523 |
| Asus Z10PE-D16 WS | 4 | 9 | 9 | 9 | -145,932.930 | -145,932.930 |
| Asus Z10PE-D16 WS | 4 | 18 | 9 | 9 | -134,829.338 | -134,829.338 |
| Asus Z10PE-D16 WS | 4 | 27 | 9 | 9 | -123,725.745 | -123,725.745 |
| Asus Z10PE-D16 WS | 4 | 36 | 9 | 9 | -112,622.152 | -112,622.152 |
| Asus Z10PE-D16 WS | 4 | 45 | 9 | 9 | -101,518.560 | -101,518.560 |
| Asus Z10PE-D16 WS | 4 | 54 | 9 | 9 | -90,414.967 | -90,414.967 |
| Asus Z10PE-D16 WS | 4 | 63 | 9 | 9 | -82,103.135 | -82,103.135 |
| Asus Z10PE-D16 WS | 4 | 72 | 9 | 9 | -73,791.303 | -73,791.303 |
| Asus Z10PE-D16 WS | 4 | 81 | 9 | 9 | -65,479.471 | -65,479.471 |
| Asus Z10PE-D16 WS | 4 | 90 | 0 | 0 | -59,134.561 | -59,134.561 |
| Asus Z10PE-D16 WS | 4 | 99 | 0 | 0 | -53,106.897 | -53,106.897 |
| Asus Z10PE-D16 WS | 4 | 108 | 0 | 0 | -47,396.478 | -47,396.478 |
| Asus Z10PE-D16 WS | 4 | 117 | 0 | 0 | -42,003.304 | -42,003.304 |
| Asus Z10PE-D16 WS | 4 | 126 | 0 | 0 | -36,927.376 | -36,927.376 |
| Asus Z10PE-D16 WS | 4 | 135 | 0 | 0 | -32,168.694 | -32,168.694 |
| Asus Z10PE-D16 WS | 4 | 144 | 0 | 0 | -32,232.143 | -32,232.143 |
| Asus Z10PE-D16 WS | 4 | 153 | 0 | 0 | -32,295.592 | -32,295.592 |
| Asus Z10PE-D16 WS | 4 | 162 | 0 | 0 | -32,359.041 | -32,359.041 |
| Asus Z10PE-D16 WS | 4 | 171 | 0 | 0 | -35,214.251 | -35,214.251 |
| Asus Z10PE-D16 WS | 4 | 180 | 0 | 0 | -38,069.460 | -38,069.460 |
| Asus Z10PE-D16 WS | 4 | 189 | 0 | 0 | -40,924.670 | -40,924.670 |
| Asus Z10PE-D16 WS | 4 | 198 | 0 | 0 | -43,779.879 | -43,779.879 |
| Asus Z10PE-D16 WS | 4 | 207 | 0 | 0 | -46,635.089 | -46,635.089 |
| Asus Z10PE-D16 WS | 4 | 216 | 0 | 0 | -49,490.298 | -49,490.298 |
| Asus Z10PE-D16 WS | 4 | 225 | 0 | 0 | -52,345.507 | -52,345.507 |
| Asus Z10PE-D16 WS | 4 | 234 | 0 | 0 | -55,200.717 | -55,200.717 |
| Asus Z10PE-D16 WS | 4 | 243 | 0 | 0 | -58,055.927 | -58,055.927 |
| Asus Z10PE-D16 WS | 4 | 252 | 0 | 0 | -60,911.136 | -60,911.136 |
| Asus Z10PE-D16 WS | 4 | 261 | 0 | 0 | -63,766.346 | -63,766.346 |
| Asus Z10PE-D16 WS | 5 | 0 | 9 | 9 | -161,795.205 | -161,795.205 |
| Asus Z10PE-D16 WS | 5 | 9 | 9 | 9 | -150,374.367 | -150,374.367 |
| Asus Z10PE-D16 WS | 5 | 18 | 9 | 9 | -138,953.529 | -138,953.529 |
| Asus Z10PE-D16 WS | 5 | 27 | 9 | 9 | -127,532.691 | -127,532.691 |
| Asus Z10PE-D16 WS | 5 | 36 | 9 | 9 | -116,111.853 | -116,111.853 |
| Asus Z10PE-D16 WS | 5 | 45 | 9 | 9 | -104,691.015 | -104,691.015 |
| Asus Z10PE-D16 WS | 5 | 54 | 9 | 9 | -93,270.177 | -93,270.177 |
| Asus Z10PE-D16 WS | 5 | 63 | 9 | 9 | -81,849.339 | -81,849.339 |
| Asus Z10PE-D16 WS | 5 | 72 | 9 | 9 | -73,220.261 | -73,220.261 |
| Asus Z10PE-D16 WS | 5 | 81 | 9 | 9 | -64,591.184 | -64,591.184 |
| Asus Z10PE-D16 WS | 5 | 90 | 9 | 9 | -55,962.106 | -55,962.106 |
| Asus Z10PE-D16 WS | 5 | 99 | 0 | 0 | -49,617.196 | -49,617.196 |
| Asus Z10PE-D16 WS | 5 | 108 | 0 | 0 | -43,589.532 | -43,589.532 |
| Asus Z10PE-D16 WS | 5 | 117 | 0 | 0 | -37,879.113 | -37,879.113 |
| Asus Z10PE-D16 WS | 5 | 126 | 0 | 0 | -32,485.939 | -32,485.939 |
| Asus Z10PE-D16 WS | 5 | 135 | 0 | 0 | -27,410.011 | -27,410.011 |
| Asus Z10PE-D16 WS | 5 | 144 | 0 | 0 | -27,156.215 | -27,156.215 |
| Asus Z10PE-D16 WS | 5 | 153 | 0 | 0 | -26,902.418 | -26,902.418 |
| Asus Z10PE-D16 WS | 5 | 162 | 0 | 0 | -26,648.622 | -26,648.622 |
| Asus Z10PE-D16 WS | 5 | 171 | 0 | 0 | -29,186.586 | -29,186.586 |
| Asus Z10PE-D16 WS | 5 | 180 | 0 | 0 | -31,724.550 | -31,724.550 |
| Asus Z10PE-D16 WS | 5 | 189 | 0 | 0 | -34,262.514 | -34,262.514 |
| Asus Z10PE-D16 WS | 5 | 198 | 0 | 0 | -36,800.478 | -36,800.478 |
| Asus Z10PE-D16 WS | 5 | 207 | 0 | 0 | -39,338.442 | -39,338.442 |
| Asus Z10PE-D16 WS | 5 | 216 | 0 | 0 | -41,876.406 | -41,876.406 |
| Asus Z10PE-D16 WS | 5 | 225 | 0 | 0 | -44,414.370 | -44,414.370 |
| Asus Z10PE-D16 WS | 5 | 234 | 0 | 0 | -46,952.334 | -46,952.334 |
| Asus Z10PE-D16 WS | 5 | 243 | 0 | 0 | -49,490.298 | -49,490.298 |
| Asus Z10PE-D16 WS | 5 | 252 | 0 | 0 | -52,028.262 | -52,028.262 |
| Asus Z10PE-D16 WS | 5 | 261 | 0 | 0 | -54,566.226 | -54,566.226 |
| Asus Z10PE-D16 WS | 6 | 0 | 9 | 9 | -166,871.133 | -166,871.133 |
| Asus Z10PE-D16 WS | 6 | 9 | 9 | 9 | -155,133.049 | -155,133.049 |
| Asus Z10PE-D16 WS | 6 | 18 | 9 | 9 | -143,394.966 | -143,394.966 |
| Asus Z10PE-D16 WS | 6 | 27 | 9 | 9 | -131,656.882 | -131,656.882 |
| Asus Z10PE-D16 WS | 6 | 36 | 9 | 9 | -119,918.799 | -119,918.799 |
| Asus Z10PE-D16 WS | 6 | 45 | 9 | 9 | -108,180.716 | -108,180.716 |
| Asus Z10PE-D16 WS | 6 | 54 | 9 | 9 | -96,442.632 | -96,442.632 |
| Asus Z10PE-D16 WS | 6 | 63 | 9 | 9 | -84,704.549 | -84,704.549 |
| Asus Z10PE-D16 WS | 6 | 72 | 9 | 9 | -72,966.465 | -72,966.465 |
| Asus Z10PE-D16 WS | 6 | 81 | 9 | 9 | -64,020.142 | -64,020.142 |
| Asus Z10PE-D16 WS | 6 | 90 | 9 | 9 | -55,073.819 | -55,073.819 |
| Asus Z10PE-D16 WS | 6 | 99 | 9 | 9 | -46,127.496 | -46,127.496 |
| Asus Z10PE-D16 WS | 6 | 108 | 0 | 0 | -39,782.586 | -39,782.586 |
| Asus Z10PE-D16 WS | 6 | 117 | 0 | 0 | -33,754.921 | -33,754.921 |
| Asus Z10PE-D16 WS | 6 | 126 | 0 | 0 | -28,044.502 | -28,044.502 |
| Asus Z10PE-D16 WS | 6 | 135 | 0 | 0 | -22,651.329 | -22,651.329 |
| Asus Z10PE-D16 WS | 6 | 144 | 0 | 0 | -22,080.287 | -22,080.287 |
| Asus Z10PE-D16 WS | 6 | 153 | 0 | 0 | -21,509.245 | -21,509.245 |
| Asus Z10PE-D16 WS | 6 | 162 | 0 | 0 | -20,938.203 | -20,938.203 |
| Asus Z10PE-D16 WS | 6 | 171 | 0 | 0 | -23,158.922 | -23,158.922 |
| Asus Z10PE-D16 WS | 6 | 180 | 0 | 0 | -25,379.640 | -25,379.640 |
| Asus Z10PE-D16 WS | 6 | 189 | 0 | 0 | -27,600.359 | -27,600.359 |
| Asus Z10PE-D16 WS | 6 | 198 | 0 | 0 | -29,821.077 | -29,821.077 |
| Asus Z10PE-D16 WS | 6 | 207 | 0 | 0 | -32,041.796 | -32,041.796 |
| Asus Z10PE-D16 WS | 6 | 216 | 0 | 0 | -34,262.514 | -34,262.514 |
| Asus Z10PE-D16 WS | 6 | 225 | 0 | 0 | -36,483.232 | -36,483.232 |
| Asus Z10PE-D16 WS | 6 | 234 | 0 | 0 | -38,703.951 | -38,703.951 |
| Asus Z10PE-D16 WS | 6 | 243 | 0 | 0 | -40,924.670 | -40,924.670 |
| Asus Z10PE-D16 WS | 6 | 252 | 0 | 0 | -43,145.388 | -43,145.388 |
| Asus Z10PE-D16 WS | 6 | 261 | 0 | 0 | -45,366.107 | -45,366.107 |
| Asus Z10PE-D16 WS | 7 | 0 | 9 | 9 | -172,264.307 | -172,264.307 |
| Asus Z10PE-D16 WS | 7 | 9 | 9 | 9 | -160,208.978 | -160,208.978 |
| Asus Z10PE-D16 WS | 7 | 18 | 9 | 9 | -148,153.648 | -148,153.648 |
| Asus Z10PE-D16 WS | 7 | 27 | 9 | 9 | -136,098.320 | -136,098.320 |
| Asus Z10PE-D16 WS | 7 | 36 | 9 | 9 | -124,042.990 | -124,042.990 |
| Asus Z10PE-D16 WS | 7 | 45 | 9 | 9 | -111,987.662 | -111,987.662 |
| Asus Z10PE-D16 WS | 7 | 54 | 9 | 9 | -99,932.333 | -99,932.333 |
| Asus Z10PE-D16 WS | 7 | 63 | 9 | 9 | -87,877.003 | -87,877.003 |
| Asus Z10PE-D16 WS | 7 | 72 | 9 | 9 | -75,821.675 | -75,821.675 |
| Asus Z10PE-D16 WS | 7 | 81 | 9 | 9 | -63,766.345 | -63,766.345 |
| Asus Z10PE-D16 WS | 7 | 90 | 9 | 9 | -54,502.777 | -54,502.777 |
| Asus Z10PE-D16 WS | 7 | 99 | 9 | 9 | -45,239.208 | -45,239.208 |
| Asus Z10PE-D16 WS | 7 | 108 | 9 | 9 | -35,975.640 | -35,975.640 |
| Asus Z10PE-D16 WS | 7 | 117 | 0 | 0 | -29,630.730 | -29,630.730 |
| Asus Z10PE-D16 WS | 7 | 126 | 0 | 0 | -23,603.065 | -23,603.065 |
| Asus Z10PE-D16 WS | 7 | 135 | 0 | 0 | -17,892.646 | -17,892.646 |
| Asus Z10PE-D16 WS | 7 | 144 | 0 | 0 | -17,004.359 | -17,004.359 |
| Asus Z10PE-D16 WS | 7 | 153 | 0 | 0 | -16,116.071 | -16,116.071 |
| Asus Z10PE-D16 WS | 7 | 162 | 0 | 0 | -15,227.784 | -15,227.784 |
| Asus Z10PE-D16 WS | 7 | 171 | 0 | 0 | -17,131.257 | -17,131.257 |
| Asus Z10PE-D16 WS | 7 | 180 | 0 | 0 | -19,034.730 | -19,034.730 |
| Asus Z10PE-D16 WS | 7 | 189 | 0 | 0 | -20,938.203 | -20,938.203 |
| Asus Z10PE-D16 WS | 7 | 198 | 0 | 0 | -22,841.676 | -22,841.676 |
| Asus Z10PE-D16 WS | 7 | 207 | 0 | 0 | -24,745.149 | -24,745.149 |
| Asus Z10PE-D16 WS | 7 | 216 | 0 | 0 | -26,648.622 | -26,648.622 |
| Asus Z10PE-D16 WS | 7 | 225 | 0 | 0 | -28,552.095 | -28,552.095 |
| Asus Z10PE-D16 WS | 7 | 234 | 0 | 0 | -30,455.568 | -30,455.568 |
| Asus Z10PE-D16 WS | 7 | 243 | 0 | 0 | -32,359.041 | -32,359.041 |
| Asus Z10PE-D16 WS | 7 | 252 | 0 | 0 | -34,262.514 | -34,262.514 |
| Asus Z10PE-D16 WS | 7 | 261 | 0 | 0 | -36,165.987 | -36,165.987 |
| Asus Z10PE-D16 WS | 8 | 0 | 9 | 9 | -177,974.726 | -177,974.726 |
| Asus Z10PE-D16 WS | 8 | 9 | 9 | 9 | -165,602.151 | -165,602.151 |
| Asus Z10PE-D16 WS | 8 | 18 | 9 | 9 | -153,229.576 | -153,229.576 |
| Asus Z10PE-D16 WS | 8 | 27 | 9 | 9 | -140,857.002 | -140,857.002 |
| Asus Z10PE-D16 WS | 8 | 36 | 9 | 9 | -128,484.428 | -128,484.428 |
| Asus Z10PE-D16 WS | 8 | 45 | 9 | 9 | -116,111.853 | -116,111.853 |
| Asus Z10PE-D16 WS | 8 | 54 | 9 | 9 | -103,739.279 | -103,739.279 |
| Asus Z10PE-D16 WS | 8 | 63 | 9 | 9 | -91,366.704 | -91,366.704 |
| Asus Z10PE-D16 WS | 8 | 72 | 9 | 9 | -78,994.129 | -78,994.129 |
| Asus Z10PE-D16 WS | 8 | 81 | 9 | 9 | -66,621.555 | -66,621.555 |
| Asus Z10PE-D16 WS | 8 | 90 | 9 | 9 | -54,248.980 | -54,248.980 |
| Asus Z10PE-D16 WS | 8 | 99 | 9 | 9 | -44,668.166 | -44,668.166 |
| Asus Z10PE-D16 WS | 8 | 108 | 9 | 9 | -35,087.352 | -35,087.352 |
| Asus Z10PE-D16 WS | 8 | 117 | 9 | 9 | -25,506.538 | -25,506.538 |
| Asus Z10PE-D16 WS | 8 | 126 | 0 | 0 | -19,161.628 | -19,161.628 |
| Asus Z10PE-D16 WS | 8 | 135 | 0 | 0 | -13,133.964 | -13,133.964 |
| Asus Z10PE-D16 WS | 8 | 144 | 0 | 0 | -11,928.431 | -11,928.431 |
| Asus Z10PE-D16 WS | 8 | 153 | 0 | 0 | -10,722.898 | -10,722.898 |
| Asus Z10PE-D16 WS | 8 | 162 | 0 | 0 | -9,517.365 | -9,517.365 |
| Asus Z10PE-D16 WS | 8 | 171 | 0 | 0 | -11,103.593 | -11,103.593 |
| Asus Z10PE-D16 WS | 8 | 180 | 0 | 0 | -12,689.820 | -12,689.820 |
| Asus Z10PE-D16 WS | 8 | 189 | 0 | 0 | -14,276.048 | -14,276.048 |
| Asus Z10PE-D16 WS | 8 | 198 | 0 | 0 | -15,862.275 | -15,862.275 |
| Asus Z10PE-D16 WS | 8 | 207 | 0 | 0 | -17,448.503 | -17,448.503 |
| Asus Z10PE-D16 WS | 8 | 216 | 0 | 0 | -19,034.730 | -19,034.730 |
| Asus Z10PE-D16 WS | 8 | 225 | 0 | 0 | -20,620.958 | -20,620.958 |
| Asus Z10PE-D16 WS | 8 | 234 | 0 | 0 | -22,207.185 | -22,207.185 |
| Asus Z10PE-D16 WS | 8 | 243 | 0 | 0 | -23,793.413 | -23,793.413 |
| Asus Z10PE-D16 WS | 8 | 252 | 0 | 0 | -25,379.640 | -25,379.640 |
| Asus Z10PE-D16 WS | 8 | 261 | 0 | 0 | -26,965.868 | -26,965.868 |
| Asus Z10PE-D16 WS | 9 | 0 | 9 | 9 | -184,002.390 | -184,002.390 |
| Asus Z10PE-D16 WS | 9 | 9 | 9 | 9 | -171,312.570 | -171,312.570 |
| Asus Z10PE-D16 WS | 9 | 18 | 9 | 9 | -158,622.750 | -158,622.750 |
| Asus Z10PE-D16 WS | 9 | 27 | 9 | 9 | -145,932.930 | -145,932.930 |
| Asus Z10PE-D16 WS | 9 | 36 | 9 | 9 | -133,243.110 | -133,243.110 |
| Asus Z10PE-D16 WS | 9 | 45 | 9 | 9 | -120,553.290 | -120,553.290 |
| Asus Z10PE-D16 WS | 9 | 54 | 9 | 9 | -107,863.470 | -107,863.470 |
| Asus Z10PE-D16 WS | 9 | 63 | 9 | 9 | -95,173.650 | -95,173.650 |
| Asus Z10PE-D16 WS | 9 | 72 | 9 | 9 | -82,483.830 | -82,483.830 |
| Asus Z10PE-D16 WS | 9 | 81 | 9 | 9 | -69,794.010 | -69,794.010 |
| Asus Z10PE-D16 WS | 9 | 90 | 9 | 9 | -57,104.190 | -57,104.190 |
| Asus Z10PE-D16 WS | 9 | 99 | 9 | 9 | -44,414.370 | -44,414.370 |
| Asus Z10PE-D16 WS | 9 | 108 | 9 | 9 | -34,516.310 | -34,516.310 |
| Asus Z10PE-D16 WS | 9 | 117 | 9 | 9 | -24,618.251 | -24,618.251 |
| Asus Z10PE-D16 WS | 9 | 126 | 9 | 9 | -14,720.191 | -14,720.191 |
| Asus Z10PE-D16 WS | 9 | 135 | 0 | 0 | -8,375.281 | -8,375.281 |
| Asus Z10PE-D16 WS | 9 | 144 | 0 | 0 | -6,852.503 | -6,852.503 |
| Asus Z10PE-D16 WS | 9 | 153 | 0 | 0 | -5,329.724 | -5,329.724 |
| Asus Z10PE-D16 WS | 9 | 162 | 0 | 0 | -3,806.946 | -3,806.946 |
| Asus Z10PE-D16 WS | 9 | 171 | 0 | 0 | -5,075.928 | -5,075.928 |
| Asus Z10PE-D16 WS | 9 | 180 | 0 | 0 | -6,344.910 | -6,344.910 |
| Asus Z10PE-D16 WS | 9 | 189 | 0 | 0 | -7,613.892 | -7,613.892 |
| Asus Z10PE-D16 WS | 9 | 198 | 0 | 0 | -8,882.874 | -8,882.874 |
| Asus Z10PE-D16 WS | 9 | 207 | 0 | 0 | -10,151.856 | -10,151.856 |
| Asus Z10PE-D16 WS | 9 | 216 | 0 | 0 | -11,420.838 | -11,420.838 |
| Asus Z10PE-D16 WS | 9 | 225 | 0 | 0 | -12,689.820 | -12,689.820 |
| Asus Z10PE-D16 WS | 9 | 234 | 0 | 0 | -13,958.802 | -13,958.802 |
| Asus Z10PE-D16 WS | 9 | 243 | 0 | 0 | -15,227.784 | -15,227.784 |
| Asus Z10PE-D16 WS | 9 | 252 | 0 | 0 | -16,496.766 | -16,496.766 |
| Asus Z10PE-D16 WS | 9 | 261 | 0 | 0 | -17,765.748 | -17,765.748 |
| Asus Z10PE-D16 WS | 10 | 0 | 0 | 0 | 0.000 | 0.000 |
| Asus Z10PE-D16 WS | 10 | 9 | 0 | 0 | -951.737 | -951.737 |
| Asus Z10PE-D16 WS | 10 | 18 | 0 | 0 | -1,903.473 | -1,903.473 |
| Asus Z10PE-D16 WS | 10 | 27 | 0 | 0 | -2,855.210 | -2,855.210 |
| Asus Z10PE-D16 WS | 10 | 36 | 0 | 0 | -3,806.946 | -3,806.946 |
| Asus Z10PE-D16 WS | 10 | 45 | 0 | 0 | -4,758.683 | -4,758.683 |
| Asus Z10PE-D16 WS | 10 | 54 | 0 | 0 | -5,710.419 | -5,710.419 |
| Asus Z10PE-D16 WS | 10 | 63 | 0 | 0 | -6,662.156 | -6,662.156 |
| Asus Z10PE-D16 WS | 10 | 72 | 0 | 0 | -7,613.892 | -7,613.892 |
| Asus Z10PE-D16 WS | 10 | 81 | 0 | 0 | -8,565.629 | -8,565.629 |
| Asus Z10PE-D16 WS | 10 | 90 | 0 | 0 | -9,517.365 | -9,517.365 |
| Asus Z10PE-D16 WS | 10 | 99 | 0 | 0 | -10,469.102 | -10,469.102 |
| Asus Z10PE-D16 WS | 10 | 108 | 0 | 0 | -11,420.838 | -11,420.838 |
| Asus Z10PE-D16 WS | 10 | 117 | 0 | 0 | -12,372.575 | -12,372.575 |
| Asus Z10PE-D16 WS | 10 | 126 | 0 | 0 | -13,324.311 | -13,324.311 |
| Asus Z10PE-D16 WS | 10 | 135 | 0 | 0 | -14,276.048 | -14,276.048 |
| Asus Z10PE-D16 WS | 10 | 144 | 0 | 0 | -15,227.784 | -15,227.784 |
| Asus Z10PE-D16 WS | 10 | 153 | 0 | 0 | -16,179.521 | -16,179.521 |
| Asus Z10PE-D16 WS | 10 | 162 | 0 | 0 | -17,131.257 | -17,131.257 |
| Asus Z10PE-D16 WS | 10 | 171 | 0 | 0 | -18,082.994 | -18,082.994 |
| Asus Z10PE-D16 WS | 10 | 180 | 0 | 0 | -19,034.730 | -19,034.730 |
| Asus Z10PE-D16 WS | 10 | 189 | 0 | 0 | -19,986.467 | -19,986.467 |
| Asus Z10PE-D16 WS | 10 | 198 | 0 | 0 | -20,938.203 | -20,938.203 |
| Asus Z10PE-D16 WS | 10 | 207 | 0 | 0 | -21,889.940 | -21,889.940 |
| Asus Z10PE-D16 WS | 10 | 216 | 0 | 0 | -22,841.676 | -22,841.676 |
| Asus Z10PE-D16 WS | 10 | 225 | 0 | 0 | -23,793.412 | -23,793.412 |
| Asus Z10PE-D16 WS | 10 | 234 | 0 | 0 | -24,745.149 | -24,745.149 |
| Asus Z10PE-D16 WS | 10 | 243 | 0 | 0 | -25,696.886 | -25,696.886 |
| Asus Z10PE-D16 WS | 10 | 252 | 0 | 0 | -26,648.622 | -26,648.622 |
| Asus Z10PE-D16 WS | 10 | 261 | 0 | 0 | -27,600.359 | -27,600.359 |
| Asus Z10PE-D16 WS | 11 | 0 | 0 | 0 | 0.000 | 0.000 |
| Asus Z10PE-D16 WS | 11 | 9 | 0 | 0 | -634.491 | -634.491 |
| Asus Z10PE-D16 WS | 11 | 18 | 0 | 0 | -1,268.982 | -1,268.982 |
| Asus Z10PE-D16 WS | 11 | 27 | 0 | 0 | -1,903.473 | -1,903.473 |
| Asus Z10PE-D16 WS | 11 | 36 | 0 | 0 | -2,537.964 | -2,537.964 |
| Asus Z10PE-D16 WS | 11 | 45 | 0 | 0 | -3,172.455 | -3,172.455 |
| Asus Z10PE-D16 WS | 11 | 54 | 0 | 0 | -3,806.946 | -3,806.946 |
| Asus Z10PE-D16 WS | 11 | 63 | 0 | 0 | -4,441.437 | -4,441.437 |
| Asus Z10PE-D16 WS | 11 | 72 | 0 | 0 | -5,075.928 | -5,075.928 |
| Asus Z10PE-D16 WS | 11 | 81 | 0 | 0 | -5,710.419 | -5,710.419 |
| Asus Z10PE-D16 WS | 11 | 90 | 0 | 0 | -6,344.910 | -6,344.910 |
| Asus Z10PE-D16 WS | 11 | 99 | 0 | 0 | -6,979.401 | -6,979.401 |
| Asus Z10PE-D16 WS | 11 | 108 | 0 | 0 | -7,613.892 | -7,613.892 |
| Asus Z10PE-D16 WS | 11 | 117 | 0 | 0 | -8,248.383 | -8,248.383 |
| Asus Z10PE-D16 WS | 11 | 126 | 0 | 0 | -8,882.874 | -8,882.874 |
| Asus Z10PE-D16 WS | 11 | 135 | 0 | 0 | -9,517.365 | -9,517.365 |
| Asus Z10PE-D16 WS | 11 | 144 | 0 | 0 | -10,151.856 | -10,151.856 |
| Asus Z10PE-D16 WS | 11 | 153 | 0 | 0 | -10,786.347 | -10,786.347 |
| Asus Z10PE-D16 WS | 11 | 162 | 0 | 0 | -11,420.838 | -11,420.838 |
| Asus Z10PE-D16 WS | 11 | 171 | 0 | 0 | -12,055.329 | -12,055.329 |
| Asus Z10PE-D16 WS | 11 | 180 | 0 | 0 | -12,689.820 | -12,689.820 |
| Asus Z10PE-D16 WS | 11 | 189 | 0 | 0 | -13,324.311 | -13,324.311 |
| Asus Z10PE-D16 WS | 11 | 198 | 0 | 0 | -13,958.802 | -13,958.802 |
| Asus Z10PE-D16 WS | 11 | 207 | 0 | 0 | -14,593.293 | -14,593.293 |
| Asus Z10PE-D16 WS | 11 | 216 | 0 | 0 | -15,227.784 | -15,227.784 |
| Asus Z10PE-D16 WS | 11 | 225 | 0 | 0 | -15,862.275 | -15,862.275 |
| Asus Z10PE-D16 WS | 11 | 234 | 0 | 0 | -16,496.766 | -16,496.766 |
| Asus Z10PE-D16 WS | 11 | 243 | 0 | 0 | -17,131.257 | -17,131.257 |
| Asus Z10PE-D16 WS | 11 | 252 | 0 | 0 | -17,765.748 | -17,765.748 |
| Asus Z10PE-D16 WS | 11 | 261 | 0 | 0 | -18,400.239 | -18,400.239 |
| Asus Z10PE-D16 WS | 12 | 0 | 0 | 0 | 0.000 | 0.000 |
| Asus Z10PE-D16 WS | 12 | 9 | 0 | 0 | -317.246 | -317.246 |
| Asus Z10PE-D16 WS | 12 | 18 | 0 | 0 | -634.491 | -634.491 |
| Asus Z10PE-D16 WS | 12 | 27 | 0 | 0 | -951.737 | -951.737 |
| Asus Z10PE-D16 WS | 12 | 36 | 0 | 0 | -1,268.982 | -1,268.982 |
| Asus Z10PE-D16 WS | 12 | 45 | 0 | 0 | -1,586.228 | -1,586.228 |
| Asus Z10PE-D16 WS | 12 | 54 | 0 | 0 | -1,903.473 | -1,903.473 |
| Asus Z10PE-D16 WS | 12 | 63 | 0 | 0 | -2,220.719 | -2,220.719 |
| Asus Z10PE-D16 WS | 12 | 72 | 0 | 0 | -2,537.964 | -2,537.964 |
| Asus Z10PE-D16 WS | 12 | 81 | 0 | 0 | -2,855.210 | -2,855.210 |
| Asus Z10PE-D16 WS | 12 | 90 | 0 | 0 | -3,172.455 | -3,172.455 |
| Asus Z10PE-D16 WS | 12 | 99 | 0 | 0 | -3,489.701 | -3,489.701 |
| Asus Z10PE-D16 WS | 12 | 108 | 0 | 0 | -3,806.946 | -3,806.946 |
| Asus Z10PE-D16 WS | 12 | 117 | 0 | 0 | -4,124.192 | -4,124.192 |
| Asus Z10PE-D16 WS | 12 | 126 | 0 | 0 | -4,441.437 | -4,441.437 |
| Asus Z10PE-D16 WS | 12 | 135 | 0 | 0 | -4,758.683 | -4,758.683 |
| Asus Z10PE-D16 WS | 12 | 144 | 0 | 0 | -5,075.928 | -5,075.928 |
| Asus Z10PE-D16 WS | 12 | 153 | 0 | 0 | -5,393.174 | -5,393.174 |
| Asus Z10PE-D16 WS | 12 | 162 | 0 | 0 | -5,710.419 | -5,710.419 |
| Asus Z10PE-D16 WS | 12 | 171 | 0 | 0 | -6,027.665 | -6,027.665 |
| Asus Z10PE-D16 WS | 12 | 180 | 0 | 0 | -6,344.910 | -6,344.910 |
| Asus Z10PE-D16 WS | 12 | 189 | 0 | 0 | -6,662.156 | -6,662.156 |
| Asus Z10PE-D16 WS | 12 | 198 | 0 | 0 | -6,979.401 | -6,979.401 |
| Asus Z10PE-D16 WS | 12 | 207 | 0 | 0 | -7,296.647 | -7,296.647 |
| Asus Z10PE-D16 WS | 12 | 216 | 0 | 0 | -7,613.892 | -7,613.892 |
| Asus Z10PE-D16 WS | 12 | 225 | 0 | 0 | -7,931.137 | -7,931.137 |
| Asus Z10PE-D16 WS | 12 | 234 | 0 | 0 | -8,248.383 | -8,248.383 |
| Asus Z10PE-D16 WS | 12 | 243 | 0 | 0 | -8,565.629 | -8,565.629 |
| Asus Z10PE-D16 WS | 12 | 252 | 0 | 0 | -8,882.874 | -8,882.874 |
| Asus Z10PE-D16 WS | 12 | 261 | 0 | 0 | -9,200.120 | -9,200.120 |
| Crucial | 1 | 0 | 10 | 10 | -202,732.700 | -202,732.700 |
| Crucial | 1 | 10 | 10 | 10 | -192,843.300 | -192,843.300 |
| Crucial | 1 | 20 | 10 | 10 | -182,953.900 | -182,953.900 |
| Crucial | 1 | 30 | 10 | 10 | -173,064.500 | -173,064.500 |
| Crucial | 1 | 40 | 10 | 10 | -163,175.100 | -163,175.100 |
| Crucial | 1 | 50 | 10 | 10 | -153,285.700 | -153,285.700 |
| Crucial | 1 | 60 | 10 | 10 | -143,396.300 | -143,396.300 |
| Crucial | 1 | 70 | 10 | 10 | -133,506.900 | -133,506.900 |
| Crucial | 1 | 80 | 10 | 10 | -123,617.500 | -123,617.500 |
| Crucial | 1 | 90 | 10 | 10 | -113,728.100 | -113,728.100 |
| Crucial | 1 | 100 | 10 | 10 | -103,838.700 | -103,838.700 |
| Crucial | 1 | 110 | 10 | 10 | -93,949.300 | -93,949.300 |
| Crucial | 1 | 120 | 10 | 10 | -84,059.900 | -84,059.900 |
| Crucial | 1 | 130 | 10 | 10 | -74,170.500 | -74,170.500 |
| Crucial | 1 | 140 | 10 | 10 | -64,281.100 | -64,281.100 |
| Crucial | 1 | 150 | 10 | 10 | -54,391.700 | -54,391.700 |
| Crucial | 1 | 160 | 10 | 10 | -44,502.300 | -44,502.300 |
| Crucial | 1 | 170 | 10 | 10 | -37,184.144 | -37,184.144 |
| Crucial | 1 | 180 | 10 | 10 | -29,865.988 | -29,865.988 |
| Crucial | 1 | 190 | 10 | 10 | -22,547.832 | -22,547.832 |
| Crucial | 1 | 200 | 10 | 10 | -15,229.676 | -15,229.676 |
| Crucial | 1 | 210 | 0 | 0 | -10,284.976 | -10,284.976 |
| Crucial | 1 | 220 | 0 | 0 | -10,680.552 | -10,680.552 |
| Crucial | 1 | 230 | 0 | 0 | -11,076.128 | -11,076.128 |
| Crucial | 1 | 240 | 0 | 0 | -11,471.704 | -11,471.704 |
| Crucial | 1 | 250 | 0 | 0 | -11,867.280 | -11,867.280 |
| Crucial | 1 | 260 | 0 | 0 | -14,834.100 | -14,834.100 |
| Crucial | 1 | 270 | 0 | 0 | -17,800.920 | -17,800.920 |
| Crucial | 1 | 280 | 0 | 0 | -20,767.740 | -20,767.740 |
| Crucial | 1 | 290 | 0 | 0 | -23,734.560 | -23,734.560 |
| Crucial | 1 | 300 | 0 | 0 | -26,701.380 | -26,701.380 |
| Crucial | 1 | 310 | 0 | 0 | -29,668.200 | -29,668.200 |
| Crucial | 1 | 320 | 0 | 0 | -32,635.020 | -32,635.020 |
| Crucial | 1 | 330 | 0 | 0 | -35,601.840 | -35,601.840 |
| Crucial | 1 | 340 | 0 | 0 | -38,568.660 | -38,568.660 |
| Crucial | 1 | 350 | 0 | 0 | -41,535.480 | -41,535.480 |
| Crucial | 1 | 360 | 0 | 0 | -44,502.300 | -44,502.300 |
| Crucial | 1 | 370 | 0 | 0 | -47,469.120 | -47,469.120 |
| Crucial | 1 | 380 | 0 | 0 | -50,435.940 | -50,435.940 |
| Crucial | 1 | 390 | 0 | 0 | -53,402.760 | -53,402.760 |
| Crucial | 1 | 400 | 0 | 0 | -56,369.580 | -56,369.580 |
| Crucial | 1 | 410 | 0 | 0 | -59,336.400 | -59,336.400 |
| Crucial | 1 | 420 | 0 | 0 | -62,303.220 | -62,303.220 |
| Crucial | 2 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 2 | 10 | 0 | 0 | -2,719.585 | -2,719.585 |
| Crucial | 2 | 20 | 0 | 0 | -5,439.170 | -5,439.170 |
| Crucial | 2 | 30 | 0 | 0 | -8,158.755 | -8,158.755 |
| Crucial | 2 | 40 | 0 | 0 | -10,878.340 | -10,878.340 |
| Crucial | 2 | 50 | 0 | 0 | -13,597.925 | -13,597.925 |
| Crucial | 2 | 60 | 0 | 0 | -16,317.510 | -16,317.510 |
| Crucial | 2 | 70 | 0 | 0 | -19,037.095 | -19,037.095 |
| Crucial | 2 | 80 | 0 | 0 | -21,756.680 | -21,756.680 |
| Crucial | 2 | 90 | 0 | 0 | -24,476.265 | -24,476.265 |
| Crucial | 2 | 100 | 0 | 0 | -27,195.850 | -27,195.850 |
| Crucial | 2 | 110 | 0 | 0 | -29,915.435 | -29,915.435 |
| Crucial | 2 | 120 | 0 | 0 | -32,635.020 | -32,635.020 |
| Crucial | 2 | 130 | 0 | 0 | -35,354.605 | -35,354.605 |
| Crucial | 2 | 140 | 0 | 0 | -38,074.190 | -38,074.190 |
| Crucial | 2 | 150 | 0 | 0 | -40,793.775 | -40,793.775 |
| Crucial | 2 | 160 | 0 | 0 | -43,513.360 | -43,513.360 |
| Crucial | 2 | 170 | 0 | 0 | -46,232.945 | -46,232.945 |
| Crucial | 2 | 180 | 0 | 0 | -48,952.530 | -48,952.530 |
| Crucial | 2 | 190 | 0 | 0 | -51,672.115 | -51,672.115 |
| Crucial | 2 | 200 | 0 | 0 | -54,391.700 | -54,391.700 |
| Crucial | 2 | 210 | 0 | 0 | -57,111.285 | -57,111.285 |
| Crucial | 2 | 220 | 0 | 0 | -59,830.870 | -59,830.870 |
| Crucial | 2 | 230 | 0 | 0 | -62,550.455 | -62,550.455 |
| Crucial | 2 | 240 | 0 | 0 | -65,270.040 | -65,270.040 |
| Crucial | 2 | 250 | 0 | 0 | -67,989.625 | -67,989.625 |
| Crucial | 2 | 260 | 0 | 0 | -70,709.210 | -70,709.210 |
| Crucial | 2 | 270 | 0 | 0 | -73,428.795 | -73,428.795 |
| Crucial | 2 | 280 | 0 | 0 | -76,148.380 | -76,148.380 |
| Crucial | 2 | 290 | 0 | 0 | -78,867.965 | -78,867.965 |
| Crucial | 2 | 300 | 0 | 0 | -81,587.550 | -81,587.550 |
| Crucial | 2 | 310 | 0 | 0 | -84,307.135 | -84,307.135 |
| Crucial | 2 | 320 | 0 | 0 | -87,026.720 | -87,026.720 |
| Crucial | 2 | 330 | 0 | 0 | -89,746.305 | -89,746.305 |
| Crucial | 2 | 340 | 0 | 0 | -92,465.890 | -92,465.890 |
| Crucial | 2 | 350 | 0 | 0 | -95,185.475 | -95,185.475 |
| Crucial | 2 | 360 | 0 | 0 | -97,905.060 | -97,905.060 |
| Crucial | 2 | 370 | 0 | 0 | -100,624.645 | -100,624.645 |
| Crucial | 2 | 380 | 0 | 0 | -103,344.230 | -103,344.230 |
| Crucial | 2 | 390 | 0 | 0 | -106,063.815 | -106,063.815 |
| Crucial | 2 | 400 | 0 | 0 | -108,783.400 | -108,783.400 |
| Crucial | 2 | 410 | 0 | 0 | -111,502.985 | -111,502.985 |
| Crucial | 2 | 420 | 0 | 0 | -114,222.570 | -114,222.570 |
| Crucial | 3 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 3 | 10 | 0 | 0 | -2,472.350 | -2,472.350 |
| Crucial | 3 | 20 | 0 | 0 | -4,944.700 | -4,944.700 |
| Crucial | 3 | 30 | 0 | 0 | -7,417.050 | -7,417.050 |
| Crucial | 3 | 40 | 0 | 0 | -9,889.400 | -9,889.400 |
| Crucial | 3 | 50 | 0 | 0 | -12,361.750 | -12,361.750 |
| Crucial | 3 | 60 | 0 | 0 | -14,834.100 | -14,834.100 |
| Crucial | 3 | 70 | 0 | 0 | -17,306.450 | -17,306.450 |
| Crucial | 3 | 80 | 0 | 0 | -19,778.800 | -19,778.800 |
| Crucial | 3 | 90 | 0 | 0 | -22,251.150 | -22,251.150 |
| Crucial | 3 | 100 | 0 | 0 | -24,723.500 | -24,723.500 |
| Crucial | 3 | 110 | 0 | 0 | -27,195.850 | -27,195.850 |
| Crucial | 3 | 120 | 0 | 0 | -29,668.200 | -29,668.200 |
| Crucial | 3 | 130 | 0 | 0 | -32,140.550 | -32,140.550 |
| Crucial | 3 | 140 | 0 | 0 | -34,612.900 | -34,612.900 |
| Crucial | 3 | 150 | 0 | 0 | -37,085.250 | -37,085.250 |
| Crucial | 3 | 160 | 0 | 0 | -39,557.600 | -39,557.600 |
| Crucial | 3 | 170 | 0 | 0 | -42,029.950 | -42,029.950 |
| Crucial | 3 | 180 | 0 | 0 | -44,502.300 | -44,502.300 |
| Crucial | 3 | 190 | 0 | 0 | -46,974.650 | -46,974.650 |
| Crucial | 3 | 200 | 0 | 0 | -49,447.000 | -49,447.000 |
| Crucial | 3 | 210 | 0 | 0 | -51,919.350 | -51,919.350 |
| Crucial | 3 | 220 | 0 | 0 | -54,391.700 | -54,391.700 |
| Crucial | 3 | 230 | 0 | 0 | -56,864.050 | -56,864.050 |
| Crucial | 3 | 240 | 0 | 0 | -59,336.400 | -59,336.400 |
| Crucial | 3 | 250 | 0 | 0 | -61,808.750 | -61,808.750 |
| Crucial | 3 | 260 | 0 | 0 | -64,281.100 | -64,281.100 |
| Crucial | 3 | 270 | 0 | 0 | -66,753.450 | -66,753.450 |
| Crucial | 3 | 280 | 0 | 0 | -69,225.800 | -69,225.800 |
| Crucial | 3 | 290 | 0 | 0 | -71,698.150 | -71,698.150 |
| Crucial | 3 | 300 | 0 | 0 | -74,170.500 | -74,170.500 |
| Crucial | 3 | 310 | 0 | 0 | -76,642.850 | -76,642.850 |
| Crucial | 3 | 320 | 0 | 0 | -79,115.200 | -79,115.200 |
| Crucial | 3 | 330 | 0 | 0 | -81,587.550 | -81,587.550 |
| Crucial | 3 | 340 | 0 | 0 | -84,059.900 | -84,059.900 |
| Crucial | 3 | 350 | 0 | 0 | -86,532.250 | -86,532.250 |
| Crucial | 3 | 360 | 0 | 0 | -89,004.600 | -89,004.600 |
| Crucial | 3 | 370 | 0 | 0 | -91,476.950 | -91,476.950 |
| Crucial | 3 | 380 | 0 | 0 | -93,949.300 | -93,949.300 |
| Crucial | 3 | 390 | 0 | 0 | -96,421.650 | -96,421.650 |
| Crucial | 3 | 400 | 0 | 0 | -98,894.000 | -98,894.000 |
| Crucial | 3 | 410 | 0 | 0 | -101,366.350 | -101,366.350 |
| Crucial | 3 | 420 | 0 | 0 | -103,838.700 | -103,838.700 |
| Crucial | 4 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 4 | 10 | 0 | 0 | -2,225.115 | -2,225.115 |
| Crucial | 4 | 20 | 0 | 0 | -4,450.230 | -4,450.230 |
| Crucial | 4 | 30 | 0 | 0 | -6,675.345 | -6,675.345 |
| Crucial | 4 | 40 | 0 | 0 | -8,900.460 | -8,900.460 |
| Crucial | 4 | 50 | 0 | 0 | -11,125.575 | -11,125.575 |
| Crucial | 4 | 60 | 0 | 0 | -13,350.690 | -13,350.690 |
| Crucial | 4 | 70 | 0 | 0 | -15,575.805 | -15,575.805 |
| Crucial | 4 | 80 | 0 | 0 | -17,800.920 | -17,800.920 |
| Crucial | 4 | 90 | 0 | 0 | -20,026.035 | -20,026.035 |
| Crucial | 4 | 100 | 0 | 0 | -22,251.150 | -22,251.150 |
| Crucial | 4 | 110 | 0 | 0 | -24,476.265 | -24,476.265 |
| Crucial | 4 | 120 | 0 | 0 | -26,701.380 | -26,701.380 |
| Crucial | 4 | 130 | 0 | 0 | -28,926.495 | -28,926.495 |
| Crucial | 4 | 140 | 0 | 0 | -31,151.610 | -31,151.610 |
| Crucial | 4 | 150 | 0 | 0 | -33,376.725 | -33,376.725 |
| Crucial | 4 | 160 | 0 | 0 | -35,601.840 | -35,601.840 |
| Crucial | 4 | 170 | 0 | 0 | -37,826.955 | -37,826.955 |
| Crucial | 4 | 180 | 0 | 0 | -40,052.070 | -40,052.070 |
| Crucial | 4 | 190 | 0 | 0 | -42,277.185 | -42,277.185 |
| Crucial | 4 | 200 | 0 | 0 | -44,502.300 | -44,502.300 |
| Crucial | 4 | 210 | 0 | 0 | -46,727.415 | -46,727.415 |
| Crucial | 4 | 220 | 0 | 0 | -48,952.530 | -48,952.530 |
| Crucial | 4 | 230 | 0 | 0 | -51,177.645 | -51,177.645 |
| Crucial | 4 | 240 | 0 | 0 | -53,402.760 | -53,402.760 |
| Crucial | 4 | 250 | 0 | 0 | -55,627.875 | -55,627.875 |
| Crucial | 4 | 260 | 0 | 0 | -57,852.990 | -57,852.990 |
| Crucial | 4 | 270 | 0 | 0 | -60,078.105 | -60,078.105 |
| Crucial | 4 | 280 | 0 | 0 | -62,303.220 | -62,303.220 |
| Crucial | 4 | 290 | 0 | 0 | -64,528.335 | -64,528.335 |
| Crucial | 4 | 300 | 0 | 0 | -66,753.450 | -66,753.450 |
| Crucial | 4 | 310 | 0 | 0 | -68,978.565 | -68,978.565 |
| Crucial | 4 | 320 | 0 | 0 | -71,203.680 | -71,203.680 |
| Crucial | 4 | 330 | 0 | 0 | -73,428.795 | -73,428.795 |
| Crucial | 4 | 340 | 0 | 0 | -75,653.910 | -75,653.910 |
| Crucial | 4 | 350 | 0 | 0 | -77,879.025 | -77,879.025 |
| Crucial | 4 | 360 | 0 | 0 | -80,104.140 | -80,104.140 |
| Crucial | 4 | 370 | 0 | 0 | -82,329.255 | -82,329.255 |
| Crucial | 4 | 380 | 0 | 0 | -84,554.370 | -84,554.370 |
| Crucial | 4 | 390 | 0 | 0 | -86,779.485 | -86,779.485 |
| Crucial | 4 | 400 | 0 | 0 | -89,004.600 | -89,004.600 |
| Crucial | 4 | 410 | 0 | 0 | -91,229.715 | -91,229.715 |
| Crucial | 4 | 420 | 0 | 0 | -93,454.830 | -93,454.830 |
| Crucial | 5 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 5 | 10 | 0 | 0 | -1,977.880 | -1,977.880 |
| Crucial | 5 | 20 | 0 | 0 | -3,955.760 | -3,955.760 |
| Crucial | 5 | 30 | 0 | 0 | -5,933.640 | -5,933.640 |
| Crucial | 5 | 40 | 0 | 0 | -7,911.520 | -7,911.520 |
| Crucial | 5 | 50 | 0 | 0 | -9,889.400 | -9,889.400 |
| Crucial | 5 | 60 | 0 | 0 | -11,867.280 | -11,867.280 |
| Crucial | 5 | 70 | 0 | 0 | -13,845.160 | -13,845.160 |
| Crucial | 5 | 80 | 0 | 0 | -15,823.040 | -15,823.040 |
| Crucial | 5 | 90 | 0 | 0 | -17,800.920 | -17,800.920 |
| Crucial | 5 | 100 | 0 | 0 | -19,778.800 | -19,778.800 |
| Crucial | 5 | 110 | 0 | 0 | -21,756.680 | -21,756.680 |
| Crucial | 5 | 120 | 0 | 0 | -23,734.560 | -23,734.560 |
| Crucial | 5 | 130 | 0 | 0 | -25,712.440 | -25,712.440 |
| Crucial | 5 | 140 | 0 | 0 | -27,690.320 | -27,690.320 |
| Crucial | 5 | 150 | 0 | 0 | -29,668.200 | -29,668.200 |
| Crucial | 5 | 160 | 0 | 0 | -31,646.080 | -31,646.080 |
| Crucial | 5 | 170 | 0 | 0 | -33,623.960 | -33,623.960 |
| Crucial | 5 | 180 | 0 | 0 | -35,601.840 | -35,601.840 |
| Crucial | 5 | 190 | 0 | 0 | -37,579.720 | -37,579.720 |
| Crucial | 5 | 200 | 0 | 0 | -39,557.600 | -39,557.600 |
| Crucial | 5 | 210 | 0 | 0 | -41,535.480 | -41,535.480 |
| Crucial | 5 | 220 | 0 | 0 | -43,513.360 | -43,513.360 |
| Crucial | 5 | 230 | 0 | 0 | -45,491.240 | -45,491.240 |
| Crucial | 5 | 240 | 0 | 0 | -47,469.120 | -47,469.120 |
| Crucial | 5 | 250 | 0 | 0 | -49,447.000 | -49,447.000 |
| Crucial | 5 | 260 | 0 | 0 | -51,424.880 | -51,424.880 |
| Crucial | 5 | 270 | 0 | 0 | -53,402.760 | -53,402.760 |
| Crucial | 5 | 280 | 0 | 0 | -55,380.640 | -55,380.640 |
| Crucial | 5 | 290 | 0 | 0 | -57,358.520 | -57,358.520 |
| Crucial | 5 | 300 | 0 | 0 | -59,336.400 | -59,336.400 |
| Crucial | 5 | 310 | 0 | 0 | -61,314.280 | -61,314.280 |
| Crucial | 5 | 320 | 0 | 0 | -63,292.160 | -63,292.160 |
| Crucial | 5 | 330 | 0 | 0 | -65,270.040 | -65,270.040 |
| Crucial | 5 | 340 | 0 | 0 | -67,247.920 | -67,247.920 |
| Crucial | 5 | 350 | 0 | 0 | -69,225.800 | -69,225.800 |
| Crucial | 5 | 360 | 0 | 0 | -71,203.680 | -71,203.680 |
| Crucial | 5 | 370 | 0 | 0 | -73,181.560 | -73,181.560 |
| Crucial | 5 | 380 | 0 | 0 | -75,159.440 | -75,159.440 |
| Crucial | 5 | 390 | 0 | 0 | -77,137.320 | -77,137.320 |
| Crucial | 5 | 400 | 0 | 0 | -79,115.200 | -79,115.200 |
| Crucial | 5 | 410 | 0 | 0 | -81,093.080 | -81,093.080 |
| Crucial | 5 | 420 | 0 | 0 | -83,070.960 | -83,070.960 |
| Crucial | 6 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 6 | 10 | 0 | 0 | -1,730.645 | -1,730.645 |
| Crucial | 6 | 20 | 0 | 0 | -3,461.290 | -3,461.290 |
| Crucial | 6 | 30 | 0 | 0 | -5,191.935 | -5,191.935 |
| Crucial | 6 | 40 | 0 | 0 | -6,922.580 | -6,922.580 |
| Crucial | 6 | 50 | 0 | 0 | -8,653.225 | -8,653.225 |
| Crucial | 6 | 60 | 0 | 0 | -10,383.870 | -10,383.870 |
| Crucial | 6 | 70 | 0 | 0 | -12,114.515 | -12,114.515 |
| Crucial | 6 | 80 | 0 | 0 | -13,845.160 | -13,845.160 |
| Crucial | 6 | 90 | 0 | 0 | -15,575.805 | -15,575.805 |
| Crucial | 6 | 100 | 0 | 0 | -17,306.450 | -17,306.450 |
| Crucial | 6 | 110 | 0 | 0 | -19,037.095 | -19,037.095 |
| Crucial | 6 | 120 | 0 | 0 | -20,767.740 | -20,767.740 |
| Crucial | 6 | 130 | 0 | 0 | -22,498.385 | -22,498.385 |
| Crucial | 6 | 140 | 0 | 0 | -24,229.030 | -24,229.030 |
| Crucial | 6 | 150 | 0 | 0 | -25,959.675 | -25,959.675 |
| Crucial | 6 | 160 | 0 | 0 | -27,690.320 | -27,690.320 |
| Crucial | 6 | 170 | 0 | 0 | -29,420.965 | -29,420.965 |
| Crucial | 6 | 180 | 0 | 0 | -31,151.610 | -31,151.610 |
| Crucial | 6 | 190 | 0 | 0 | -32,882.255 | -32,882.255 |
| Crucial | 6 | 200 | 0 | 0 | -34,612.900 | -34,612.900 |
| Crucial | 6 | 210 | 0 | 0 | -36,343.545 | -36,343.545 |
| Crucial | 6 | 220 | 0 | 0 | -38,074.190 | -38,074.190 |
| Crucial | 6 | 230 | 0 | 0 | -39,804.835 | -39,804.835 |
| Crucial | 6 | 240 | 0 | 0 | -41,535.480 | -41,535.480 |
| Crucial | 6 | 250 | 0 | 0 | -43,266.125 | -43,266.125 |
| Crucial | 6 | 260 | 0 | 0 | -44,996.770 | -44,996.770 |
| Crucial | 6 | 270 | 0 | 0 | -46,727.415 | -46,727.415 |
| Crucial | 6 | 280 | 0 | 0 | -48,458.060 | -48,458.060 |
| Crucial | 6 | 290 | 0 | 0 | -50,188.705 | -50,188.705 |
| Crucial | 6 | 300 | 0 | 0 | -51,919.350 | -51,919.350 |
| Crucial | 6 | 310 | 0 | 0 | -53,649.995 | -53,649.995 |
| Crucial | 6 | 320 | 0 | 0 | -55,380.640 | -55,380.640 |
| Crucial | 6 | 330 | 0 | 0 | -57,111.285 | -57,111.285 |
| Crucial | 6 | 340 | 0 | 0 | -58,841.930 | -58,841.930 |
| Crucial | 6 | 350 | 0 | 0 | -60,572.575 | -60,572.575 |
| Crucial | 6 | 360 | 0 | 0 | -62,303.220 | -62,303.220 |
| Crucial | 6 | 370 | 0 | 0 | -64,033.865 | -64,033.865 |
| Crucial | 6 | 380 | 0 | 0 | -65,764.510 | -65,764.510 |
| Crucial | 6 | 390 | 0 | 0 | -67,495.155 | -67,495.155 |
| Crucial | 6 | 400 | 0 | 0 | -69,225.800 | -69,225.800 |
| Crucial | 6 | 410 | 0 | 0 | -70,956.445 | -70,956.445 |
| Crucial | 6 | 420 | 0 | 0 | -72,687.090 | -72,687.090 |
| Crucial | 7 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 7 | 10 | 0 | 0 | -1,483.410 | -1,483.410 |
| Crucial | 7 | 20 | 0 | 0 | -2,966.820 | -2,966.820 |
| Crucial | 7 | 30 | 0 | 0 | -4,450.230 | -4,450.230 |
| Crucial | 7 | 40 | 0 | 0 | -5,933.640 | -5,933.640 |
| Crucial | 7 | 50 | 0 | 0 | -7,417.050 | -7,417.050 |
| Crucial | 7 | 60 | 0 | 0 | -8,900.460 | -8,900.460 |
| Crucial | 7 | 70 | 0 | 0 | -10,383.870 | -10,383.870 |
| Crucial | 7 | 80 | 0 | 0 | -11,867.280 | -11,867.280 |
| Crucial | 7 | 90 | 0 | 0 | -13,350.690 | -13,350.690 |
| Crucial | 7 | 100 | 0 | 0 | -14,834.100 | -14,834.100 |
| Crucial | 7 | 110 | 0 | 0 | -16,317.510 | -16,317.510 |
| Crucial | 7 | 120 | 0 | 0 | -17,800.920 | -17,800.920 |
| Crucial | 7 | 130 | 0 | 0 | -19,284.330 | -19,284.330 |
| Crucial | 7 | 140 | 0 | 0 | -20,767.740 | -20,767.740 |
| Crucial | 7 | 150 | 0 | 0 | -22,251.150 | -22,251.150 |
| Crucial | 7 | 160 | 0 | 0 | -23,734.560 | -23,734.560 |
| Crucial | 7 | 170 | 0 | 0 | -25,217.970 | -25,217.970 |
| Crucial | 7 | 180 | 0 | 0 | -26,701.380 | -26,701.380 |
| Crucial | 7 | 190 | 0 | 0 | -28,184.790 | -28,184.790 |
| Crucial | 7 | 200 | 0 | 0 | -29,668.200 | -29,668.200 |
| Crucial | 7 | 210 | 0 | 0 | -31,151.610 | -31,151.610 |
| Crucial | 7 | 220 | 0 | 0 | -32,635.020 | -32,635.020 |
| Crucial | 7 | 230 | 0 | 0 | -34,118.430 | -34,118.430 |
| Crucial | 7 | 240 | 0 | 0 | -35,601.840 | -35,601.840 |
| Crucial | 7 | 250 | 0 | 0 | -37,085.250 | -37,085.250 |
| Crucial | 7 | 260 | 0 | 0 | -38,568.660 | -38,568.660 |
| Crucial | 7 | 270 | 0 | 0 | -40,052.070 | -40,052.070 |
| Crucial | 7 | 280 | 0 | 0 | -41,535.480 | -41,535.480 |
| Crucial | 7 | 290 | 0 | 0 | -43,018.890 | -43,018.890 |
| Crucial | 7 | 300 | 0 | 0 | -44,502.300 | -44,502.300 |
| Crucial | 7 | 310 | 0 | 0 | -45,985.710 | -45,985.710 |
| Crucial | 7 | 320 | 0 | 0 | -47,469.120 | -47,469.120 |
| Crucial | 7 | 330 | 0 | 0 | -48,952.530 | -48,952.530 |
| Crucial | 7 | 340 | 0 | 0 | -50,435.940 | -50,435.940 |
| Crucial | 7 | 350 | 0 | 0 | -51,919.350 | -51,919.350 |
| Crucial | 7 | 360 | 0 | 0 | -53,402.760 | -53,402.760 |
| Crucial | 7 | 370 | 0 | 0 | -54,886.170 | -54,886.170 |
| Crucial | 7 | 380 | 0 | 0 | -56,369.580 | -56,369.580 |
| Crucial | 7 | 390 | 0 | 0 | -57,852.990 | -57,852.990 |
| Crucial | 7 | 400 | 0 | 0 | -59,336.400 | -59,336.400 |
| Crucial | 7 | 410 | 0 | 0 | -60,819.810 | -60,819.810 |
| Crucial | 7 | 420 | 0 | 0 | -62,303.220 | -62,303.220 |
| Crucial | 8 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 8 | 10 | 0 | 0 | -1,236.175 | -1,236.175 |
| Crucial | 8 | 20 | 0 | 0 | -2,472.350 | -2,472.350 |
| Crucial | 8 | 30 | 0 | 0 | -3,708.525 | -3,708.525 |
| Crucial | 8 | 40 | 0 | 0 | -4,944.700 | -4,944.700 |
| Crucial | 8 | 50 | 0 | 0 | -6,180.875 | -6,180.875 |
| Crucial | 8 | 60 | 0 | 0 | -7,417.050 | -7,417.050 |
| Crucial | 8 | 70 | 0 | 0 | -8,653.225 | -8,653.225 |
| Crucial | 8 | 80 | 0 | 0 | -9,889.400 | -9,889.400 |
| Crucial | 8 | 90 | 0 | 0 | -11,125.575 | -11,125.575 |
| Crucial | 8 | 100 | 0 | 0 | -12,361.750 | -12,361.750 |
| Crucial | 8 | 110 | 0 | 0 | -13,597.925 | -13,597.925 |
| Crucial | 8 | 120 | 0 | 0 | -14,834.100 | -14,834.100 |
| Crucial | 8 | 130 | 0 | 0 | -16,070.275 | -16,070.275 |
| Crucial | 8 | 140 | 0 | 0 | -17,306.450 | -17,306.450 |
| Crucial | 8 | 150 | 0 | 0 | -18,542.625 | -18,542.625 |
| Crucial | 8 | 160 | 0 | 0 | -19,778.800 | -19,778.800 |
| Crucial | 8 | 170 | 0 | 0 | -21,014.975 | -21,014.975 |
| Crucial | 8 | 180 | 0 | 0 | -22,251.150 | -22,251.150 |
| Crucial | 8 | 190 | 0 | 0 | -23,487.325 | -23,487.325 |
| Crucial | 8 | 200 | 0 | 0 | -24,723.500 | -24,723.500 |
| Crucial | 8 | 210 | 0 | 0 | -25,959.675 | -25,959.675 |
| Crucial | 8 | 220 | 0 | 0 | -27,195.850 | -27,195.850 |
| Crucial | 8 | 230 | 0 | 0 | -28,432.025 | -28,432.025 |
| Crucial | 8 | 240 | 0 | 0 | -29,668.200 | -29,668.200 |
| Crucial | 8 | 250 | 0 | 0 | -30,904.375 | -30,904.375 |
| Crucial | 8 | 260 | 0 | 0 | -32,140.550 | -32,140.550 |
| Crucial | 8 | 270 | 0 | 0 | -33,376.725 | -33,376.725 |
| Crucial | 8 | 280 | 0 | 0 | -34,612.900 | -34,612.900 |
| Crucial | 8 | 290 | 0 | 0 | -35,849.075 | -35,849.075 |
| Crucial | 8 | 300 | 0 | 0 | -37,085.250 | -37,085.250 |
| Crucial | 8 | 310 | 0 | 0 | -38,321.425 | -38,321.425 |
| Crucial | 8 | 320 | 0 | 0 | -39,557.600 | -39,557.600 |
| Crucial | 8 | 330 | 0 | 0 | -40,793.775 | -40,793.775 |
| Crucial | 8 | 340 | 0 | 0 | -42,029.950 | -42,029.950 |
| Crucial | 8 | 350 | 0 | 0 | -43,266.125 | -43,266.125 |
| Crucial | 8 | 360 | 0 | 0 | -44,502.300 | -44,502.300 |
| Crucial | 8 | 370 | 0 | 0 | -45,738.475 | -45,738.475 |
| Crucial | 8 | 380 | 0 | 0 | -46,974.650 | -46,974.650 |
| Crucial | 8 | 390 | 0 | 0 | -48,210.825 | -48,210.825 |
| Crucial | 8 | 400 | 0 | 0 | -49,447.000 | -49,447.000 |
| Crucial | 8 | 410 | 0 | 0 | -50,683.175 | -50,683.175 |
| Crucial | 8 | 420 | 0 | 0 | -51,919.350 | -51,919.350 |
| Crucial | 9 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 9 | 10 | 0 | 0 | -988.940 | -988.940 |
| Crucial | 9 | 20 | 0 | 0 | -1,977.880 | -1,977.880 |
| Crucial | 9 | 30 | 0 | 0 | -2,966.820 | -2,966.820 |
| Crucial | 9 | 40 | 0 | 0 | -3,955.760 | -3,955.760 |
| Crucial | 9 | 50 | 0 | 0 | -4,944.700 | -4,944.700 |
| Crucial | 9 | 60 | 0 | 0 | -5,933.640 | -5,933.640 |
| Crucial | 9 | 70 | 0 | 0 | -6,922.580 | -6,922.580 |
| Crucial | 9 | 80 | 0 | 0 | -7,911.520 | -7,911.520 |
| Crucial | 9 | 90 | 0 | 0 | -8,900.460 | -8,900.460 |
| Crucial | 9 | 100 | 0 | 0 | -9,889.400 | -9,889.400 |
| Crucial | 9 | 110 | 0 | 0 | -10,878.340 | -10,878.340 |
| Crucial | 9 | 120 | 0 | 0 | -11,867.280 | -11,867.280 |
| Crucial | 9 | 130 | 0 | 0 | -12,856.220 | -12,856.220 |
| Crucial | 9 | 140 | 0 | 0 | -13,845.160 | -13,845.160 |
| Crucial | 9 | 150 | 0 | 0 | -14,834.100 | -14,834.100 |
| Crucial | 9 | 160 | 0 | 0 | -15,823.040 | -15,823.040 |
| Crucial | 9 | 170 | 0 | 0 | -16,811.980 | -16,811.980 |
| Crucial | 9 | 180 | 0 | 0 | -17,800.920 | -17,800.920 |
| Crucial | 9 | 190 | 0 | 0 | -18,789.860 | -18,789.860 |
| Crucial | 9 | 200 | 0 | 0 | -19,778.800 | -19,778.800 |
| Crucial | 9 | 210 | 0 | 0 | -20,767.740 | -20,767.740 |
| Crucial | 9 | 220 | 0 | 0 | -21,756.680 | -21,756.680 |
| Crucial | 9 | 230 | 0 | 0 | -22,745.620 | -22,745.620 |
| Crucial | 9 | 240 | 0 | 0 | -23,734.560 | -23,734.560 |
| Crucial | 9 | 250 | 0 | 0 | -24,723.500 | -24,723.500 |
| Crucial | 9 | 260 | 0 | 0 | -25,712.440 | -25,712.440 |
| Crucial | 9 | 270 | 0 | 0 | -26,701.380 | -26,701.380 |
| Crucial | 9 | 280 | 0 | 0 | -27,690.320 | -27,690.320 |
| Crucial | 9 | 290 | 0 | 0 | -28,679.260 | -28,679.260 |
| Crucial | 9 | 300 | 0 | 0 | -29,668.200 | -29,668.200 |
| Crucial | 9 | 310 | 0 | 0 | -30,657.140 | -30,657.140 |
| Crucial | 9 | 320 | 0 | 0 | -31,646.080 | -31,646.080 |
| Crucial | 9 | 330 | 0 | 0 | -32,635.020 | -32,635.020 |
| Crucial | 9 | 340 | 0 | 0 | -33,623.960 | -33,623.960 |
| Crucial | 9 | 350 | 0 | 0 | -34,612.900 | -34,612.900 |
| Crucial | 9 | 360 | 0 | 0 | -35,601.840 | -35,601.840 |
| Crucial | 9 | 370 | 0 | 0 | -36,590.780 | -36,590.780 |
| Crucial | 9 | 380 | 0 | 0 | -37,579.720 | -37,579.720 |
| Crucial | 9 | 390 | 0 | 0 | -38,568.660 | -38,568.660 |
| Crucial | 9 | 400 | 0 | 0 | -39,557.600 | -39,557.600 |
| Crucial | 9 | 410 | 0 | 0 | -40,546.540 | -40,546.540 |
| Crucial | 9 | 420 | 0 | 0 | -41,535.480 | -41,535.480 |
| Crucial | 10 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 10 | 10 | 0 | 0 | -741.705 | -741.705 |
| Crucial | 10 | 20 | 0 | 0 | -1,483.410 | -1,483.410 |
| Crucial | 10 | 30 | 0 | 0 | -2,225.115 | -2,225.115 |
| Crucial | 10 | 40 | 0 | 0 | -2,966.820 | -2,966.820 |
| Crucial | 10 | 50 | 0 | 0 | -3,708.525 | -3,708.525 |
| Crucial | 10 | 60 | 0 | 0 | -4,450.230 | -4,450.230 |
| Crucial | 10 | 70 | 0 | 0 | -5,191.935 | -5,191.935 |
| Crucial | 10 | 80 | 0 | 0 | -5,933.640 | -5,933.640 |
| Crucial | 10 | 90 | 0 | 0 | -6,675.345 | -6,675.345 |
| Crucial | 10 | 100 | 0 | 0 | -7,417.050 | -7,417.050 |
| Crucial | 10 | 110 | 0 | 0 | -8,158.755 | -8,158.755 |
| Crucial | 10 | 120 | 0 | 0 | -8,900.460 | -8,900.460 |
| Crucial | 10 | 130 | 0 | 0 | -9,642.165 | -9,642.165 |
| Crucial | 10 | 140 | 0 | 0 | -10,383.870 | -10,383.870 |
| Crucial | 10 | 150 | 0 | 0 | -11,125.575 | -11,125.575 |
| Crucial | 10 | 160 | 0 | 0 | -11,867.280 | -11,867.280 |
| Crucial | 10 | 170 | 0 | 0 | -12,608.985 | -12,608.985 |
| Crucial | 10 | 180 | 0 | 0 | -13,350.690 | -13,350.690 |
| Crucial | 10 | 190 | 0 | 0 | -14,092.395 | -14,092.395 |
| Crucial | 10 | 200 | 0 | 0 | -14,834.100 | -14,834.100 |
| Crucial | 10 | 210 | 0 | 0 | -15,575.805 | -15,575.805 |
| Crucial | 10 | 220 | 0 | 0 | -16,317.510 | -16,317.510 |
| Crucial | 10 | 230 | 0 | 0 | -17,059.215 | -17,059.215 |
| Crucial | 10 | 240 | 0 | 0 | -17,800.920 | -17,800.920 |
| Crucial | 10 | 250 | 0 | 0 | -18,542.625 | -18,542.625 |
| Crucial | 10 | 260 | 0 | 0 | -19,284.330 | -19,284.330 |
| Crucial | 10 | 270 | 0 | 0 | -20,026.035 | -20,026.035 |
| Crucial | 10 | 280 | 0 | 0 | -20,767.740 | -20,767.740 |
| Crucial | 10 | 290 | 0 | 0 | -21,509.445 | -21,509.445 |
| Crucial | 10 | 300 | 0 | 0 | -22,251.150 | -22,251.150 |
| Crucial | 10 | 310 | 0 | 0 | -22,992.855 | -22,992.855 |
| Crucial | 10 | 320 | 0 | 0 | -23,734.560 | -23,734.560 |
| Crucial | 10 | 330 | 0 | 0 | -24,476.265 | -24,476.265 |
| Crucial | 10 | 340 | 0 | 0 | -25,217.970 | -25,217.970 |
| Crucial | 10 | 350 | 0 | 0 | -25,959.675 | -25,959.675 |
| Crucial | 10 | 360 | 0 | 0 | -26,701.380 | -26,701.380 |
| Crucial | 10 | 370 | 0 | 0 | -27,443.085 | -27,443.085 |
| Crucial | 10 | 380 | 0 | 0 | -28,184.790 | -28,184.790 |
| Crucial | 10 | 390 | 0 | 0 | -28,926.495 | -28,926.495 |
| Crucial | 10 | 400 | 0 | 0 | -29,668.200 | -29,668.200 |
| Crucial | 10 | 410 | 0 | 0 | -30,409.905 | -30,409.905 |
| Crucial | 10 | 420 | 0 | 0 | -31,151.610 | -31,151.610 |
| Crucial | 11 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 11 | 10 | 0 | 0 | -494.470 | -494.470 |
| Crucial | 11 | 20 | 0 | 0 | -988.940 | -988.940 |
| Crucial | 11 | 30 | 0 | 0 | -1,483.410 | -1,483.410 |
| Crucial | 11 | 40 | 0 | 0 | -1,977.880 | -1,977.880 |
| Crucial | 11 | 50 | 0 | 0 | -2,472.350 | -2,472.350 |
| Crucial | 11 | 60 | 0 | 0 | -2,966.820 | -2,966.820 |
| Crucial | 11 | 70 | 0 | 0 | -3,461.290 | -3,461.290 |
| Crucial | 11 | 80 | 0 | 0 | -3,955.760 | -3,955.760 |
| Crucial | 11 | 90 | 0 | 0 | -4,450.230 | -4,450.230 |
| Crucial | 11 | 100 | 0 | 0 | -4,944.700 | -4,944.700 |
| Crucial | 11 | 110 | 0 | 0 | -5,439.170 | -5,439.170 |
| Crucial | 11 | 120 | 0 | 0 | -5,933.640 | -5,933.640 |
| Crucial | 11 | 130 | 0 | 0 | -6,428.110 | -6,428.110 |
| Crucial | 11 | 140 | 0 | 0 | -6,922.580 | -6,922.580 |
| Crucial | 11 | 150 | 0 | 0 | -7,417.050 | -7,417.050 |
| Crucial | 11 | 160 | 0 | 0 | -7,911.520 | -7,911.520 |
| Crucial | 11 | 170 | 0 | 0 | -8,405.990 | -8,405.990 |
| Crucial | 11 | 180 | 0 | 0 | -8,900.460 | -8,900.460 |
| Crucial | 11 | 190 | 0 | 0 | -9,394.930 | -9,394.930 |
| Crucial | 11 | 200 | 0 | 0 | -9,889.400 | -9,889.400 |
| Crucial | 11 | 210 | 0 | 0 | -10,383.870 | -10,383.870 |
| Crucial | 11 | 220 | 0 | 0 | -10,878.340 | -10,878.340 |
| Crucial | 11 | 230 | 0 | 0 | -11,372.810 | -11,372.810 |
| Crucial | 11 | 240 | 0 | 0 | -11,867.280 | -11,867.280 |
| Crucial | 11 | 250 | 0 | 0 | -12,361.750 | -12,361.750 |
| Crucial | 11 | 260 | 0 | 0 | -12,856.220 | -12,856.220 |
| Crucial | 11 | 270 | 0 | 0 | -13,350.690 | -13,350.690 |
| Crucial | 11 | 280 | 0 | 0 | -13,845.160 | -13,845.160 |
| Crucial | 11 | 290 | 0 | 0 | -14,339.630 | -14,339.630 |
| Crucial | 11 | 300 | 0 | 0 | -14,834.100 | -14,834.100 |
| Crucial | 11 | 310 | 0 | 0 | -15,328.570 | -15,328.570 |
| Crucial | 11 | 320 | 0 | 0 | -15,823.040 | -15,823.040 |
| Crucial | 11 | 330 | 0 | 0 | -16,317.510 | -16,317.510 |
| Crucial | 11 | 340 | 0 | 0 | -16,811.980 | -16,811.980 |
| Crucial | 11 | 350 | 0 | 0 | -17,306.450 | -17,306.450 |
| Crucial | 11 | 360 | 0 | 0 | -17,800.920 | -17,800.920 |
| Crucial | 11 | 370 | 0 | 0 | -18,295.390 | -18,295.390 |
| Crucial | 11 | 380 | 0 | 0 | -18,789.860 | -18,789.860 |
| Crucial | 11 | 390 | 0 | 0 | -19,284.330 | -19,284.330 |
| Crucial | 11 | 400 | 0 | 0 | -19,778.800 | -19,778.800 |
| Crucial | 11 | 410 | 0 | 0 | -20,273.270 | -20,273.270 |
| Crucial | 11 | 420 | 0 | 0 | -20,767.740 | -20,767.740 |
| Crucial | 12 | 0 | 0 | 0 | 0.000 | 0.000 |
| Crucial | 12 | 10 | 0 | 0 | -247.235 | -247.235 |
| Crucial | 12 | 20 | 0 | 0 | -494.470 | -494.470 |
| Crucial | 12 | 30 | 0 | 0 | -741.705 | -741.705 |
| Crucial | 12 | 40 | 0 | 0 | -988.940 | -988.940 |
| Crucial | 12 | 50 | 0 | 0 | -1,236.175 | -1,236.175 |
| Crucial | 12 | 60 | 0 | 0 | -1,483.410 | -1,483.410 |
| Crucial | 12 | 70 | 0 | 0 | -1,730.645 | -1,730.645 |
| Crucial | 12 | 80 | 0 | 0 | -1,977.880 | -1,977.880 |
| Crucial | 12 | 90 | 0 | 0 | -2,225.115 | -2,225.115 |
| Crucial | 12 | 100 | 0 | 0 | -2,472.350 | -2,472.350 |
| Crucial | 12 | 110 | 0 | 0 | -2,719.585 | -2,719.585 |
| Crucial | 12 | 120 | 0 | 0 | -2,966.820 | -2,966.820 |
| Crucial | 12 | 130 | 0 | 0 | -3,214.055 | -3,214.055 |
| Crucial | 12 | 140 | 0 | 0 | -3,461.290 | -3,461.290 |
| Crucial | 12 | 150 | 0 | 0 | -3,708.525 | -3,708.525 |
| Crucial | 12 | 160 | 0 | 0 | -3,955.760 | -3,955.760 |
| Crucial | 12 | 170 | 0 | 0 | -4,202.995 | -4,202.995 |
| Crucial | 12 | 180 | 0 | 0 | -4,450.230 | -4,450.230 |
| Crucial | 12 | 190 | 0 | 0 | -4,697.465 | -4,697.465 |
| Crucial | 12 | 200 | 0 | 0 | -4,944.700 | -4,944.700 |
| Crucial | 12 | 210 | 0 | 0 | -5,191.935 | -5,191.935 |
| Crucial | 12 | 220 | 0 | 0 | -5,439.170 | -5,439.170 |
| Crucial | 12 | 230 | 0 | 0 | -5,686.405 | -5,686.405 |
| Crucial | 12 | 240 | 0 | 0 | -5,933.640 | -5,933.640 |
| Crucial | 12 | 250 | 0 | 0 | -6,180.875 | -6,180.875 |
| Crucial | 12 | 260 | 0 | 0 | -6,428.110 | -6,428.110 |
| Crucial | 12 | 270 | 0 | 0 | -6,675.345 | -6,675.345 |
| Crucial | 12 | 280 | 0 | 0 | -6,922.580 | -6,922.580 |
| Crucial | 12 | 290 | 0 | 0 | -7,169.815 | -7,169.815 |
| Crucial | 12 | 300 | 0 | 0 | -7,417.050 | -7,417.050 |
| Crucial | 12 | 310 | 0 | 0 | -7,664.285 | -7,664.285 |
| Crucial | 12 | 320 | 0 | 0 | -7,911.520 | -7,911.520 |
| Crucial | 12 | 330 | 0 | 0 | -8,158.755 | -8,158.755 |
| Crucial | 12 | 340 | 0 | 0 | -8,405.990 | -8,405.990 |
| Crucial | 12 | 350 | 0 | 0 | -8,653.225 | -8,653.225 |
| Crucial | 12 | 360 | 0 | 0 | -8,900.460 | -8,900.460 |
| Crucial | 12 | 370 | 0 | 0 | -9,147.695 | -9,147.695 |
| Crucial | 12 | 380 | 0 | 0 | -9,394.930 | -9,394.930 |
| Crucial | 12 | 390 | 0 | 0 | -9,642.165 | -9,642.165 |
| Crucial | 12 | 400 | 0 | 0 | -9,889.400 | -9,889.400 |
| Crucial | 12 | 410 | 0 | 0 | -10,136.635 | -10,136.635 |
| Crucial | 12 | 420 | 0 | 0 | -10,383.870 | -10,383.870 |

## Discussion

VI and PI returned the same optimal values and policies in these results. Different policies can still attain the same optimal value when actions tie in their Bellman returns. VI used fewer update sweeps for both products; observed wall-clock time varied by product, so these small runs do not imply a universal runtime advantage. A smaller Δ increases the number of inventory states and feasible actions, raising Bellman computation. Shared capacity or purchasing budgets would couple products, expand joint state/action dimensions, and intensify the curse of dimensionality. Dynamic Programming requires known transition probabilities and reward costs so it can compute Bellman expectations.

## Reproducibility and artifacts

Group G=183; `random.seed(183)` and `numpy.random.seed(183)`. Product selection seed: 183. VI/PI tolerance θ=10⁻³; horizon=12 months; policy evaluation trajectories=100; shortage penalty multiplier=2, sensitivity multiplier=5. Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, Pillow 13.0.0.

- Complete implementation and generated tables/figures: [`Python notebooks consolidated/Team_183_DP.ipynb`](Python%20notebooks%20consolidated/Team_183_DP.ipynb). Modular source is in [`Modular Project/src/inventory.py`](Modular%20Project/src/inventory.py), [`Modular Project/src/dynamic_programming.py`](Modular%20Project/src/dynamic_programming.py), [`Modular Project/src/evaluation.py`](Modular%20Project/src/evaluation.py), and [`Modular Project/src/plots.py`](Modular%20Project/src/plots.py).
- Monthly product data: [`outputs/dp/selected_product_monthly.csv`](outputs/dp/selected_product_monthly.csv).
- Combined solver and trajectory metrics: [`outputs/dp/dp_comparison.csv`](outputs/dp/dp_comparison.csv).
- Value and order arrays are available per algorithm in `outputs/dp/{product}_VI_values.csv`, `outputs/dp/{product}_PI_values.csv`, `outputs/dp/{product}_VI_policy.csv`, and `outputs/dp/{product}_PI_policy.csv`; the complete joined 876-state table is printed above.

## Submission and lab evidence

The assignment requires two separate PDFs (MAB and DP). This Markdown report is an editable source report and does not replace those PDFs. The current assignment folder contains DOCX exports but no PDF files. Export both reports to separate PDFs before submitting. The rubric also asks for commented source code in the report; the linked notebooks and modular Python files contain the implementation, so include those source modules as code appendices in the PDF or submit them as clearly identified accompanying code files.


Local execution was used for these results. Complete the authorized Prayogshala run and attach the genuine timestamp, VM ID, and timestamped screenshots. No virtual-lab execution is claimed.
