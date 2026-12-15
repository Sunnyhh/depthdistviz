# How shared anchors affect the expected depth gap

[Full profiles](anchor_overlap.py) · [Full-profile results](anchor_overlap_results.csv) · [Pilot forecasts](anchor_pilot.py) · [Pilot results](anchor_pilot_results.csv)

**Research summary.** How much depth accuracy do we lose by selecting $k$ anchors uniformly without replacement? At each depth threshold, count the anchor pairs that achieve it (**abundance**) and how often those pairs share an anchor (**concentration**). Missing a single frequently used anchor can eliminate many useful pairs at once.

Together these profiles determine the first two moments of the useful pair count. We use them to bound the expected depth gap exactly and approximate it by modeling the probability of finding zero useful pairs. The five-point example in section 4 shows why the approximation cannot always be exact.

**Finding.** Accounting for overlap reduced per-query mean absolute error in all 16 simulation settings. At $k=40$ the reduction ranged from 67% to 75%. The approximation still underestimated the mean gap in all 16 settings. Computing the profiles required all pairs, so this experiment establishes predictive value only. Section 6 tests a forecast based on the observed pilot alone.

## Reproduce the experiment

Run the command below from the repository root with Python and NumPy. The saved run used Python 3.11.11 and NumPy 2.4.2. Omit `--csv` and its path to print the results without writing a file.

```sh
python3 exploration/anchor_overlap.py --csv exploration/anchor_overlap_results.csv
```

The script first checks the exact moments and bounds by enumerating subsets on small datasets. It then uses one random stream seeded with 238 for four two-dimensional models, eight datasets of 200 observations per model, and 1,024 random subsets per budget. Each random ordering supplies nested subsets of 10, 20, 40 and 80 anchors, shared across all queries.

Each CSV row averages over datasets and queries. The simulated gap for each query is its mean depth over the 1,024 subsets minus its all-pairs depth. Mean absolute error (MAE) averages the absolute differences between predictions and these per-query simulated gaps. The lower and upper bounds apply to the expected gap. They are distinct from Monte Carlo confidence intervals.

**Scope.** Fix the sample, its metric and a query $x$. Draw $S$ uniformly among all $k$-subsets of the $n$ observed anchors, with $2\le k\le n$. Write $D_*(x)$ for the depth from *all observed pairs*. The only randomness in the expected gap is the choice of $S$. The equations below do not assume independent pairs, a Euclidean embedding or continuous distances. Greedy selection changes the law of $S$.

## 1. Reformulating the minimum as a counting problem

For each unordered pair $e=\{a,b\}$, let $c_x(e)$ be the smallest empirical mass of an orientation of the bisector containing $x$. When the distances tie, consider both closed halfspaces. The depth is $D_S(x)=\min_{e\subseteq S} c_x(e)$.

Fix a tolerance $\epsilon\ge0$ and call a pair useful if $c_x(e)\le D_*(x)+\epsilon$.
Write $N_\epsilon(S)$ for the number of useful pairs in $S$. The minimum fails
to reach the target exactly when every selected pair fails. Thus

$$
\boxed{
\min_{e\subseteq S,\ |e|=2}c_x(e)>D_*(x)+\epsilon
\quad\Longleftrightarrow\quad N_\epsilon(S)=0 .
}
$$

Because the depth excess is nonnegative, integrating the probability of this event gives

$$
\mathbb E_S[D_S(x)-D_*(x)]
=\int_0^{1-D_*(x)}\Pr_S(N_\epsilon=0)\,d\epsilon .
$$

This replaces evaluation of the random minimum by a sequence of counting
problems. For computation use the **absolute mass threshold** $u=D_*(x)+\epsilon$. Draw an edge whenever $c_x(e)\le u$. Two profiles describe the graph as the threshold rises.

* **Abundance** $A(u)=m/\binom n2$, where $m$ is the number of edges.
* **Concentration** $C(u)=W/\binom m2$, where $W=\sum_v\binom{d_v}{2}$ and $d_v$ is the number of edges touching vertex $v$. Set $C=0$ for $m<2$. This is the probability that two distinct uniformly chosen useful edges share an endpoint. At fixed $m$, concentrating degree on fewer vertices increases $C$. For $m\ge2$, randomly placing the edges on the complete graph gives mean concentration $4/(n+1)$.

Write $N$ for the number of useful edges with both endpoints in $S$, and $q_k(u)=\Pr(N=0)$. The depth exceeds $u$ exactly when $N=0$. Since empirical masses are multiples of $1/n$,

$$
\boxed{
\Delta_x(k)=\mathbb E[D_S(x)-D_*(x)]
=\frac1n\sum_{\substack{0\le j<n\\ m(j/n)>0}} q_k(j/n).
}
$$

Equivalently integrate $q_k(D_*+t)$ over $0\le t\le1-D_*$. Thresholds below $D_*$ cancel when subtracting the all-pairs reference. The analogous sum over **all** thresholds gives $\mathbb E[D_S(x)]$ directly.

## 2. Two exact moments from the two profiles

Suppress $u$ for brevity. Put $\pi_r=\binom{k}{r}/\binom{n}{r}$, taking zero if $r>k$. Every useful edge needs two sampled endpoints. Two different useful edges require three endpoints if they overlap and four otherwise. Therefore

$$
\begin{aligned}
\mu&=\mathbb E N=m\pi_2=\binom k2 A,\\
\nu&=\mathbb E[N(N-1)]
=m(m-1)\,[C\pi_3+(1-C)\pi_4],\\
\operatorname{Var}(N)&=\mu+\nu-\mu^2.
\end{aligned}
$$

The incremental effect of concentration on variance at fixed abundance is $m(m-1)(\pi_3-\pi_4)\ge0$. The same expected number of useful pairs can arrive in fewer, more productive subsets. A variance increase alone does not prove that the actual probability of zero increases.

### Guaranteed bounds from a small optimization problem

Let $B=\min(m,\binom{k}{2})$. Minimize or maximize $p_0$ over possible probabilities $p_i$ on $i=0,\ldots,B$ subject to

$$
p_i\ge0,\quad \sum p_i=1,\quad \sum i p_i=\mu,\quad
\sum i(i-1)p_i=\nu.
$$

For $m>0$ put $r=\lfloor 1+\nu/\mu\rfloor$. The solutions are

$$
\boxed{
L_k=\max(0,1-\mu+\nu/B)\le q_k\le
1-\frac{2\mu}{r+1}+\frac{\nu}{r(r+1)}=U_k .
}
$$

**Derivation.** On the integer support, the following two quadratics bound the indicator.

$$
\frac{(i-1)(i-B)}{B}\le\mathbf1\{i=0\}
\le\frac{(i-r)(i-r-1)}{r(r+1)}.
$$

Taking expectations proves the bounds. These polynomials are feasible solutions of the dual moment programs. The upper bound is attained by placing mass at $0,r,r+1$ with zero weight on $r+1$ if $r=B$. For a positive lower bound, use $0,1,B$. For a zero lower bound the moments lie in the convex hull of $(i,i(i-1))$ for $i=1,\ldots,B$, since the upper chord there is $\nu=B(\mu-1)$ and the lower boundary is unchanged for $\mu\ge1$. For $B=1$ the answer is $1-\mu$. These bounds are sharp over count distributions with those moments. Graph constraints can narrow the range.

**A stronger upper bound.** Independently draw $b$ uniform subsets of size $j=\lfloor k/b\rfloor\ge2$, take their union and fill uniformly from its complement to size $k$. By symmetry the completed sample is uniform. A miss in the completed sample requires a miss in every independent block. Thus

$$
q_k\le\min_{1\le b\le\lfloor k/2\rfloor} U_{\lfloor k/b\rfloor}^{\,b}.
$$

Sum the lower and strengthened upper bounds over the thresholds in section 1 to obtain an interval for the expected gap. This remains valid when overlaps are strong.

## 3. A point estimate via constrained optimization

### An exact variational representation

Let $P$ be uniform on the $k$-subsets and fix the threshold $u$. To isolate
the probability of zero useful pairs, put an increasing penalty $s\ge0$ on
subsets with positive count $N(S)$. Optimize over probability distributions
on subsets, keeping the original sampling design as the reference.

$$
\min_Q\ \operatorname{KL}(Q\|P)+s\,\mathbb E_Q N
\quad\text{subject to}\quad
\sum_S Q(S)=1,\quad Q(S)\ge0.
$$

For finite $s$, the optimum has full support because $P$ is positive everywhere
and moving mass to a zero coordinate has derivative $-\infty$. The KKT
stationarity condition with normalization multiplier $\lambda$ is

$$
\log\frac{Q(S)}{P(S)}+1+sN(S)+\lambda=0.
$$

Strict convexity gives a unique solution. Normalizing yields

$$
Q_s(S)=\frac{P(S)e^{-sN(S)}}{Z_s},\qquad
Z_s=\mathbb E_P[e^{-sN}]\ \longrightarrow\ \Pr_P(N=0)=q_k(u).
$$

The minimum objective is $-\log Z_s$. This representation evaluates a random
anchor budget. It does not select an optimal deterministic subset.

Write $y(s)=\mathbb E_{Q_s}N$. Differentiation of the finite sums gives exact identities

$$
y(0)=\mu,\qquad y'(s)=-\operatorname{Var}_{Q_s}(N),
\qquad -\log q_k=\int_0^\infty y(s)\,ds.
$$

### The proposed approximation

**The approximation enters here.** Replace the unknown variance along the entire path by a quadratic that matches the original variance and has unit linear coefficient at zero,

$$
\operatorname{Var}_{Q_s}(N)\approx y(s)+\frac{\eta}{\mu}y(s)^2,
\qquad \eta=\frac{\operatorname{Var}_P(N)}{\mu}-1=\frac{\nu}{\mu}-\mu .
$$

The linear term is motivated by a tilted count dominated by zeros and ones. This approximation can be poor when positive counts occur in large groups. Solving the resulting differential equation gives $y(s)\approx \mu e^{-s}/[1+\eta(1-e^{-s})]$ and hence

$$
\widetilde q_k=\exp[-\mu\,g(\eta)],\qquad
g(z)=\frac{\log(1+z)}{z},\quad g(0)=1.
$$

For $m=0$ set $\widetilde q_k=1$. For $\mu>0,\eta=-1$ the count is deterministic and the miss probability is zero. Clip the estimate to the rigorous interval from section 2 before summing it in section 1. This is an explicit $f(A(\cdot),C(\cdot),k)$ with $n$ fixed. No coefficient was fitted.

For $\eta>0$ the model discounts the number of opportunities because hits cluster. For $-1<\eta<0$ it predicts fewer misses than $e^{-\mu}$. The zero probability is exact for a binomial count under this variance model and in the Poisson limit. Neither distribution is assumed for an arbitrary graph.

Putting the steps together, write $A_x(\epsilon)=A(D_*(x)+\epsilon)$
and evaluate $\eta$ at that same threshold. Before clipping, the proposed equation is

$$
\boxed{
\mathbb E_S[D_S(x)-D_*(x)]\approx
\int_0^{1-D_*(x)}\!
\exp\!\left[
-\binom{k}{2}A_x(\epsilon)
\frac{\log(1+\eta_x(\epsilon,k))}{\eta_x(\epsilon,k)}
\right]d\epsilon .
}
$$

Abundance sets the expected count $\mu$. Concentration enters through
$\eta=\nu/\mu-\mu$, where $\nu$ depends on the number of pairs sharing an anchor.

### An exact diagnostic for the approximation error

What would make the predicted miss probability too small? Assume
$0<q_k<1$, so $y(s)\to0$ and $\eta>-1$. Put $c=\eta/\mu$ and define
$R(s)=\operatorname{Var}_{Q_s}(N)-y(s)-c y(s)^2$. For
$F(y)=\log(1+cy)/c$ (take $F(y)=y$ if $c=0$), the chain rule gives

$$
-\frac{d}{ds}F(y(s))=y(s)+\frac{R(s)}{1+c y(s)}.
$$

Integrating and using $F(\mu)=-\log\widetilde q_k$ gives the exact error
of the **unclipped** formula,

$$
\boxed{\log\frac{q_k}{\widetilde q_k}
=\int_0^\infty\frac{R(s)}{1+c y(s)}\,ds.}
$$

A positive integral means the formula underestimates the chance of missing
all useful pairs. A sufficient condition for a controlled error is
$|R(s)|\le\delta y(s)(1+c y(s))$ uniformly, for $0\le\delta<1$.
Then $\widetilde q_k^{1/(1-\delta)}\le q_k\le
\widetilde q_k^{1/(1+\delta)}$. This condition still needs to be established
for specific graph families. On small samples, enumerating the count
distribution gives both sides of the identity without a simulation model.

## 4. Why a universal exact formula needs more information

Consider the five real observations $0,3,7,12,13$ and use the usual distance. At queries $0$ and $13$ the full depth is $1/5$. At thresholds $1/5,2/5,3/5,4/5$ both queries give the same edge counts $(1,5,9,10)$ and overlapping-pair counts $(0,8,24,30)$. Yet enumerating the ten possible triples gives

| Query | Exact expected gap at $k=3$ | Two-profile estimate | Guaranteed interval |
|---|---:|---:|---:|
| 0 | 0.180 | 0.168 | [0.147, 0.193] |
| 13 | 0.160 | 0.168 | [0.147, 0.193] |

For $k=3$, inclusion–exclusion gives $q_3=1-\mu+(W-T)/\binom n3$, where $T$ counts triangles. At $u=2/5$ the useful graphs have different triangle counts. This example has no distance ties. Higher-order arrangements matter even in one dimension.

At $u=2/5$, both graphs give $\mu=1.5$ and $\widetilde q_3=0.140002$.
The exact miss probabilities are 0.2 at the left endpoint and 0.1 at the
right endpoint. Numerical integration of the section 3 residual gives
$+0.356661$ and $-0.336487$, respectively, agreeing with the two log ratios.
Even the direction of the approximation error can change at fixed moments.

## 5. Numerical check and computational scope

The abundance-only baseline uniformly shuffles the pair costs over all possible edges, giving $q^{\rm shuffle}=\binom{\binom n2-m}{\binom k2}/\binom{\binom n2}{\binom k2}$. The overlap estimate uses the same pair costs with their actual shared endpoints and clips the predicted miss probability to the bounds in section 2.

| Model, $k=40$ | Abundance only | With overlap | Simulated gap | Per-query MAE, abundance only | Per-query MAE, with overlap |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.01366 | 0.01608 | 0.01707 | 0.00342 | 0.00105 |
| Lognormal | 0.01984 | 0.02253 | 0.02364 | 0.00380 | 0.00124 |
| Bimodal | 0.02128 | 0.02442 | 0.02526 | 0.00399 | 0.00100 |
| Contaminated | 0.01624 | 0.01932 | 0.02035 | 0.00411 | 0.00110 |

Across $k=10,20,40,80$ the overlap estimate reduced mean absolute error in all 16 model–budget combinations. It also underestimated the simulated mean in all 16. The comparison tests the approximation with **known profiles**. Computing those profiles already exposes the exact all-pairs depths.

**Route to cheaper estimation.** At a prespecified absolute threshold $u$, draw a uniform pilot of $p\ge3$ anchors and count $m_p,W_p$ inside it. Then $m_p/\pi_2(p)$ and $W_p/\pi_3(p)$ are unbiased for $m,W$. Equivalently, estimate $A$ from the fraction of good pilot pairs and estimate the wedge count from triples. The ratio for $C$ and the resulting gap predictor need separate validation. In particular, a pilot with zero useful edges cannot distinguish an unseen rare event from an impossible event. Plugging pilot moments into the bounds forfeits their guarantee.

A more accessible prediction target for a pilot is the expected improvement between budgets $k<\ell$. It equals $n^{-1}\sum_{j=0}^{n-1}[q_k(j/n)-q_\ell(j/n)]$, so the unknown reference cancels. The hardest case remains extrapolating below the first observed useful mass.

## 6. Forecasting the next doubling

**The missing information.** Condition on the pilot $S_p$. The only pairs that can
improve its depth at $x$ have $c_x(e)<D_{S_p}(x)$. By definition, the pilot
graph contains zero such pairs. Scaling its edge counts cannot reconstruct
that unseen tail. The experiment below asks a narrower question. Can gains
*within* the pilot forecast the gain from one more block of anchors?

Let $Y_j$ be mean depth across the $n$ queries when $j$ anchors have been used.
For $j\le p$, let $y_j$ be the expected mean depth of a uniform $j$-subset
of the pilot, conditional on the pilot. Then $y_p=Y_p$. A uniform subset of
a uniform pilot is marginally uniform among all $j$-subsets. Hence
$\mathbb E[y_j]=\mathbb E[Y_j]$. For each smaller size, estimate $y_j-Y_p$
by applying sections 1–3 to the pilot graph. Use $p$ for the number of vertices
in the inclusion probabilities and keep $n$ as the denominator for empirical
halfspace masses. All queries share the same pilot. The estimate only needs the
$n\times p$ distance block.

**A separate extrapolation assumption.** Set $a=y_{p/4}-y_{p/2}$ and
$b=y_{p/2}-y_p$. For a local mean curve $B+Hj^{-\beta}$, $\beta>0$,
successive doubling gains shrink by the same factor $2^{-\beta}=b/a$.
Using the two estimated gains gives

$$
\boxed{\widehat G_{p\to2p}=\frac{\widehat b^2}{\widehat a},
\qquad G_{p\to2p}=Y_p-Y_{2p}.}
$$

This predicts the mean drop in depth for the **next doubling**. It cannot
certify the remaining gap to all pairs. Even if the mean follows this power
law, the nonlinear ratio of pilot estimates need not be unbiased. Reject the
fit unless $0<\widehat b<\widehat a$. The benchmark records rejections and
uses zero as a preset fallback for scoring. The forecast function itself
returns NaN on rejection.

### Held-out comparison

Run the pilot script from the repository root.

```sh
python3 exploration/anchor_pilot.py --csv exploration/anchor_pilot_results.csv
```

For each model, use 99 independent datasets for calibration and 200 fresh
datasets for testing, with $n=200$. Compute every forecast before revealing
columns 41–80. Evaluate one realized continuation per dataset. The $n\times40$
block includes 7,180 distinct nontrivial distances if symmetry is exploited,
compared with 19,900 for all pairs. The script builds the rectangular block
directly. It caches $n\binom{40}{2}$ pair costs and never requires the full
distance matrix. No wall-clock speedup is claimed.

The first four distributions match section 5. The fifth is uniform on $S^2$
with angular distance. The abundance-only estimate shuffles pair costs in the
pilot. The overlap estimate uses the moment approximation. Both extrapolate
with the ratio above. A simpler comparator averages 32 random half-pilot
subsets and predicts half the gain from 20 to 40 anchors, equivalent to
fixing $\beta=1$. The [results file](anchor_pilot_results.csv) also includes
a ratio estimated from 32 permutations and a constant calibration baseline.

| Model | Mean realized gain | Mean overlap forecast | MAE, abundance | MAE, overlap | MAE, half last gain |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.01118 | 0.00968 | 0.00283 | 0.00220 | 0.00224 |
| Lognormal | 0.01407 | 0.01203 | 0.00374 | 0.00339 | 0.00325 |
| Bimodal | 0.01542 | 0.01395 | 0.00314 | 0.00264 | 0.00278 |
| Contaminated | 0.01251 | 0.01076 | 0.00317 | 0.00270 | 0.00248 |
| Sphere | 0.00392 | 0.00374 | 0.00250 | 0.00248 | 0.00210 |

The overlap forecast reduced MAE relative to abundance alone on all five
test sets, with very little difference on the sphere. Its mean was low in
all five. Halving the previous gain had lower MAE on three. The overlap fit
failed the decay check in two of the 299 sphere datasets and nowhere else.
These are empirical comparisons on one split per model.

### What would justify stopping?

As a diagnostic, calibrate an upper prediction limit for a **single** doubling
using [split conformal prediction](https://arxiv.org/abs/1604.04173). For each
model separately, add the 90th smallest of 99 calibration residuals
$G-\widehat G$ to the forecast. Under exchangeability of calibration and future
scores, the rank of the new score among 100 is uniform with random tie breaking.
This gives at least 90% marginal coverage, averaged over calibration and the
next observation. A fixed calibration sample can give lower coverage.

For an illustrative tolerance of 0.015 in mean depth, skip the doubling when
the calibrated upper limit is at most 0.015. The final column counts decisions
to skip when the realized gain exceeded tolerance, out of all 200 test cases.

| Model | Test coverage | Skips | Incorrect skips |
|---|---:|---:|---:|
| Gaussian | 91% | 125 | 10 |
| Lognormal | 80.5% | 36 | 11 |
| Bimodal | 90% | 0 | 0 |
| Contaminated | 94% | 9 | 1 |
| Sphere | 93% | 200 | 0 |

The lognormal result illustrates the risk of interpreting marginal coverage
as a guarantee among skipped cases. Eleven of the 36 skipped doublings would
have gained more than the tolerance. This experiment does not justify a
repeated stopping rule, transfer to a new distribution, or a rank-fidelity
claim. The next diagnostic is to separate within-pilot miss-probability error
from extrapolation error by comparing against direct subset averages at each
pilot size and tracking the variance residual in section 3.
