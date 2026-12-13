# How shared anchors affect the expected depth gap

[Experiment](anchor_overlap.py) · [Results for all 16 settings](anchor_overlap_results.csv)

**Research summary.** How much depth accuracy do we lose by selecting $k$ anchors uniformly without replacement? At each depth threshold, count the anchor pairs that achieve it (**abundance**) and how often those pairs share an anchor (**concentration**). Missing a single frequently used anchor can eliminate many useful pairs at once.

Together these profiles determine the first two moments of the useful pair count. We use them to bound the expected depth gap exactly and approximate it by modeling the probability of finding zero useful pairs. The five-point example in section 4 shows why the approximation cannot always be exact.

**Finding.** Accounting for overlap reduced per-query mean absolute error in all 16 simulation settings. At $k=40$ the reduction ranged from 67% to 75%. The approximation still underestimated the mean gap in all 16 settings. Computing the profiles required all pairs, so this experiment establishes predictive value only. Estimating the profiles cheaply remains open.

## Reproduce the experiment

Run the command below from the repository root with Python and NumPy. The saved run used Python 3.11.11 and NumPy 2.4.2. Omit `--csv` and its path to print the results without writing a file.

```sh
python3 exploration/anchor_overlap.py --csv exploration/anchor_overlap_results.csv
```

The script first checks the exact moments and bounds by enumerating subsets on small datasets. It then uses one random stream seeded with 238 for four two-dimensional models, eight datasets of 200 observations per model, and 1,024 random subsets per budget. Each random ordering supplies nested subsets of 10, 20, 40 and 80 anchors, shared across all queries.

Each CSV row averages over datasets and queries. The simulated gap for each query is its mean depth over the 1,024 subsets minus its all-pairs depth. Mean absolute error (MAE) averages the absolute differences between predictions and these per-query simulated gaps. The lower and upper bounds apply to the expected gap. They are distinct from Monte Carlo confidence intervals.

**Scope.** Fix the sample, its metric and a query $x$. Draw $S$ uniformly among all $k$-subsets of the $n$ observed anchors, with $2\le k\le n$. Write $D_*(x)$ for the depth from *all observed pairs*. The only randomness in the expected gap is the choice of $S$. The equations below do not assume independent pairs, a Euclidean embedding or continuous distances. Greedy selection changes the law of $S$.

## 1. Count how often a random subset succeeds

For each unordered pair $e=\{a,b\}$, let $c_x(e)$ be the smallest empirical mass of an orientation of the bisector containing $x$. When the distances tie, consider both closed halfspaces. The depth is $D_S(x)=\min_{e\subseteq S} c_x(e)$.

Work first at an **absolute mass threshold** $u$. Draw an edge whenever $c_x(e)\le u$. Two profiles describe the graph as the threshold rises.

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

Let $P$ be the uniform distribution on $k$-subsets. For $s\ge0$ minimize over distributions $Q$ on those subsets

$$
\operatorname{KL}(Q\|P)+s\,\mathbb E_Q N.
$$

With the normalization constraint, stationarity gives $\log(Q(S)/P(S))+1+sN(S)+\lambda=0$. The unique minimizer is $Q_s(S)=P(S)e^{-sN(S)}/Z_s$, with $Z_s=\mathbb E_P e^{-sN}$. Its objective value is $-\log Z_s$. As $s$ grows, subsets with useful pairs receive less weight, and $Z_s\to q_k$.

Write $y(s)=\mathbb E_{Q_s}N$. Differentiation of the finite sums gives exact identities

$$
y(0)=\mu,\qquad y'(s)=-\operatorname{Var}_{Q_s}(N),
\qquad -\log q_k=\int_0^\infty y(s)\,ds.
$$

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

## 4. Why a universal exact formula needs more information

Consider the five real observations $0,3,7,12,13$ and use the usual distance. At queries $0$ and $13$ the full depth is $1/5$. At thresholds $1/5,2/5,3/5,4/5$ both queries give the same edge counts $(1,5,9,10)$ and overlapping-pair counts $(0,8,24,30)$. Yet enumerating the ten possible triples gives

| Query | Exact expected gap at $k=3$ | Two-profile estimate | Guaranteed interval |
|---|---:|---:|---:|
| 0 | 0.180 | 0.168 | [0.147, 0.193] |
| 13 | 0.160 | 0.168 | [0.147, 0.193] |

For $k=3$, inclusion–exclusion gives $q_3=1-\mu+(W-T)/\binom n3$, where $T$ counts triangles. At $u=2/5$ the useful graphs have different triangle counts. This example has no distance ties. Higher-order arrangements matter even in one dimension.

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
