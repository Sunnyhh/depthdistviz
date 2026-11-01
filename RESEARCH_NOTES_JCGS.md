# Research Notes — Toward a JCGS Submission

**Project:** `depthdistviz` — depth-based visualization of object-oriented data
**Status:** planning document, drafted 2026-09-23
**Purpose:** record the verdict on the anchor-point direction, the candidate contributions, the
simulation design, and the open risks, so the next round of work can be scoped against it.

> **Caveat on citations.** Every reference below is recalled from memory, not verified against the
> literature. Confirm author lists, venues, and years before any of it reaches a draft.

---

## 1. Where the project currently stands

### 1.1 What is implemented

The tool renders three panels — a depth radial plot, a stacked-dot histogram, and a representation
panel — over object data equipped with a metric. Supported metrics (`src/depthdistviz/distances.py`):

| Space | Function |
| --- | --- |
| Euclidean | `euclidean_distance` |
| Functional (discrete $L^p$) | `lp_distance` |
| Planar landmark shapes | `full_procrustes_distance` |
| Sphere $S^2$ | `spherical_geodesic_distance` |

Depth is the metric halfspace depth of Dai & López-Pintado, implemented in
`src/depthdistviz/depth.py`.

### 1.2 What the depth implementation actually computes

For every ordered pair $(a,b)$ of **observed** objects, form the metric halfspace

$$
H_{ab} = \{\omega : d(\omega, x_a) \le d(\omega, x_b)\},
$$

compute its empirical mass $\hat P(H_{ab})$, and set

$$
\hat D(x_q) \;=\; \min\{\, \hat P(H_{ab}) \;:\; x_q \in H_{ab},\; a \neq b \,\}.
$$

Anchors are therefore **pairs drawn from the sample**, and the query set equals the data set.

### 1.3 Two consequences that should drive the paper

**(a) The algorithm is $\Theta(n^3)$.** Building `probabilities` is $O(n^2)$ halfspaces × $n$
observations. Each query then materializes a fresh $n \times n$ boolean mask and a fancy-index copy
of up to $n^2$ floats. Expect an interactive ceiling somewhere around $n \approx 300$–$600$. This is
the motivation section, not an embarrassment.

**(b) The anchor set is part of the estimand, not a tuning knob.** Restricting anchors to observed
objects restricts the achievable bisectors to the $\binom{n}{2}$ bisectors of data pairs. In general
*none of them passes through $x_q$*. Because depth is an **infimum**, a restricted anchor family
produces a **systematic upward bias**. That bias is precisely what determines whether the ordering
displayed in the radial plot is trustworthy.

---

## 2. Verdict on the anchor-point direction

**The idea is sound. The framing is not yet.**

"How should we choose anchor points?" reads to a reviewer as a tuning-parameter study — supplementary
material, not a contribution. Reframe it as:

> **An approximation theory and anytime algorithm for metric halfspace depth, with the anchor set as
> the approximation device.**

There is a clean Euclidean precedent to position against: the random-direction approximation of
Tukey depth, for which Nagy, Dyckerhoff & Mozharovskyi (*EJS*, ~2020) establish uniform convergence
rates for the $k$-direction approximation. The contribution here becomes **the metric-space analogue,
in which "directions" are not freely available but must be synthesized from, or around, the data.**
That is a computational contribution with a statistical core, which is what JCGS rewards.

### 2.1 The structural fact to build on

> **Any anchor subset yields a valid upper bound on the true depth, and that bound decreases
> monotonically as anchors are added.**

This gives an **anytime, progressively refining** algorithm: display approximate depths immediately,
tighten them while the user studies the plot. It ties the computational contribution directly to the
interactive tool rather than bolting it on. This is the strongest single angle available.

---

## 3. Candidate contributions, ranked

### 3.1 The anchor-budget problem *(highest value)*

The $n^3$ comparison count is the wrong cost model for the spaces this tool targets. In
Procrustes shape space, graph space, persistence-diagram space, or SPD matrices a single distance
is itself an optimization, and the $\binom{n}{2}$ evaluations that fill the distance matrix dwarf
everything downstream. The binding resource is **distance evaluations**, not comparisons.

- **Data-pair anchors are free.** $H_{ab}$ is decided for every observation by two entries of
  the existing distance matrix. All $n(n-1)$ data halfspaces cost zero new evaluations. Their
  defect is statistical: no data bisector passes through $x_q$, so the infimum is over too small
  a family and the depth is biased upward.
- **A synthetic anchor costs $n$.** Any new point $\omega$ — geodesic point, midpoint, Fréchet
  mean, perturbation — requires $d(x_i,\omega)$ for all $i$. Paid once, the resulting halfspaces
  are reusable across every query.

> Given a budget of $B$ distance evaluations (≈ $B/n$ synthetic anchors on top of the free data
> pairs), which anchors minimize rank error?

Why this is well posed: (i) the objective is **rank** error, since the radial plot shows an
ordering and uniform bias cancels in ranks; what matters is differential bias across queries.
(ii) Adding anchors is monotone (§2.1), so greedy/sequential selection and a stopping rule are
natural. (iii) There is a real allocation choice between anchors shared by all queries (data-pair
midpoints) and anchors targeted at one query (points near $x_q$ on a geodesic).

**Where the budget binds.** Per anchor the cost is roughly $n\,c_{\text{dist}} + m\,n\,c_{\text{cmp}}$
with $m$ the number of halfspaces built from it. Evaluations dominate only when
$c_{\text{dist}} \gg m\,c_{\text{cmp}}$: SPD matrices, multivariate Wasserstein, persistence
diagrams, tree space, graphs. In $\mathbb{R}^p$, $S^2$, and gridded $L^p$ the identical bias
problem exists but comparisons dominate, and the story reduces to the random-direction Tukey
literature. **Planar Procrustes is borderline** — the distance is closed form, $O(k)$ in
landmarks — so the package's shape example is calibration, not motivation. The simulation suite
needs at least one genuinely expensive-distance space (§4.1).

### 3.2 Query-anchored vs. all-pairs *(run this first)*

Fix one anchor at the query. Then
$$
\hat D_Q(x_q) = \min_{b \ne q} P[q,b],
$$
$n-1$ halfspaces per query instead of $n(n-1)$. Since this family is a subset of all-pairs,
$\hat D_Q \ge \hat D_A$ pointwise.

**Correction to the earlier draft.** This is *not* an $O(n^2)$ method for the in-sample display.
$\hat D_Q$ needs every entry $P[q,b]$ of the mass table, and the table is $n^2$ halfspaces × $n$
points regardless. What query-anchoring removes is stage 2 (the per-query $n \times n$ mask and
minimum). Measured in the project environment (Gaussian data, $\mathbb{R}^3$):

| $n$ | all-pairs | query-anchored |
| --- | --- | --- |
| 100 | 0.007 s | 0.002 s |
| 200 | 0.045 s | 0.011 s |
| 400 | 0.318 s | 0.070 s |

Both scale cubically; the gain is a constant factor ≈ 4. The $n$-fold speedup holds only for a
single **out-of-sample** query without a precomputed table ($O(n^2)$ vs $O(n^3)$).

**What §3.2 actually is:** the first two points on the anchor-budget curve — $n-1$ vs $n(n-1)$
halfspaces, both at zero extra distance evaluations. The question is purely statistical: how much
rank fidelity does the smaller family lose?

Two facts to build on (both verified numerically, seed 0):

- **In $\mathbb{R}^1$ the three depths coincide exactly.** With $x_b$ the nearest neighbour on
  one side, $H_{qb} = \{x \le \tfrac{x_q + x_b}{2}\}$ contains precisely the points $\le x_q$, so
  $\hat D_Q = \hat D_A = $ sample Tukey depth. A theorem for the paper and a unit test for the code.
- **In $\mathbb{R}^2$ the gap appears immediately.** One bivariate-normal sample, $n = 150$:
  mean $\hat D_Q - \hat D_A \approx 0.04$ versus mean $\hat D_A - D_{\text{Tukey}} \approx 0.005$;
  Kendall's $\tau$ against truth 0.97 (all-pairs) vs 0.91 (query-anchored). Single seed, but it
  already suggests ranks *do* change — which makes §3.1 the paper rather than §3.2.


### 3.3 Geodesic anchor refinement

In spaces admitting interpolation — \( S^2 \), Procrustes shape space, SPD matrices — generate anchors
along the geodesic from the query toward each observation,

$$
\omega_{j,t} = \gamma_{x_q \to x_j}(t), \qquad t \in (0,1].
$$

As $t \to 0$ the bisector passes through $x_q$ and the unrestricted infimum is recovered. A schedule
over $t$ yields a bias-reduction ladder with an explicit, interpretable knob.

Contrast deliberately with spaces admitting **no** interpolation (graphs, unstructured metric data),
where only data anchors exist and the anchor-restricted depth is genuinely a *different population
functional*. That contrast is itself worth a section.

### 3.4 Smoothing and anchor optimization

Replace the indicator with a smooth surrogate,

$$
\sigma\!\left(\frac{d(X_i,\omega) - d(X_i,x)}{h}\right).
$$

Two payoffs:

1. **Ties.** In a finite metric space, depths live on a $1/n$ grid, producing heavy ties that

   destabilize any ordering shown in a radial plot. Smoothing resolves them.
2. **Optimization.** The objective becomes differentiable, so on Riemannian spaces the anchor can be

   found by **Riemannian gradient descent** rather than sampling. On non-manifold spaces, run
     discrete descent over a $k$-NN graph of the objects.

Moving from *sampling* anchors to *optimizing* them is a genuine methodological step up.

### 3.5 The right loss function

For a visualization paper the target is **not** $|\hat D - D|$; it is **rank fidelity**:

- Kendall's $\tau$ against the gold-standard ordering
- top-$k$ and bottom-$k$ recall
- correct recovery of the median object
- correct recovery of the outlying objects

Working hypothesis: the number of anchors needed for **rank stability** is far smaller than the
number needed for **value accuracy**. Demonstrating this with evidence is a contribution in itself,
and it supplies a principled **stopping rule** — add anchors until the induced ranking stabilizes.

### 3.6 Which depth axioms survive anchor restriction?

Dai & López-Pintado presumably establish invariance, vanishing at infinity, and level-set properties
for the full functional. Under anchor restriction, **which of those still hold?**

- If restriction breaks an axiom → that is a finding, and it bounds how aggressively anchors may be
pruned.
- If all axioms survive → that is a theorem justifying the entire approach.

Either outcome is publishable. This is the cheapest available route to making the paper *statistical*
rather than purely computational, which is likely the main obstacle to acceptance.

---

## 4. Simulation design

### 4.1 Spaces

Use the four already implemented, and add **at least one non-interpolable space** — graphs, or 1-D
distributions under the Wasserstein metric — so the "anchors must come from the data" case is
concrete rather than hypothetical.

### 4.2 Ground truth

In $\mathbb{R}^2$, exact Tukey depth is computable (cf. Dyckerhoff & Mozharovskyi, *CSDA*, ~2016).
Use low-dimensional Euclidean as the **calibration case** where true approximation error is
measurable, then carry the validated diagnostics into spaces where no ground truth exists. Reviewers
will ask for exactly this bridge; build it deliberately.

### 4.3 Data-generating models

- unimodal
- skewed
- **bimodal** — depth behaves poorly here; report it honestly, it strengthens credibility
- contaminated, 5–10% outliers

### 4.4 Outcome measures

| Measure | Why |
| --- | --- |
| Relative bias of $\hat D$ | Quantifies the upward bias from anchor restriction |
| Kendall's $\tau$ | The loss that actually matters for the display |
| Median recovery | Single most salient element of the representation panel |
| Outlier-detection AUC | Primary applied use case |
| Wall-clock time | Interactivity |
| **Distance-evaluation count** | Portable cost measure, independent of hardware and language |

### 4.5 Baselines

1. All-pairs — current implementation; **zero** extra evaluations; gold standard among free families
2. Query-anchored — $n-1$ halfspaces per query; zero extra evaluations
3. Random data-pair subsets — zero extra evaluations; the free family's budget curve
4. Geodesic-refined — $n$ evaluations per synthetic anchor
5. Data-pair midpoints (shared anchors) — $n$ evaluations per anchor, amortized over all queries
6. Optimized (smoothed surrogate) — $n$ evaluations per gradient step


---

## 5. Further directions worth considering

### 5.1 Uncertainty in the display

Bootstrap the depth ranks and encode stability directly in the radial plot — for instance a band on
the radius. *"Which of these rankings should I believe?"* is the first question any user of the tool
will have, and nothing in the object-data literature currently answers it.

### 5.2 Metric bagplot / depth-quantile representatives

The representation panel currently shows selected objects. Instead show the objects at depth
quantiles $0.5 / 0.25 / 0.1$, together with the diameter or Fréchet variance of each central region.
This is a genuine generalization of the functional boxplot (Sun & Genton) to arbitrary metric spaces,
and it is probably the strongest purely **graphical** novelty available — JCGS is half a graphics
journal.

### 5.3 DD-plots for object data

Depth-versus-depth plots are standard in $\mathbb{R}^p$ and, as far as I know, absent for
metric-space data. Cheap to add, supplies a two-sample comparison tool, and reuses the existing
computation entirely.

### 5.4 Benchmark against competing depths

Lens depth, and the metric depths of Geenens, Nieto-Reyes & Francisci (*Statistics & Computing*,
~2023), are direct competitors and cheaper to compute. A table of **accuracy per distance
evaluation** across depth notions would be strong, citable, and pre-empts the inevitable reviewer
question: *why this depth?*

---

## 6. Risks

### 6.1 Prior art

If Dai & López-Pintado already discuss approximation and anchor sampling, the contribution collapses
to an empirical study. **Read their computational section and supplement carefully before
committing.** If they do cover it, shift the weight onto:

- the anytime algorithm (§2.1)
- smoothed and optimized anchors (§3.4)
- the rank-fidelity loss and stopping rule (§3.5)

— none of which they are likely to have addressed.

### 6.2 Too much engineering, not enough statistics

A speedup plus a software package is a common JCGS rejection. The paper needs **at least one** of:

1. a uniform convergence rate for the anchor approximation,
2. an axiom-preservation result under anchor restriction (§3.6 — cheapest),
3. a characterization of the minimizing anchor.

### 6.3 Reproducibility

JCGS expects a reproducible package. The Python package is an asset; make sure the simulation code,
seeds, and figure scripts ship with it.

---

## 7. Suggested sequencing

1. **Literature check** (§6.1) — gate on this before anything else.
2. **Query-anchored vs. all-pairs experiment** (§3.2) — cheap; it fixes the first two points on
   the budget curve and tells us whether the ranking is already fragile at zero cost. Expected
   outcome from the pilot: it is, so the paper's weight goes to §3.1.

3. **Rank-fidelity metrics and stopping rule** (§3.5) — defines the loss everything else is measured

   against.
4. **Anytime algorithm** (§2.1) — the framing device; integrate into the interactive tool.
5. **Geodesic refinement and smoothed optimization** (§3.3, §3.4).
6. **Axiom-preservation theory** (§3.6).
7. **Full simulation study** (§4).
8. **Graphical extensions** (§5.1, §5.2) as space permits.

---

## 8. References to verify

- Dai, X. & López-Pintado, S. *Tukey's Depth for Object Data.* JASA, ~2023.
- Nagy, S., Dyckerhoff, R. & Mozharovskyi, P. *Uniform convergence rates for the approximated
halfspace and projection depth.* EJS, ~2020.
- Dyckerhoff, R. & Mozharovskyi, P. *Exact computation of the halfspace depth.* CSDA, ~2016.
- Geenens, G., Nieto-Reyes, A. & Francisci, G. *Statistical depth in abstract metric spaces.*
Statistics & Computing, ~2023.
- Liu, Z. & Modarres, R. — lens depth.
- Sun, Y. & Genton, M. — functional boxplots.
- Arribas-Gil, A. & Romo, J. — outliergram.
- Chakraborty, A. & Chaudhuri, P. — spatial depth in Banach spaces.
- Dyckerhoff, R. (~2004) — continuity and convexity properties of depth functions.
