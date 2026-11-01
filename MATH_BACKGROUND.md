# Mathematical and Computational Background

**Companion to:** `RESEARCH_NOTES_JCGS.md`
**Drafted:** 2026-09-23
**Purpose:** a self-study path for the mathematics behind the anchor-approximation direction,
written for a statistician without heavy pure-mathematics exposure.

> **Headline:** almost none of what you need is pure mathematics. It is empirical process theory and
> algorithms — both are statistics-department subjects. The geometry requirement is small and
> targeted.

> **Caveat on citations.** References are recalled from memory, not verified. Confirm authors,
> venues, and years before use.

---

## 0. Calibrating expectations on the word "anchor"

There is **no literature on anchors as such.** The term is specific to the Dai & López-Pintado
construction, and no body of work discusses its properties under that name. Three established
literatures each own a piece of it:

| Object in your problem | Established counterpart | Where its properties are studied |
| --- | --- | --- |
| Anchor $\omega$ | **Direction** $u \in S^{p-1}$ in projection / halfspace depth | Random-direction approximation of Tukey depth |
| Bisector $\{d(\cdot,a) = d(\cdot,b)\}$ | **Hyperplane**; Voronoi cell boundary | Metric geometry; computational geometry |
| The class $\mathcal{H} = \{H_{ab}\}$ | A **VC class of sets** | Empirical process theory |

**Practical implication for literature search:** do not search for "anchor." Search for

- *random direction approximation halfspace depth*
- *bisector metric space*
- *VC dimension nearest neighbor* / *VC dimension Voronoi*

The properties you want are stated about **directions** and about **set classes**. Translate them.

---

## 1. Tier 1 — the core investment

### 1.1 Empirical process theory

**Why it matters.** Depth is an infimum over a *class of sets*. Whether $\hat P(H) \to P(H)$
**uniformly over the class** is what makes depth estimable at all, and it is the machinery behind
every convergence rate you would want to prove.

**Concepts to acquire:** Glivenko–Cantelli classes, VC dimension, covering and bracketing numbers,
Rademacher complexity, symmetrization.

**Reading, in order:**

1. **Wainwright, *High-Dimensional Statistics: A Non-Asymptotic Viewpoint*, Chapter 4.**
   Start here. Written for statisticians, non-asymptotic, and Chapter 4 alone covers uniform laws,
   Rademacher complexity, and VC dimension. Budget roughly two weeks of real work.
2. **van der Vaart, *Asymptotic Statistics*, Chapter 19.** Gentler, shorter, more classical. Good as
   a second pass or a lighter first pass.
3. **Boucheron, Lugosi & Massart, *Concentration Inequalities*.** For the concentration half; use as
   reference.
4. van der Vaart & Wellner, *Weak Convergence and Empirical Processes*. The encyclopedia. Cite it,
   do not read it cover to cover.

**The specific question to carry into this reading:**

> Does the class of metric halfspaces have **finite VC dimension** in the spaces I care about?

In $\mathbb{R}^p$, halfspaces have VC dimension $p+1$. In a general metric space, the class
$\{d(\cdot,a) \le d(\cdot,b)\}$ **can have infinite VC dimension**, in which case uniform convergence
fails and the estimator is in serious trouble. Dai & López-Pintado must address this — find *how*,
and find *which spaces they exclude*. Establishing broader sufficient conditions (doubling dimension
is the usual one) would be a genuine contribution.

### 1.2 The one theorem within reach

This is the piece of mathematics most worth chasing: it is elementary, and it directly answers *how
many anchors do I need?*

**Setup.** Let $f(\omega) = P(H(x,\omega))$, so that $D(x) = \inf_\omega f(\omega)$. Draw $M$ iid
anchors $\omega_1,\dots,\omega_M \sim \mu$ and set $\hat D_M(x) = \min_{m \le M} f(\omega_m)$.

**Margin function.** Define the probability of drawing a near-optimal anchor,

$$F(\epsilon) \;=\; \mu\big(\{\omega : f(\omega) \le D(x) + \epsilon\}\big).$$

**Result.** By independence,

$$\Pr\big(\hat D_M - D > \epsilon\big) = \big(1 - F(\epsilon)\big)^M,$$

and therefore

$$\mathbb{E}\big[\hat D_M - D\big] \;=\; \int_0^\infty \big(1 - F(\epsilon)\big)^M \, d\epsilon.$$

If $F(\epsilon) \gtrsim \epsilon^{\alpha}$ as $\epsilon \to 0$, the integral is
$$\boxed{\;\mathbb{E}\big[\hat D_M - D\big] \;=\; O\!\left(M^{-1/\alpha}\right).\;}$$

**Interpretation.** The bias of anchor sampling is governed by a **single exponent $\alpha$**,
measuring how abundant near-optimal anchors are. Nothing else about the space enters at leading
order.

**Euclidean sanity check.** In $\mathbb{R}^p$ with uniformly distributed directions, the minimizing
direction is a critical point, so perturbing by angle $\theta$ changes the mass by $O(\theta^2)$.
Near-optimal directions therefore form a spherical cap of angular radius $\sim\sqrt{\epsilon}$, whose
measure is $\sim \epsilon^{(p-1)/2}$. Hence $\alpha = (p-1)/2$ and the bias is $O(M^{-2/(p-1)})$ —
the familiar curse-of-dimensionality rate, which is reassuring.

**The metric-space contribution.** $(p-1)$ is replaced by an **intrinsic dimension of the anchor
space**. That is a clean novelty statement, and it connects directly to doubling dimension, which is
well studied.

**Before claiming any of this,** check it against Nagy, Dyckerhoff & Mozharovskyi. They may already
have the Euclidean version — that is fine and even helpful; the metric generalization is the target.

---

## 2. Tier 2 — read selectively, as the work demands

### 2.1 Computational geometry

**Goal:** know what is hard, and what has already been tried. Exact Tukey depth is $O(n\log n)$ in
2-D and NP-hard in general dimension, with a well-developed approximation literature.

**Reading:**

- Aloupis, *Geometric measures of data depth* (survey). Short; the fastest orientation. Read first.
- de Berg, Cheong, van Kreveld & Overmars, *Computational Geometry: Algorithms and Applications* —
  chapters on arrangements and Voronoi diagrams.
- Rousseeuw & Ruts — classical depth algorithms.
- Dyckerhoff & Mozharovskyi — exact halfspace depth computation.
- Chan — randomized algorithms for Tukey depth.

**One framing worth internalizing.** The all-pairs computation in `depth.py` is a **column
dominance-counting** problem on the distance matrix: for each pair of columns $(a,b)$, count the rows
with $D[i,a] \le D[i,b]$. This framing delivers a useful, slightly discouraging fact:

> Exact all-pairs computation really is $\Theta(n^3)$, and no clever data structure avoids it.

Therefore **the speedup must come from not evaluating all pairs** — which is precisely the thesis of
the paper. Two exploitable consequences:

1. **Branch and bound.** The quantity sought is a *minimum*, so maintain the incumbent best $\beta$
   and abort counting a candidate halfspace as soon as its partial count exceeds $n\beta$. Randomize
   the row order for good expected pruning.
2. **Bitset packing.** Represent comparisons as packed bit arrays for a large constant-factor win.
   Does not change the asymptotics; changes the interactive ceiling.

### 2.2 Metric geometry — the minimum viable dose

Only three concepts are needed; the rest can be skipped.

| Concept | Why you need it |
| --- | --- |
| **Geodesic spaces** | Determines whether interpolation — and therefore geodesic anchor refinement — is possible at all |
| **Fréchet mean: existence & uniqueness** | Underpins any notion of a central object, and the representation panel |
| **Doubling dimension** | The intrinsic-dimension notion that appears in the rate of §1.2 |

**Reading:**

- **Marron & Dryden, *Object Oriented Data Analysis* (2021).** The statistician's entry point to
  these spaces. Start here.
- **Sturm (2003), *Probability measures on metric spaces of nonpositive curvature*.** Canonical for
  NPC / Hadamard spaces and Fréchet means, written for probabilists rather than geometers.
- Burago, Burago & Ivanov, *A Course in Metric Geometry*. The standard text, but pure-math heavy.
  Reference only.

**One property genuinely worth knowing.** For depth to be continuous, bisector sets should have
**measure zero** under the population distribution. In $\mathbb{R}^p$ this is automatic for
continuous distributions; in less well-behaved metric spaces bisectors can be "fat." This is a
regularity condition you will need to state explicitly, and a good illustration of how a small amount
of geometry buys a necessary assumption.

### 2.3 Optimization on manifolds

Needed only if §3.4 of the research notes (smoothed surrogate + anchor optimization) is pursued.

- **Boumal, *An Introduction to Optimization on Smooth Manifolds*.** Free, modern, readable. Read
  this one.
- Absil, Mahony & Sepulchre, *Optimization Algorithms on Matrix Manifolds*. Free, classic, denser.
- Software: `pymanopt`, `geomstats`. Add `POT` if Wasserstein spaces enter the simulation study.

---

## 3. Concrete plan for the next month

1. **Read Wainwright Chapter 4.** Non-negotiable; everything else compounds off it.
2. **Re-read Dai & López-Pintado with one question in hand:** what regularity conditions do they
   require, and what is the VC dimension of their halfspace class?
3. **Derive the margin-condition bound of §1.2 yourself, then estimate $\alpha$ numerically.**
   Sample anchors, compute $f(\omega)$, plot the empirical $F(\epsilon)$ on log–log axes, and read
   off the slope. Do this in all four currently supported spaces.
4. **Skim Aloupis** for orientation. Read **Boumal** only if step 3 indicates anchor optimization
   will pay.

**Step 3 is the high-leverage one.** It is cheap, it runs on existing code, and it is empirical
rather than theoretical. It will either hand you the paper's central theorem or tell you to drop the
idea — either outcome is worth a week.

---

## 4. Quick reference — search terms that actually work

| Looking for | Search |
| --- | --- |
| Anchor approximation properties | `random direction approximation halfspace depth` |
| Whether uniform convergence holds | `VC dimension halfspace depth`, `Glivenko-Cantelli class` |
| Bisector geometry | `bisector metric space`, `Voronoi diagram metric space` |
| Intrinsic dimension | `doubling dimension`, `doubling measure` |
| Exact/approximate computation | `exact computation Tukey depth`, `NP-hard halfspace depth` |
| Competing object-data depths | `statistical depth metric space`, `lens depth` |
| Central objects | `Frechet mean uniqueness`, `Frechet regression` |
