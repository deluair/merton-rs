# Mathematical Specification: Structural Credit Risk (`merton-rs`)

**Crate prefix:** `merton` (`merton-core`, `merton-cli`)  
**Precision target:** IEEE-754 `f64`, cross-implementation parity tolerance $\le 10^{-10}$ on latent asset value $V$, asset volatility $\sigma_A$, distance-to-default ($\text{DD}$), expected default frequency ($\text{EDF}$), Black–Cox barrier probabilities/spreads, and Leland / Leland–Toft endogenous default boundary $V_B^*$.

---

## 1. Notation, Probability Space, and Numerical Primitives

Let $(\Omega, \mathcal{F}, \{\mathcal{F}_t\}_{t \ge 0}, \mathbb{P})$ be a filtered probability space supporting a standard Brownian motion $W_t^{\mathbb{P}}$, with equivalent martingale measure $\mathbb{Q}$ under which discounted traded asset prices are martingales.

| Symbol | Meaning | Domain |
|---|---|---|
| $V_t$ | Total unlevered firm asset value at time $t$ | $(0, \infty)$ |
| $E_t$ | Market value of equity at time $t$ | $(0, \infty)$ |
| $D_t$ | Market value of risky debt at time $t$ | $(0, \infty)$ |
| $F$ | Face value / default point of debt | $(0, \infty)$ |
| $T$ | Debt maturity or default horizon (years) | $(0, \infty)$ |
| $r$ | Continuously compounded risk-free rate | $\mathbb{R}$ (typically $r > 0$ for perpetual Leland) |
| $\delta$ | Continuous firm cash-payout yield (dividends + coupons) | $[0, \infty)$ |
| $\mu_A$ | Physical expected total return on firm assets | $\mathbb{R}$ |
| $\sigma_A$ | Instantaneous asset return volatility ($\text{yr}^{-1/2}$) | $(0, \infty)$ |
| $\sigma_E$ | Instantaneous equity return volatility ($\text{yr}^{-1/2}$) | $(0, \infty)$ |
| $K(t)$ | Safety covenant barrier at time $t$ | $(0, V_0)$ |
| $C, P$ | Continuous annual coupon flow; aggregate debt principal | $(0, \infty)$ |
| $\tau$ | Corporate tax rate on interest deductions | $[0, 1)$ |
| $\alpha$ | Proportional bankruptcy cost fraction | $[0, 1)$ |
| $V_B, V_B^*$ | Exogenous / endogenous default asset boundary | $(0, V_0)$ |
| $\phi(x), \Phi(x)$ | Standard normal PDF and CDF | $x \in \mathbb{R}$ |

### 1.1 Fundamental Asset Dynamics

Under the physical measure $\mathbb{P}$ and risk-neutral measure $\mathbb{Q}$, firm asset value follows geometric Brownian motion:
$$
dV_t = (\mu_A - \delta) V_t \, dt + \sigma_A V_t \, dW_t^{\mathbb{P}}
      = (r - \delta) V_t \, dt + \sigma_A V_t \, dW_t^{\mathbb{Q}}.
$$
Over horizon $T$,
$$
\ln V_T = \ln V_0 + \left(\alpha_{\text{drift}} - \tfrac{1}{2}\sigma_A^2\right) T + \sigma_A \sqrt{T} Z, \qquad Z \sim \mathcal{N}(0, 1),
$$
where $\alpha_{\text{drift}} = \mu_A - \delta$ under $\mathbb{P}$ and $\alpha_{\text{drift}} = r - \delta$ under $\mathbb{Q}$.

### 1.2 High-Precision Special Functions and Overflow-Safe Identities

Achieving $10^{-10}$ parity in extreme distress regimes ($d_1, d_2 < -10$) requires full IEEE-754 `f64` tail precision:

1. **Standard normal PDF and CDF:**
   $$
   \phi(x) = \frac{1}{\sqrt{2\pi}} e^{-x^2/2}, \qquad
   \Phi(x) = \frac{1}{2}\operatorname{erfc}\!\left(-\frac{x}{\sqrt{2}}\right).
   $$
   $\operatorname{erfc}(u)$ and the scaled complementary error function
   $$
   \operatorname{erfcx}(u) = e^{u^2} \operatorname{erfc}(u), \qquad u \ge 0,
   $$
   are evaluated with rational Chebyshev minimax approximations (Cody 1969, relative error $< 2 \times 10^{-15}$ across all $u \in \mathbb{R}$).

2. **Log normal CDF $\log \Phi(x)$ and Mills ratio:**
   - For $x \ge -1$: $\log \Phi(x) = \ln\!\bigl(\tfrac{1}{2}\operatorname{erfc}(-x/\sqrt{2})\bigr)$ (or $\operatorname{ln\_1p}(-\Phi(-x))$ when $x > 3$).
   - For $x < -1$: let $u = -x / \sqrt{2} > 0$,
     $$
     \log \Phi(x) = -\frac{x^2}{2} + \ln\!\left(\frac{1}{2}\operatorname{erfcx}\!\left(-\frac{x}{\sqrt{2}}\right)\right),
     $$
     which never underflows to $-\infty$ for $|x| \le 10^{150}$ and retains full 53-bit significand precision.

3. **Inverse normal CDF $\Phi^{-1}(p)$ for $p \in (0, 1)$:**
   Wichura AS 241 / Acklam rational approximation followed by two Halley refinement iterations:
   $$
   x_{k+1} = x_k - \frac{e_k}{1 + \tfrac{1}{2} x_k e_k}, \qquad e_k = \frac{\Phi(x_k) - p}{\phi(x_k)},
   $$
   achieving relative error $< 10^{-15}$ over $[10^{-300}, 1 - 10^{-16}]$.

4. **Overflow-free reflection-principle products $\exp(A)\Phi(z)$:**
   Throughout Black–Cox (1976) and Leland–Toft (1996), terms of the form $\exp(A)\Phi(z)$ appear with $A > 709$ while $\Phi(z) < 10^{-308}$, which naively produces $\infty \times 0 = \text{NaN}$. Whenever $z < 0$, we evaluate:
   $$
   \exp(A)\Phi(z) = \frac{1}{2}\exp\!\left(A - \frac{z^2}{2}\right)\operatorname{erfcx}\!\left(-\frac{z}{\sqrt{2}}\right).
   $$
   For every barrier formula below, algebraic completion of the square guarantees $A - z^2/2 \le 0$ (or $-\rho T$), eliminating overflow across the entire parameter domain.

5. **Compensated summation and numerically stable variance:**
   - Panel aggregations and dot products use Kahan–Babuška–Neumaier compensated summation.
   - Mean and variance use Welford's online recurrence with exact degrees-of-freedom divisor $(n - 1)$ for unbiased sample variance and $n$ for MLE variance.
   - Log-sum-exp for vectors $\mathbf{a} \in \mathbb{R}^m$: $\operatorname{lse}(\mathbf{a}) = a_{\max} + \ln\sum_{j=1}^m \exp(a_j - a_{\max})$.

---

## 2. Merton (1974) Structural Credit Model

**Primary reference:** Merton, R. C. (1974), "On the Pricing of Corporate Debt: The Risk Structure of Interest Rates," *Journal of Finance*, 29(2), 449–470.

### 2.1 Forward Valuation of Equity, Debt, Credit Spread, and Greeks

The firm has a single zero-coupon debt issue with face value $F > 0$ maturing at $T > 0$. At maturity,
$$
E_T = \max(V_T - F, 0), \qquad D_T = \min(V_T, F) = F - \max(F - V_T, 0).
$$
Under $\mathbb{Q}$, equity is a European call option on firm assets $V$ with strike $F$, maturity $T$, risk-free rate $r$, and continuous payout yield $\delta \ge 0$ ($\delta = 0$ in Merton 1974):
$$
E(V, \sigma_A) = V e^{-\delta T} \Phi(d_1) - F e^{-r T} \Phi(d_2),
$$
where
$$
d_1 = \frac{\ln(V/F) + \left(r - \delta + \tfrac{1}{2}\sigma_A^2\right)T}{\sigma_A \sqrt{T}}, \qquad
d_2 = d_1 - \sigma_A \sqrt{T} = \frac{\ln(V/F) + \left(r - \delta - \tfrac{1}{2}\sigma_A^2\right)T}{\sigma_A \sqrt{T}}.
$$
Fundamental Black–Scholes density identity:
$$
V e^{-\delta T} \phi(d_1) = F e^{-r T} \phi(d_2).
$$

**Market value of risky zero-coupon debt:**
$$
D(V, \sigma_A) = V e^{-\delta T} - E(V, \sigma_A) = F e^{-r T}\Phi(d_2) + V e^{-\delta T}\Phi(-d_1).
$$
(For $\delta = 0$, $D + E = V$.)

**Yield to maturity and credit spread** (Merton 1974, Eq. 17):
Define quasi-debt-to-firm ratio $d_{\text{lev}} = \frac{F e^{-rT}}{V e^{-\delta T}}$. Then:
$$
y = -\frac{1}{T}\ln\!\left(\frac{D}{F}\right), \qquad
s = y - r = -\frac{1}{T}\ln\!\left(\Phi(d_2) + \frac{1}{d_{\text{lev}}}\Phi(-d_1)\right).
$$
When $d_2$ is large and positive, $\Phi(d_2) \approx 1$ and we evaluate $s = -\frac{1}{T}\operatorname{ln\_1p}\!\left(\frac{1}{d_{\text{lev}}}\Phi(-d_1) - \Phi(-d_2)\right)$ to avoid cancellation near zero spread.

**Distance-to-default (DD), Default Probability (PD / EDF), and Loss Given Default (LGD):**
- Risk-neutral ($\mathbb{Q}$-measure):
  $$
  \text{DD}_Q = d_2, \qquad \text{PD}_Q = \Phi(-d_2).
  $$
- Physical ($\mathbb{P}$-measure, given expected asset return $\mu_A$):
  $$
  \text{DD}_P = \frac{\ln(V/F) + \left(\mu_A - \delta - \tfrac{1}{2}\sigma_A^2\right)T}{\sigma_A \sqrt{T}}, \qquad
  \text{EDF}_P = \Phi(-\text{DD}_P).
  $$
- Risk-neutral expected conditional recovery and LGD given $V_T < F$:
  $$
  \mathbb{E}^{\mathbb{Q}}[V_T \mid V_T < F] = V e^{(r - \delta)T}\frac{\Phi(-d_1)}{\Phi(-d_2)}, \qquad
  \text{LGD}_Q = 1 - \frac{V e^{(r-\delta)T}}{F}\frac{\Phi(-d_1)}{\Phi(-d_2)} \in (0, 1).
  $$
  For extreme negative $d_2$, $\frac{\Phi(-d_1)}{\Phi(-d_2)}$ is computed via $\exp(\log\Phi(-d_1) - \log\Phi(-d_2))$.

**Equity volatility (Itô's Lemma):**
$$
\sigma_E = \frac{V}{E}\frac{\partial E}{\partial V}\sigma_A = \frac{V e^{-\delta T}\Phi(d_1)}{E}\sigma_A.
$$

**Analytical Greeks:**
$$
\Delta_E = \frac{\partial E}{\partial V} = e^{-\delta T}\Phi(d_1), \qquad
\Gamma_E = \frac{\partial^2 E}{\partial V^2} = \frac{e^{-\delta T}\phi(d_1)}{V\sigma_A\sqrt{T}}, \qquad
\mathcal{V}_E = \frac{\partial E}{\partial \sigma_A} = V e^{-\delta T}\phi(d_1)\sqrt{T},
$$
$$
\rho_E = \frac{\partial E}{\partial r} = F T e^{-rT}\Phi(d_2), \qquad
\Theta_E = -\frac{\partial E}{\partial T} = -\frac{V e^{-\delta T}\phi(d_1)\sigma_A}{2\sqrt{T}} - r F e^{-rT}\Phi(d_2) + \delta V e^{-\delta T}\Phi(d_1).
$$

### 2.2 Exact $2 \times 2$ Newton–Raphson Inverse Solver for $(V, \sigma_A)$

Given observed market equity $E_{\text{obs}} > 0$, equity volatility $\sigma_{E,\text{obs}} > 0$, face value $F > 0$, horizon $T > 0$, $r$, and $\delta \ge 0$, we solve $\mathbf{f}(V, \sigma_A) = \mathbf{0} \in \mathbb{R}^2$ where:
$$
f_1(V, \sigma_A) = V e^{-\delta T}\Phi(d_1) - F e^{-rT}\Phi(d_2) - E_{\text{obs}} = 0,
$$
$$
f_2(V, \sigma_A) = V e^{-\delta T}\Phi(d_1)\sigma_A - \sigma_{E,\text{obs}} E_{\text{obs}} = 0.
$$
Using the product form $f_2$ (rather than the ratio $V e^{-\delta T}\Phi(d_1)\sigma_A / E(V, \sigma_A) - \sigma_{E,\text{obs}}$) eliminates division-by-zero singularities away from the root while defining the identical solution set.

**Exact $2 \times 2$ Analytical Jacobian $J(V, \sigma_A) \in \mathbb{R}^{2 \times 2}$:**
Using $\frac{\partial d_1}{\partial V} = \frac{1}{V\sigma_A\sqrt{T}}$, $\frac{\partial d_1}{\partial \sigma_A} = -\frac{d_2}{\sigma_A}$, and $V e^{-\delta T}\phi(d_1) = F e^{-rT}\phi(d_2)$:
$$
J(V, \sigma_A) =
\begin{pmatrix}
J_{11} & J_{12} \\
J_{21} & J_{22}
\end{pmatrix}
=
\begin{pmatrix}
e^{-\delta T}\Phi(d_1) & V e^{-\delta T}\phi(d_1)\sqrt{T} \\
e^{-\delta T}\!\left[\sigma_A \Phi(d_1) + \dfrac{\phi(d_1)}{\sqrt{T}}\right] & V e^{-\delta T}\!\left[\Phi(d_1) - d_2\phi(d_1)\right]
\end{pmatrix}.
$$

**Theorem 2.1 (Global Non-Singularity of the Merton Jacobian).**
For all $V > 0$, $\sigma_A > 0$, $F > 0$, $T > 0$,
$$
\det J(V, \sigma_A) = V e^{-2\delta T}\Bigl[\Phi(d_1)^2 - d_1 \Phi(d_1)\phi(d_1) - \phi(d_1)^2\Bigr] > 0.
$$
*Proof.* Direct expansion using $d_2 + \sigma_A\sqrt{T} = d_1$ yields $\det J = V e^{-2\delta T} g(d_1)$ where $g(x) = \Phi(x)^2 - x\Phi(x)\phi(x) - \phi(x)^2$. Differentiating gives $g'(x) = \phi(x)\,h(x)$ with $h(x) = (1+x^2)\Phi(x) + x\phi(x)$. Since $h'(x) = 2(x\Phi(x) + \phi(x)) = 2\int_{-\infty}^x \Phi(t)\,dt > 0$ and $\lim_{x\to -\infty} h(x) = 0$, we have $h(x) > 0$ and $g'(x) > 0$ on $\mathbb{R}$. Because $\lim_{x\to -\infty} g(x) = 0$, it follows that $g(x) > 0$ everywhere. $\square$

**Log-domain scaling and positivity preservation:**
In practice $V$ may span $[10^{-3}, 10^{13}]$ while $\sigma_A \in (10^{-3}, 5)$. Defining dimensionless scaled residuals $\tilde{f}_1 = f_1 / E_{\text{obs}}$, $\tilde{f}_2 = f_2 / (\sigma_{E,\text{obs}} E_{\text{obs}})$ and log coordinates $\mathbf{u} = (\ln V, \ln \sigma_A)^\top \in \mathbb{R}^2$, the chain rule yields the $2 \times 2$ scaled Jacobian:
$$
\tilde{J}(\mathbf{u}) =
\operatorname{diag}\!\left(\frac{1}{E_{\text{obs}}}, \frac{1}{\sigma_{E,\text{obs}} E_{\text{obs}}}\right)
J(V, \sigma_A)
\operatorname{diag}(V, \sigma_A).
$$
Each Newton step solves $\tilde{J}(\mathbf{u}^{(k)}) \Delta \mathbf{u}^{(k)} = -\tilde{\mathbf{f}}(\mathbf{u}^{(k)})$ via exact $2 \times 2$ complete-pivoting elimination, with Armijo backtracking line search on merit function $\Psi(\mathbf{u}) = \tfrac{1}{2}\|\tilde{\mathbf{f}}(\mathbf{u})\|_2^2$ ($\mathbf{u}^{(k+1)} = \mathbf{u}^{(k)} + \eta_k \Delta \mathbf{u}^{(k)}$, $\eta_k \in \{1, 1/2, 1/4, \dots\}$), strictly maintaining $V > 0$ and $\sigma_A > 0$.

**Initialization:**
$$
V^{(0)} = E_{\text{obs}} e^{\delta T} + F e^{-(r-\delta)T}, \qquad
\sigma_A^{(0)} = \sigma_{E,\text{obs}}\frac{E_{\text{obs}} e^{\delta T}}{V^{(0)}}.
$$
Stopping criterion: $\max(|\tilde{f}_1|, |\tilde{f}_2|) < \varepsilon_f$ and $\max(|\Delta \ln V|, |\Delta \ln \sigma_A|) < \varepsilon_x$ with default $\varepsilon_f = \varepsilon_x = 10^{-12}$.

**Theorem 2.2 (Exact 1D Analytic Reduction & Guaranteed Bracket Fallback).**
At any root $(V^*, \sigma_A^*)$ of $f_1 = f_2 = 0$, substituting $V e^{-\delta T}\Phi(d_1) = \sigma_{E,\text{obs}} E_{\text{obs}} / \sigma_A$ into $f_1 = 0$ yields:
$$
\Phi(d_2) = \frac{E_{\text{obs}}}{F e^{-rT}}\left(\frac{\sigma_{E,\text{obs}}}{\sigma_A} - 1\right) \in (0, 1).
$$
Hence the unique solution necessarily satisfies the strict analytic bracket:
$$
\sigma_{A,\min} := \frac{E_{\text{obs}}}{E_{\text{obs}} + F e^{-rT}} \sigma_{E,\text{obs}} \;<\; \sigma_A^* \;<\; \sigma_{E,\text{obs}}.
$$
For any $\sigma_A \in (\sigma_{A,\min}, \sigma_{E,\text{obs}})$, $d_2(\sigma_A) = \Phi^{-1}\!\bigl(\tfrac{E_{\text{obs}}}{F e^{-rT}}(\tfrac{\sigma_{E,\text{obs}}}{\sigma_A} - 1)\bigr)$, $d_1(\sigma_A) = d_2(\sigma_A) + \sigma_A\sqrt{T}$, and $V(\sigma_A) = F e^{-(r-\delta)T}\exp\!\bigl(d_2(\sigma_A)\sigma_A\sqrt{T} + \tfrac{1}{2}\sigma_A^2 T\bigr)$ reduce the 2D problem to a continuous 1D root:
$$
\psi(\sigma_A) = \ln\!\bigl(V(\sigma_A) e^{-\delta T}\Phi(d_1(\sigma_A))\sigma_A\bigr) - \ln(\sigma_{E,\text{obs}} E_{\text{obs}}) = 0.
$$
When extreme distress ($d_1 \ll -5$) makes $\det J$ ill-conditioned ($\sim \phi(d_1)^2 / d_1^4$), the solver automatically falls back to Brent's method on $\psi(\sigma_A)$ over $(\sigma_{A,\min}, \sigma_{E,\text{obs}})$ followed by 1–2 Newton polish steps, guaranteeing $10^{-12}$ convergence across all valid inputs.

**Complexity:** $O(1)$ per Newton iteration; typical convergence in $4$–$7$ iterations ($< 1\,\mu\text{s}$ per firm-month).

---

## 3. Bharath–Shumway (2008) KMV Iterative Panel Solver & Naive DD

**Primary references:**
- Bharath, S. T., & Shumway, T. (2008), "Forecasting Default with the Merton Distance to Default Model," *Review of Financial Studies*, 21(3), 1339–1369.
- Vassalou, M., & Xing, Y. (2004), "Default Risk in Equity Returns," *Journal of Finance*, 59(2), 831–868.
- Crosbie, P., & Bohn, J. (2003), "Modeling Default Risk," Moody's KMV Technical Report.
- Duan, J.-C. (1994), "Maximum Likelihood Estimation Using Price Data of the Derivative Contract," *Mathematical Finance*, 4(2), 155–167.

### 3.1 Default Point Construction

Given balance-sheet short-term debt ($\text{STD} \ge 0$, debt in current liabilities) and long-term debt ($\text{LTD} \ge 0$):
$$
F = \text{STD} + \omega_{\text{LTD}} \cdot \text{LTD},
$$
with standard Moody's KMV / Bharath–Shumway default weight $\omega_{\text{LTD}} = 0.5$ (configurable).

### 3.2 Iterative Asset-Value & Volatility Estimation Across Firm Windows

For firm $i$ at evaluation date $t$, consider a trailing historical window of $M \ge 3$ observations $\{(E_j, F_j, r_j, \delta_j)\}_{j=0}^{M-1}$ spaced at $\Delta t = 1 / N_{\text{ppy}}$ years ($N_{\text{ppy}} = 252$ for daily equity history; $N_{\text{ppy}} = 12$ for monthly history), with $n = M - 1$ return intervals and fixed forecasting horizon $T$ (default $T = 1.0$ year).

1. **Initialization ($k = 0$):**
   Compute log equity returns $g_{E,j} = \ln(E_j / E_{j-1})$ for $j = 1, \dots, n$, sample mean $\bar{g}_E = \frac{1}{n}\sum_{j=1}^n g_{E,j}$, and annualized equity volatility with exact Bessel DOF correction ($n - 1$):
   $$
   \hat{\sigma}_E = \sqrt{\frac{N_{\text{ppy}}}{n - 1}\sum_{j=1}^n (g_{E,j} - \bar{g}_E)^2}.
   $$
   Initialize asset volatility via $\sigma_A^{(0)} = \hat{\sigma}_E \frac{E_{M-1}}{E_{M-1} + F_{M-1}}$ (or $\sigma_A^{(0)} = \hat{\sigma}_E$ as in Vassalou–Xing 2004; both converge to the same fixed point).

2. **Asset-value inversion step (inner loop, iteration $k$):**
   Holding $\sigma_A^{(k)}$ fixed, for each $j \in \{0, \dots, M-1\}$ solve the 1D Black–Scholes equation for $V_j^{(k)} > 0$:
   $$
   E_{\text{BS}}\!\left(V_j^{(k)}; F_j, r_j, \delta_j, T, \sigma_A^{(k)}\right) = E_j.
   $$
   **Theorem 3.1 (Global Monotone Quadratic Convergence of Inner 1D Inversion).**
   For fixed $\sigma_A > 0, T > 0, F > 0$, the map $V \mapsto E_{\text{BS}}(V) - E_j$ is strictly increasing ($\Delta_E = e^{-\delta_j T}\Phi(d_1) > 0$) and strictly convex ($\Gamma_E = \frac{e^{-\delta_j T}\phi(d_1)}{V\sigma_A\sqrt{T}} > 0$) on $(0, \infty)$. Starting from $V_j^{[0]} = E_j e^{\delta_j T} + F_j e^{-(r_j - \delta_j)T}$ (where $E_{\text{BS}}(V_j^{[0]}) > E_j$ because European call value strictly exceeds intrinsic value), pure Newton–Raphson
   $$
   V_j^{[m+1]} = V_j^{[m]} - \frac{E_{\text{BS}}(V_j^{[m]}) - E_j}{e^{-\delta_j T}\Phi(d_1(V_j^{[m]}))}
   $$
   generates a strictly decreasing sequence converging quadratically to the unique root $V_j^{(k)} \in (E_j e^{\delta_j T}, V_j^{[0]})$. (If $\Phi(d_1)$ is near machine zero, bracketed Brent on $[E_j e^{\delta_j T}, V_j^{[0]}]$ preserves full $10^{-13}$ precision.)

3. **Volatility update step:**
   Compute implied log asset returns $g_{A,j}^{(k)} = \ln\!\bigl(V_j^{(k)} / V_{j-1}^{(k)}\bigr)$ for $j = 1, \dots, n$, and via Welford's online algorithm:
   $$
   \bar{g}_A^{(k)} = \frac{1}{n}\sum_{j=1}^n g_{A,j}^{(k)}, \qquad
   s_{A}^{2,(k)} = \frac{1}{\text{dof}}\sum_{j=1}^n \left(g_{A,j}^{(k)} - \bar{g}_A^{(k)}\right)^2, \qquad
   \sigma_A^{(k+1)} = \sqrt{N_{\text{ppy}} \cdot s_A^{2,(k)}},
   $$
   where $\text{dof} = n - 1$ for unbiased sample variance (default, matching Bharath–Shumway 2008) or $\text{dof} = n$ for Gaussian MLE.

4. **Convergence criterion:**
   Iterate until $\left|\sigma_A^{(k+1)} - \sigma_A^{(k)}\right| < \varepsilon_{\text{kmv}}$ (default $\varepsilon_{\text{kmv}} = 10^{-12}$; Bharath & Shumway 2008 used $10^{-3}$). Convergence is tracked via the empirical contraction ratio $\rho_k = |\sigma_A^{(k+1)} - \sigma_A^{(k)}| / |\sigma_A^{(k)} - \sigma_A^{(k-1)}|$.

5. **Asset drift estimators & small-sample corrections:**
   Upon convergence at $(\{V_j^*\}_{j=0}^{M-1}, \hat{\sigma}_A)$, the annualized log-return mean is $\hat{\nu}_A = N_{\text{ppy}}\bar{g}_A = \frac{N_{\text{ppy}}}{n}\ln(V_{M-1}^*/V_0^*)$. Supported physical drift estimators $\hat{\mu}_A$:
   - **`LogReturnIto` (exact GBM MLE):** $\hat{\mu}_A = \hat{\nu}_A + \delta_{M-1} + \tfrac{1}{2}\hat{\sigma}_A^2$, so $\hat{\mu}_A - \delta_{M-1} - \tfrac{1}{2}\hat{\sigma}_A^2 = \hat{\nu}_A$.
   - **`ArithmeticMean` (Vassalou–Xing 2004 / Bharath–Shumway 2008 Eq. 6):** $\hat{\mu}_A = \frac{N_{\text{ppy}}}{n}\sum_{j=1}^n \frac{V_j^* - V_{j-1}^*}{V_{j-1}^*}$.
   - **`FloorAtRiskFree`:** $\hat{\mu}_A = \max(\hat{\mu}_{A,\text{LogReturnIto}}, r_{M-1})$.
   - **`RiskFree` ($\mathbb{Q}$-measure):** $\hat{\mu}_A = r_{M-1}$.

   Distance-to-default and EDF at the terminal window date $M - 1$:
   $$
   \text{DD}_{\text{KMV}} = \frac{\ln(V_{M-1}^* / F_{M-1}) + \left(\hat{\mu}_A - \delta_{M-1} - \tfrac{1}{2}\hat{\sigma}_A^2\right)T}{\hat{\sigma}_A \sqrt{T}}, \qquad
   \text{EDF}_{\text{KMV}} = \Phi(-\text{DD}_{\text{KMV}}).
   $$

6. **Finite-sample uncertainty (Exact $\chi^2$ & Delta-Method Standard Errors):**
   Under Gaussian log asset returns, $(n - 1) s_A^2 / (\sigma_A^2 / N_{\text{ppy}}) \sim \chi^2_{n-1}$, yielding:
   $$
   \operatorname{SE}(\hat{\sigma}_A) \approx \frac{\hat{\sigma}_A}{\sqrt{2(n - 1)}}, \qquad
   \operatorname{SE}(\hat{\nu}_A) = \frac{\hat{\sigma}_A}{\sqrt{n / N_{\text{ppy}}}},
   $$
   and first-order Delta-method standard error of $\text{DD}_{\text{KMV}}$ (holding $V_{M-1}^*$ fixed):
   $$
   \operatorname{SE}(\text{DD}) = \sqrt{\frac{T}{n / N_{\text{ppy}}} + \frac{\text{DD}^2}{2(n - 1)}}.
   $$
   Note that exact small-sample bias correction for $\hat{\sigma}_A$ uses $c_4(n) = \sqrt{\frac{2}{n-1}}\frac{\Gamma(n/2)}{\Gamma((n-1)/2)} \approx 1 - \frac{1}{4(n-1)}$ when requested.

### 3.3 Bharath–Shumway (2008) Naive Structural Estimator

Bharath & Shumway (2008, RFS, Section 1.2, Eqs. 9–12) propose a closed-form non-iterative proxy that approximates Merton DD without solving nonlinear equations:
$$
\text{naive }\sigma_D = 0.05 + 0.25\,\sigma_E,
$$
$$
\text{naive }\sigma_V = \frac{E}{E + F}\,\sigma_E + \frac{F}{E + F}\,(0.05 + 0.25\,\sigma_E),
$$
$$
\text{naive DD} = \frac{\ln\!\left(\dfrac{E + F}{F}\right) + \left(\mu_{\text{naive}} - \tfrac{1}{2}(\text{naive }\sigma_V)^2\right)T}{\text{naive }\sigma_V \sqrt{T}}, \qquad
\text{naive EDF} = \Phi(-\text{naive DD}),
$$
where $\mu_{\text{naive}} = r_{i,t-1}$ is the firm's trailing 1-year stock return (or $r$ if unavailable).

### 3.4 Full Firm-Month Panel Complexity

Across a panel of $N_{\text{firms}}$ firms over $N_{\text{months}}$ months with rolling window size $M$:
- Per firm-month KMV solve: $O(N_{\text{outer}} \cdot M \cdot N_{\text{inner}})$ with $N_{\text{outer}} \approx 4\text{--}10$, $N_{\text{inner}} \approx 3\text{--}5$.
- Parallelizing across disjoint firms with $P$ threads via `std::thread::scope`: $O(N_{\text{firms}} N_{\text{months}} M / P)$ with linear speedup and zero lock contention.

---

## 4. Black & Cox (1976) First-Passage Barrier Structural Model

**Primary reference:** Black, F., & Cox, J. C. (1976), "Valuing Corporate Securities: Some Effects of Bond Indenture Provisions," *Journal of Finance*, 31(2), 351–367.  
**Additional references:** Bielecki & Rutkowski (2002, Ch. 3); Lando (2004, Ch. 2); Reiner & Rubinstein (1991).

### 4.1 Safety Covenant Barrier and Log-Distance Process

Bondholders hold a zero-coupon claim of face value $F > 0$ maturing at $T > 0$ protected by an exponential safety covenant barrier:
$$
K(t) = K e^{-\gamma (T - t)} = H_0 e^{\gamma t}, \qquad t \in [0, T],
$$
where $K > 0$ is the terminal barrier at $t = T$, $\gamma \ge 0$ is the barrier growth rate ($\gamma = 0$ recovers a constant barrier $K(t) \equiv K$), and $H_0 = K e^{-\gamma T}$ is the initial barrier at $t = 0$. We require $V_0 > H_0$ for a non-defaulted firm (if $V_0 \le H_0$, default is immediate: $\text{PD} = 1$, $E = 0$, $D = (1 - \alpha) V_0$).

Define the first-passage time $\tau = \inf\{t \in [0, T] : V_t \le K(t)\}$ and transformed log-distance process:
$$
X_t = \ln\!\left(\frac{V_t}{K(t)}\right), \qquad
dX_t = \nu \, dt + \sigma_A \, dW_t, \qquad
X_0 = b := \ln\!\left(\frac{V_0}{H_0}\right) > 0,
$$
where $\nu = \alpha_{\text{drift}} - \gamma - \tfrac{1}{2}\sigma_A^2$, with $\alpha_{\text{drift}} = r - \delta$ under $\mathbb{Q}$ (denote $\nu_Q$) and $\alpha_{\text{drift}} = \mu_A - \delta$ under $\mathbb{P}$ (denote $\nu_P$). Define:
$$
\theta = \frac{\nu}{\sigma_A^2} = \frac{\alpha_{\text{drift}} - \gamma}{\sigma_A^2} - \frac{1}{2}, \qquad
\lambda = \theta_Q + 1 = \frac{r - \delta - \gamma}{\sigma_A^2} + \frac{1}{2}.
$$

### 4.2 Exact First-Passage and Combined Default Probabilities

Let $m_T = \min_{0 \le t \le T} X_t$.

1. **Barrier-breach probability on $[0, T]$** (early default $\tau \le T$):
   $$
   P_{\text{hit}}(T) = \mathbb{P}(\tau \le T)
   = \Phi\!\left(\frac{-b - \nu T}{\sigma_A\sqrt{T}}\right)
   + \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi\!\left(\frac{-b + \nu T}{\sigma_A\sqrt{T}}\right).
   $$
   **Overflow-free form when $z = \frac{-b + \nu T}{\sigma_A\sqrt{T}} < 0$:**
   $$
   \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi(z)
   = \frac{1}{2}\exp\!\left(-\frac{(b + \nu T)^2}{2\sigma_A^2 T}\right)\operatorname{erfcx}\!\left(\frac{b - \nu T}{\sigma_A\sqrt{2T}}\right),
   $$
   since $-2\theta b - z^2/2 = -\frac{(b + \nu T)^2}{2\sigma_A^2 T} \le 0$ identically.

2. **Combined default probability on $[0, T]$** (early breach $\tau \le T$ OR maturity default $V_T < F$):
   Let $y = \max\bigl(\ln(F / K), 0\bigr) \ge 0$. Survival through $T$ is $\{m_T > 0 \text{ and } X_T \ge y\}$:
   $$
   P_{\text{surv}}(T) = \Phi\!\left(\frac{b - y + \nu T}{\sigma_A\sqrt{T}}\right)
   - \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi\!\left(\frac{-b - y + \nu T}{\sigma_A\sqrt{T}}\right),
   $$
   $$
   P_{\text{def}}^{\text{BC}}(T) = 1 - P_{\text{surv}}(T)
   = \Phi\!\left(\frac{y - b - \nu T}{\sigma_A\sqrt{T}}\right)
   + \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi\!\left(\frac{-b - y + \nu T}{\sigma_A\sqrt{T}}\right).
   $$
   **Overflow-free form when $z = \frac{-b - y + \nu T}{\sigma_A\sqrt{T}} < 0$:**
   $$
   \left(\frac{H_0}{V_0}\right)^{2\theta}\Phi(z)
   = \frac{1}{2}\exp\!\left(-\frac{(b - y + \nu T)^2 + 4 b y}{2\sigma_A^2 T}\right)\operatorname{erfcx}\!\left(\frac{b + y - \nu T}{\sigma_A\sqrt{2T}}\right),
   $$
   where the exponent is strictly non-positive for all $b > 0, y \ge 0$.
   - *Merton limit:* As $K \to 0^+$ with $\gamma = 0$, $P_{\text{def}}^{\text{BC}}(T) \to \Phi(-\text{DD}_{\text{Merton}})$ exactly.
   - *Barrier-only limit:* When $K \ge F$, $y = 0$ and $P_{\text{def}}^{\text{BC}}(T) = P_{\text{hit}}(T)$.

### 4.3 Down-and-Out Call Equity, Risky Debt, and Credit Spreads

Let $F_{\text{eff}} = \max(F, K)$ so $y = \ln(F_{\text{eff}} / K) \ge 0$. Define:
$$
h_1 = \frac{b - y + (\nu_Q + \sigma_A^2)T}{\sigma_A\sqrt{T}}, \qquad h_2 = h_1 - \sigma_A\sqrt{T},
$$
$$
h_3 = \frac{-b - y + (\nu_Q + \sigma_A^2)T}{\sigma_A\sqrt{T}}, \qquad h_4 = h_3 - \sigma_A\sqrt{T}.
$$
(When $K \le F$, $h_1 = d_1(V_0, F)$, $h_2 = d_2(V_0, F)$, $h_3 = d_1(H_0^2 / V_0, F)$, and $h_4 = d_2(H_0^2 / V_0, F)$.)

1. **Equity valuation (down-and-out call with zero equity rebate):**
   $$
   E_{\text{BC}} = V_0 e^{-\delta T}\left[\Phi(h_1) - \left(\frac{H_0}{V_0}\right)^{2\lambda}\Phi(h_3)\right]
   - F e^{-r T}\left[\Phi(h_2) - \left(\frac{H_0}{V_0}\right)^{2\theta_Q}\Phi(h_4)\right].
   $$
   Verification: at $V_0 \downarrow H_0$, $h_3 = h_1$, $h_4 = h_2$, and $E_{\text{BC}}(H_0) = 0$.

2. **Risky debt valuation with proportional bankruptcy cost $\alpha \in [0, 1)$:**
   Bondholders receive $F$ at $T$ on survival, $(1 - \alpha)V_T$ at $T$ if $m_T > 0$ and $K < V_T < F$, and $(1 - \alpha)K(\tau)$ at $\tau \le T$ on early breach:
   $$
   D_{\text{BC}} = D_1 + D_2 + D_3,
   $$
   where:
   - Survival face-value repayment:
     $$
     D_1 = F e^{-r T}\left[\Phi(h_2) - \left(\frac{H_0}{V_0}\right)^{2\theta_Q}\Phi(h_4)\right].
     $$
   - Maturity-insolvency recovery (nonzero only when $K < F$):
     $$
     D_2 = (1 - \alpha)V_0 e^{-\delta T}\left[\Phi(k_1) - \left(\frac{H_0}{V_0}\right)^{2\lambda}\Phi(k_3) - \Phi(h_1) + \left(\frac{H_0}{V_0}\right)^{2\lambda}\Phi(h_3)\right],
     $$
     with $k_1 = \frac{b + (\nu_Q + \sigma_A^2)T}{\sigma_A\sqrt{T}}$ and $k_3 = \frac{-b + (\nu_Q + \sigma_A^2)T}{\sigma_A\sqrt{T}}$.
   - Early barrier-breach rebate PV (requiring $\nu_Q^2 + 2(r - \gamma)\sigma_A^2 \ge 0$; let $\rho = r - \gamma$, $\kappa = \sqrt{\nu_Q^2 + 2\rho\sigma_A^2}$):
     $$
     D_3 = (1 - \alpha) H_0 \left[\left(\frac{H_0}{V_0}\right)^{\frac{\nu_Q - \kappa}{\sigma_A^2}}\Phi\!\left(\frac{-b - \kappa T}{\sigma_A\sqrt{T}}\right)
     + \left(\frac{H_0}{V_0}\right)^{\frac{\nu_Q + \kappa}{\sigma_A^2}}\Phi\!\left(\frac{-b + \kappa T}{\sigma_A\sqrt{T}}\right)\right].
     $$
   **Conservation identity:** When $\delta = 0$ and $\alpha = 0$ (original frictionless Black & Cox 1976), $\kappa = |r - \gamma + \tfrac{1}{2}\sigma_A^2|$ and $E_{\text{BC}} + D_1 + D_2 + D_3 = V_0$ identically.
   **Overflow-free form of $D_3$:** For either term with negative normal argument, completing the square reduces both exponents identically to $-\frac{(b + \nu_Q T)^2}{2\sigma_A^2 T} - \rho T$.

3. **Yield and credit spread:**
   $$
   y_{\text{BC}} = -\frac{1}{T}\ln\!\left(\frac{D_{\text{BC}}}{F}\right), \qquad s_{\text{BC}} = y_{\text{BC}} - r.
   $$

4. **Analytical barrier Delta $\Delta_{E,\text{BC}} = \frac{\partial E_{\text{BC}}}{\partial V_0}$:**
   Using $V_0 e^{-\delta T}\phi(h_1) = F e^{-rT}\phi(h_2)$ and $V_0 e^{-\delta T}(H_0/V_0)^{2\lambda}\phi(h_3) = F e^{-rT}(H_0/V_0)^{2\theta_Q}\phi(h_4)$ (for $K \le F$):
   $$
   \Delta_{E,\text{BC}} = e^{-\delta T}\left[\Phi(h_1) + (2\lambda - 1)\left(\frac{H_0}{V_0}\right)^{2\lambda}\Phi(h_3)\right]
   - 2\theta_Q \frac{F e^{-rT}}{V_0}\left(\frac{H_0}{V_0}\right)^{2\theta_Q}\Phi(h_4)
   $$
   (plus boundary density correction when $K > F$). Equity volatility follows $\sigma_{E,\text{BC}} = \frac{V_0}{E_{\text{BC}}}\Delta_{E,\text{BC}}\sigma_A$, permitting inverse calibration of $(V_0, \sigma_A)$ under a barrier specification via $2 \times 2$ damped Newton–Raphson.

---

## 5. Leland (1994) Perpetual & Leland–Toft (1996) Finite-Maturity Endogenous Default

**Primary references:**
- Leland, H. E. (1994), "Corporate Debt Value, Bond Covenants, and Optimal Capital Structure," *Journal of Finance*, 49(4), 1213–1252.
- Leland, H. E., & Toft, K. B. (1996), "Optimal Capital Structure, Endogenous Bankruptcy, and the Term Structure of Credit Spreads," *Journal of Finance*, 51(3), 987–1019.

### 5.1 Fundamental ODE and Characteristic Exponents

For any time-homogeneous claim $F(V)$ paying continuous flow $k$ on $(V_B, \infty)$ under $dV_t = (r - \delta)V_t\,dt + \sigma V_t\,dW_t^{\mathbb{Q}}$ ($r > 0$, $\delta \ge 0$, $\sigma > 0$):
$$
\frac{1}{2}\sigma^2 V^2 F''(V) + (r - \delta)V F'(V) - r F(V) + k = 0.
$$
Define the characteristic parameters:
$$
a = \frac{r - \delta - \tfrac{1}{2}\sigma^2}{\sigma^2}, \qquad
z = \frac{\sqrt{\left(r - \delta - \tfrac{1}{2}\sigma^2\right)^2 + 2 r \sigma^2}}{\sigma^2} = \sqrt{a^2 + \frac{2r}{\sigma^2}}, \qquad
x = a + z > 0.
$$
When $\delta = 0$ (original Leland 1994), $z = \frac{r}{\sigma^2} + \frac{1}{2}$ and $x = \frac{2r}{\sigma^2}$. The Arrow–Debreu default claim (PV of $\$1$ at first passage to $V_B < V$) is:
$$
p_B(V) = \mathbb{E}^{\mathbb{Q}}\!\left[e^{-r\tau_B}\right] = \left(\frac{V}{V_B}\right)^{-x}.
$$

### 5.2 Leland (1994) Perpetual Model: Valuation & Endogenous Default

Given perpetual coupon $C > 0$, tax rate $\tau \in [0, 1)$, bankruptcy cost $\alpha \in [0, 1)$, and default boundary $V_B < V$:

$$
D(V; V_B) = \frac{C}{r}\left[1 - \left(\frac{V}{V_B}\right)^{-x}\right] + (1 - \alpha)V_B \left(\frac{V}{V_B}\right)^{-x},
$$
$$
TB(V; V_B) = \frac{\tau C}{r}\left[1 - \left(\frac{V}{V_B}\right)^{-x}\right], \qquad
BC(V; V_B) = \alpha V_B \left(\frac{V}{V_B}\right)^{-x},
$$
$$
v(V; V_B) = V + TB(V; V_B) - BC(V; V_B)
= V + \frac{\tau C}{r}\left[1 - \left(\frac{V}{V_B}\right)^{-x}\right] - \alpha V_B \left(\frac{V}{V_B}\right)^{-x},
$$
$$
E(V; V_B) = v(V; V_B) - D(V; V_B)
= V - \frac{(1 - \tau)C}{r} + \left[\frac{(1 - \tau)C}{r} - V_B\right]\left(\frac{V}{V_B}\right)^{-x}.
$$

#### 5.2.1 Unprotected Debt (Endogenous Smooth-Pasting Boundary)

Equity holders choose $V_B$ to maximize $E(V; V_B)$, yielding the smooth-pasting condition $\left.\frac{\partial E}{\partial V}\right|_{V = V_B^*} = 0$:
$$
V_B^* = \frac{x}{1 + x}\,\frac{(1 - \tau)C}{r}
\qquad \left(\text{for } \delta = 0:\; V_B^* = \frac{(1 - \tau)C}{r + \tfrac{1}{2}\sigma^2}\right).
$$
Second-order optimality holds strictly: $\left.\frac{\partial^2 E}{\partial V^2}\right|_{V_B^*} = \frac{x}{V_B^*} > 0$.

**Optimal capital structure ($C^*, L^*, V_B^*, v^*$) for unprotected debt ($\tau > 0$):**
Writing $V_B^*(C) = \beta C$ with $\beta = \frac{x(1-\tau)}{r(1+x)}$, maximizing the strictly concave function $C \mapsto v(V; C)$ gives $\frac{\partial v}{\partial C} = 0$:
$$
h := \frac{V_B^*}{V} = \left[1 + x + \alpha x \frac{1 - \tau}{\tau}\right]^{-1/x} \in (0, 1),
$$
$$
C^* = V \cdot \frac{r(1 + x)}{x(1 - \tau)}\,h, \qquad
V_B^* = V \cdot h, \qquad
v^* = V\left(1 + \frac{\tau}{1 - \tau}\,h\right), \qquad
L^* = \frac{D(V; C^*)}{v^*}.
$$
When $\tau = 0$ and $\alpha > 0$, $C^* = 0, L^* = 0, v^* = V$. Because $D(V; C^*)$ and $v^*$ are homogeneous of degree 1 in $V$, optimal leverage $L^*$ and optimal credit spread $s^* = C^*/D(V; C^*) - r$ are scale-invariant.

#### 5.2.2 Protected Debt (Positive Net-Worth Covenant)

Under Leland (1994, Section V), a positive net-worth covenant triggers reorganization at $V_B = C / r$ (par principal value, requiring $V > C/r$):
$$
D_{\text{prot}}(V) = \frac{C}{r}\left[1 - \alpha\left(\frac{V}{C/r}\right)^{-x}\right], \qquad
v_{\text{prot}}(V) = V + \frac{\tau C}{r} - (\tau + \alpha)\frac{C}{r}\left(\frac{C}{rV}\right)^x.
$$
Optimal protected coupon (for $\tau > 0$):
$$
C^*_{\text{prot}} = r V \left[\frac{\tau}{(1 + x)(\tau + \alpha)}\right]^{1/x}, \qquad
V_{B,\text{prot}}^* = \frac{C^*_{\text{prot}}}{r} < V.
$$
For an arbitrary exogenous covenant floor $V_B^{\text{cov}}$, the effective default boundary is $V_{B,\text{eff}} = \max(V_B^*, V_B^{\text{cov}})$.

#### 5.2.3 Credit Spread, Equity Volatility, and Horizon Default Probability

- Credit spread: $s = \frac{C}{D(V)} - r$.
- Equity delta and volatility at $V_B^*$:
  $$
  \frac{\partial E}{\partial V} = 1 - \left(\frac{V}{V_B^*}\right)^{-(x + 1)}, \qquad
  \sigma_E = \frac{V}{E(V)}\frac{\partial E}{\partial V}\sigma.
  $$
- Cumulative horizon-$T$ default probability (under $\mathbb{P}$ or $\mathbb{Q}$): evaluated via constant-barrier $P_{\text{hit}}(T)$ from Section 4.2 with $H_0 = V_B^*$ and $\gamma = 0$.

### 5.3 Leland & Toft (1996) Finite-Maturity Stationary Rollover Debt

The firm continuously issues debt of maturity $T > 0$ at principal rate $p = P/T$ and coupon rate $c = C/T$, maintaining constant aggregate principal $P$ and total coupon flow $C$. Upon default at constant endogenous boundary $V_B < V$, bondholders recover $(1 - \alpha)V_B$ shared equally across all maturities ($\rho_{\text{rec}} = (1 - \alpha)V_B / T$ per cohort).

Let $b = \ln(V / V_B) > 0$, with $a$ and $z$ from Section 5.1. For remaining maturity $t \in (0, T]$, define:
$$
h_1(t) = \frac{-b - a\sigma^2 t}{\sigma\sqrt{t}}, \qquad h_2(t) = \frac{-b + a\sigma^2 t}{\sigma\sqrt{t}},
$$
$$
q_1(t) = \frac{-b - z\sigma^2 t}{\sigma\sqrt{t}}, \qquad q_2(t) = \frac{-b + z\sigma^2 t}{\sigma\sqrt{t}},
$$
$$
F(t) = \Phi(h_1(t)) + \left(\frac{V}{V_B}\right)^{-2a}\Phi(h_2(t)), \qquad
G(t) = \left(\frac{V}{V_B}\right)^{-a+z}\Phi(q_1(t)) + \left(\frac{V}{V_B}\right)^{-a-z}\Phi(q_2(t)).
$$

1. **Single-cohort bond value $d(V; V_B, t)$** (Leland & Toft 1996, Eq. 1):
   $$
   d(V; V_B, t) = \frac{C}{rT} + e^{-rt}\left(\frac{P}{T} - \frac{C}{rT}\right)\bigl(1 - F(t)\bigr)
   + \left(\frac{(1 - \alpha)V_B}{T} - \frac{C}{rT}\right)G(t).
   $$

2. **Aggregate debt value $D(V; V_B, T) = \int_0^T d(V; V_B, t)\,dt$** (Leland & Toft 1996, Eq. 7):
   $$
   D(V; V_B, T) = \frac{C}{r} + \left(P - \frac{C}{r}\right)\left(\frac{1 - e^{-rT}}{rT} - \mathcal{I}(T)\right)
   + \left((1 - \alpha)V_B - \frac{C}{r}\right)\mathcal{J}(T),
   $$
   where the exact normalized integrals are:
   $$
   \mathcal{I}(T) = \frac{1}{T}\int_0^T e^{-rt}F(t)\,dt = \frac{1}{rT}\bigl(G(T) - e^{-rT}F(T)\bigr),
   $$
   $$
   \mathcal{J}(T) = \frac{1}{T}\int_0^T G(t)\,dt
   = \frac{1}{z\sigma\sqrt{T}}\left[-\left(\frac{V}{V_B}\right)^{-a+z}\Phi(q_1(T))q_1(T)
   + \left(\frac{V}{V_B}\right)^{-a-z}\Phi(q_2(T))q_2(T)\right].
   $$
   Both $F(t)$, $G(t)$, and $\mathcal{J}(T)$ use the overflow-free $\operatorname{erfcx}$ identity of Section 1.2 whenever any normal argument is negative.

3. **Total firm value and equity:**
   Because the debt profile is stationary, $TB(V; V_B)$, $BC(V; V_B)$, and $v(V; V_B)$ retain their exact Section 5.2 closed forms, and $E(V; V_B, T) = v(V; V_B) - D(V; V_B, T)$.

4. **Endogenous default boundary $V_B^*(T)$** (Leland & Toft 1996, Eq. 11):
   Evaluating the smooth-pasting condition $\left.\frac{\partial E}{\partial V}\right|_{V = V_B^*} = 0$ and noting the exact cancellation $\phi(z\sigma\sqrt{T}) = e^{-rT}\phi(a\sigma\sqrt{T})$:
   $$
   A_0(T) := -\left.\frac{\partial \mathcal{I}(T)}{\partial b}\right|_{b=0}
   = \frac{1}{rT}\left[a - z + 2z\Phi(z\sigma\sqrt{T}) - 2a e^{-rT}\Phi(a\sigma\sqrt{T})\right],
   $$
   $$
   B_0(T) := -\left.\frac{\partial \mathcal{J}(T)}{\partial b}\right|_{b=0}
   = a + \left(z + \frac{1}{z\sigma^2 T}\right)\bigl(2\Phi(z\sigma\sqrt{T}) - 1\bigr) + \frac{2\phi(z\sigma\sqrt{T})}{\sigma\sqrt{T}},
   $$
   yielding the exact closed-form endogenous default boundary:
   $$
   V_B^*(T) = \frac{\dfrac{C}{r}\bigl(B_0(T) - A_0(T) - x\tau\bigr) + P\,A_0(T)}{1 + x\alpha + (1 - \alpha)B_0(T)}.
   $$
   *Limit checks:*
   - As $T \to \infty$: $A_0(T) \to 0$, $B_0(T) \to x$, and $V_B^*(T) \to \frac{x}{1+x}\frac{(1-\tau)C}{r}$ (exact Leland 1994 limit).
   - As $T \to 0^+$: $A_0(T), B_0(T) \sim \frac{4\phi(0)}{\sigma\sqrt{T}}$, $B_0(T) - A_0(T) = O(1)$, and $V_B^*(T) \to \frac{P}{1-\alpha}$ (short-term rollover fragility limit, Leland & Toft 1996, p. 994).

5. **Credit spread term structure $s(T)$ and par-issued optimal capital structure:**
   - For arbitrary $(C, P)$, the continuously compounded yield $y(T)$ of a newly issued cohort solves:
     $$
     d(V; V_B^*, T) = \frac{C}{y T}\left(1 - e^{-y T}\right) + \frac{P}{T} e^{-y T},
     $$
     strictly decreasing in $y \in (-1/T, \infty)$, solved to $10^{-13}$ via 1D Newton–Raphson with exact derivative $\frac{\partial d_{\text{rf}}}{\partial y}$, giving $s(T) = y(T) - r$.
   - For par-issued debt ($d(V_0; V_B^*(C, P), T) = P/T$), a 1D Brent/Newton root-finder solves for par coupon $C_{\text{par}}(P)$ at which $s(T) = C_{\text{par}}(P)/P - r$.
   - Optimal capital structure $(P^*, C_{\text{par}}(P^*), L^*)$ maximizes $v(V_0; V_B^*(C_{\text{par}}(P), P))$ over $P \in (0, P_{\max})$ via golden-section / Brent 1D optimization, with $P_{\max}$ bounded by solvency $V_B^*(C_{\text{par}}(P), P) < V_0$.

---

## 6. Parallel Multi-Firm Credit-Cycle Stress Sweeps

### 6.1 Stress Transformation and Factor Shocks

Given a cross-section of $N$ firms $\{i = 1, \dots, N\}$ and a grid of $S$ macro-financial scenarios $\{\omega_1, \dots, \omega_S\}$, each scenario applies:
$$
V_i(\omega) = V_i \exp\!\bigl(\Delta_{\ln V}(\omega) \cdot \beta_i\bigr), \qquad
\sigma_{A,i}(\omega) = m_\sigma(\omega)\,\sigma_{A,i}, \qquad
r_i(\omega) = r_i + \Delta r(\omega),
$$
with optional structural shifts $\delta_i(\omega) = \max(0, \delta_i + \Delta\delta(\omega))$, $\alpha_i(\omega) = \operatorname{clamp}(\alpha_i + \Delta\alpha(\omega), 0, 1 - \epsilon)$, $\tau_i(\omega) = \operatorname{clamp}(\tau_i + \Delta\tau(\omega), 0, 1 - \epsilon)$, and barrier multiplier $K_i(\omega) = m_K(\omega) K_i$. Here $\beta_i > 0$ is firm $i$'s asset-cycle sensitivity (default $\beta_i = 1.0$).

### 6.2 Cross-Sectional Portfolio Metrics & Vasicek Systemic Tail Loss

For each scenario $\omega$, we re-solve the chosen structural model (`Merton`, `BlackCox`, `Leland`, or `LelandToft`) across all $N$ firms and compute:
1. **Equal-weighted & debt-weighted aggregates:** mean $\text{DD}$, median $\text{DD}$, mean $\text{EDF}$, debt-weighted credit spread $\bar{s}_D = \frac{\sum_i F_i s_i}{\sum_i F_i}$, total debt market value $\sum_i D_i$, total equity value $\sum_i E_i$.
2. **Expected credit loss & distressed debt-at-risk:**
   $$
   \text{EL}(\omega) = \sum_{i=1}^N F_i\,\text{PD}_i(\omega)\,\text{LGD}_i(\omega), \qquad
   \text{DebtAtRisk}(\omega; \theta_{\text{DD}}) = \frac{\sum_{i=1}^N F_i\,\mathbf{1}_{\{\text{DD}_i(\omega) < \theta_{\text{DD}}\}}}{\sum_{i=1}^N F_i}.
   $$
3. **Vasicek (2002) single-factor portfolio Credit VaR & Expected Shortfall:**
   Under common macro factor correlation $\rho \in (0, 1)$ and confidence quantile $q \in (0, 1)$, firm $i$'s stressed conditional default probability is:
   $$
   \text{PD}_i^{\text{cond}}(q; \rho) = \Phi\!\left(\frac{\Phi^{-1}(\text{PD}_i(\omega)) + \sqrt{\rho}\,\Phi^{-1}(q)}{\sqrt{1 - \rho}}\right),
   $$
   giving asymptotic portfolio loss quantile $\text{VaR}_q(\omega) = \sum_{i=1}^N F_i\,\text{LGD}_i(\omega)\,\text{PD}_i^{\text{cond}}(q; \rho)$ and Expected Shortfall $\text{ES}_q(\omega) = \frac{1}{1 - q}\int_q^1 \text{VaR}_u(\omega)\,du$ via 32-point Gauss–Legendre quadrature.

### 6.3 Deterministic Multi-Core Execution (`std::thread::scope`)

The $N$ firms are partitioned into $P = \min(N_{\text{threads}}, N)$ contiguous slices $[a_p, b_p)$. Each worker thread evaluates its assigned firms across all $S$ scenarios into thread-local buffers using Kahan–Babuška–Neumaier compensated accumulators. After `std::thread::scope` joins, the main thread reduces thread-local accumulators in deterministic index order $p = 0, 1, \dots, P - 1$, guaranteeing reproducible floating-point outputs invariant to OS thread scheduling. Complexity: $O(N \cdot S / P)$ compute and $O(S \cdot P)$ reduction memory.

---

## 7. Edge Cases, Domain Validation, and Error Taxonomy

Every public API validates finiteness and domain constraints up front and returns `Result<T, MertonError>` without panicking:

| Condition | Handling |
|---|---|
| Any NaN or $\pm\infty$ input | `Err(MertonError::NonFiniteInput)` |
| $V \le 0, E \le 0, F \le 0, T \le 0, \sigma \le 0, \delta < 0$ | `Err(MertonError::InvalidInput)` |
| Tax rate $\tau \notin [0, 1)$ or bankruptcy cost $\alpha \notin [0, 1)$ | `Err(MertonError::InvalidInput)` |
| Black–Cox $V_0 \le H_0$ or Leland $V \le V_B$ | Explicit immediate-default handling or `Err(MertonError::BarrierBreached)` (configurable per routine) |
| Black–Cox discriminant $\nu_Q^2 + 2(r - \gamma)\sigma_A^2 < 0$ | `Err(MertonError::InvalidInput)` |
| Leland perpetual $r \le 0$ | `Err(MertonError::InvalidInput)` (perpetual cash flows diverge) |
| KMV panel window $M < 3$ or zero equity variance | `Err(MertonError::InvalidInput)` |
| Singular/near-singular matrix ($\|\det\| < 10^{-300}$) | `Err(MertonError::SingularMatrix)` |
| Nonlinear solver fails within `max_iter` | `Err(MertonError::ConvergenceFailure)` with iteration count & residual |

---

## 8. Academic References

1. **Merton, R. C. (1974).** On the Pricing of Corporate Debt: The Risk Structure of Interest Rates. *Journal of Finance*, 29(2), 449–470.
2. **Black, F., & Scholes, M. (1973).** The Pricing of Options and Corporate Liabilities. *Journal of Political Economy*, 81(3), 637–654.
3. **Black, F., & Cox, J. C. (1976).** Valuing Corporate Securities: Some Effects of Bond Indenture Provisions. *Journal of Finance*, 31(2), 351–367.
4. **Leland, H. E. (1994).** Corporate Debt Value, Bond Covenants, and Optimal Capital Structure. *Journal of Finance*, 49(4), 1213–1252.
5. **Leland, H. E., & Toft, K. B. (1996).** Optimal Capital Structure, Endogenous Bankruptcy, and the Term Structure of Credit Spreads. *Journal of Finance*, 51(3), 987–1019.
6. **Bharath, S. T., & Shumway, T. (2008).** Forecasting Default with the Merton Distance to Default Model. *Review of Financial Studies*, 21(3), 1339–1369.
7. **Vassalou, M., & Xing, Y. (2004).** Default Risk in Equity Returns. *Journal of Finance*, 59(2), 831–868.
8. **Crosbie, P., & Bohn, J. (2003).** Modeling Default Risk. Moody's KMV Technical Document.
9. **Duan, J.-C. (1994).** Maximum Likelihood Estimation Using Price Data of the Derivative Contract. *Mathematical Finance*, 4(2), 155–167.
10. **Vasicek, O. A. (2002).** Loan Portfolio Value. *Risk*, 15(12), 160–162.
11. **Bielecki, T. R., & Rutkowski, M. (2002).** *Credit Risk: Modeling, Valuation and Hedging*. Springer Finance.
12. **Cody, W. J. (1969).** Rational Chebyshev Approximations for the Error Function. *Mathematics of Computation*, 23(107), 631–637.
