# The Physics Behind Cirnosad's AI, Translated for a Rusty Maths Grad

Cirnosad's tweets throw around intimidating graduate-physics vocabulary: *native-$S^2$ spinors*, *Cayley–Möbius Landau–Lifshitz–Gilbert integrators*, *Dzyaloshinskii–Moriya exchange*, *Kadanoff renormalisation V-cycles*, *Schwinger–Keldysh actions*, and *Poincaré hyperbolic space $\mathbb{H}^3$*.

If you did a BSc in Mathematics a decade ago, the good news is that **almost everything that actually runs inside `MarsMV4` is built out of tools you already met at university**: 3D vectors, dot and cross products, $2 \times 2$ and $3 \times 3$ matrices, complex numbers, singular value decomposition (SVD), ordinary differential equations, and a pinch of symmetry groups. The physics names sound scary mainly because physicists label standard mathematical structures after the physical systems where they first noticed them.

This guide sorts every concept by its real difficulty level, translates each one back into plain undergraduate maths, and draws a sharp line between verified code ([evaccorp/MarsMV4](https://github.com/evaccorp/MarsMV4), [evaccorp/HexODE](https://github.com/evaccorp/HexODE), [evaccorp/boardpack](https://github.com/evaccorp/boardpack), and [evaccorp/spinorflow](https://github.com/evaccorp/spinorflow)), the 101-page Spinor-to-Looped-Transformer working paper ([spinor_loop_transformer.pdf](https://github.com/evaccorp/spinor_loop_transformer/blob/main/spinor_loop_transformer.pdf)), and speculative physics. For the broader project index, benchmarks, and applications, see [RESEARCH.md](RESEARCH.md).

---

## 1. Difficulty map

Not every term Cirnosad uses sits at the same level. The table below separates verified code (`MarsMV4`, `HexODE`, `boardpack`, `spinorflow`) from the newer Spinor-to-Looped-Transformer paper and his personal theories of reality.

| Difficulty tier | Concepts in Cirnosad's repos, papers & tweets | What you already know from BSc Maths | Status |
| :--- | :--- | :--- | :--- |
| **Tier 1: Rusty BSc Maths** | $D_4$ and $C_2\times\sigma$ board equivariance, SVD "spectroscopy", discrete graph stencils, matrix inverses as Green's functions, Löwdin orthonormalisation, pure bilinear / cubic local fields | Matrices, eigenvalues, $A = U\Sigma V^\top$, inverting $Lu = f$, square/rhombus symmetries, quadratic & cubic polynomials | **Verified in `MarsMV4`, `HexODE` & `spinorflow` code** (pure bilinear fields in Dec 2026 paper + `spinorflow` `LLGLAB01` v2 emitters) |
| **Tier 2: Late Undergrad / Early Master's Physics** | Unit sphere $S^2$ & $S^{D-1}$, spinors & $SU(2) \to SO(3)$, Landau–Lifshitz–Gilbert (LLG) ODE, Cayley rotation, Möbius boost, Yukawa Green's decay, quartic Landau–Ginzburg stabiliser ($-\nabla\Phi_4$), Kadanoff V-cycle & W-cycle, Ewald splitting, LaSalle / Zeeman cap, Pulsed NMR | Cross products, 1st-order ODEs, complex Möbius maps $\frac{az+b}{cz+d}$, Lyapunov functions, gradient potentials, coarse-to-fine grid averaging | **Verified in `MarsMV4`, `HexODE`, `boardpack` & `spinorflow` code** (generalised to $S^{D-1}$ in `spinorflow` `LLGLAB01` v2; Ewald in Dec 2026 paper) |
| **Tier 3: Graduate / Research Mathematical Physics & ML** | Dzyaloshinskii–Moriya coupling, Majorana–boundary $\text{Spin}^+(D,1)$ Clifford closure, 3D Poincaré-ball (`poincare_h3`) & LLB dynamics, 2D & 32-plane $\varepsilon$-Loxo-Rel, Chiral $SU(2)$ POVM, Marchenko–Pastur Paradox & higher-order tensor spectroscopy (*Peel-to-PRNG*), Vainberg reciprocity, Kronecker `MP-2S` ($p = 1/4, 1/2$), Schwinger–Keldysh action, grand-canonical neurogenesis | Skew-symmetric matrices, tensor products, matrix powers $C^{-1/4}$ & $C^{-1/2}$, random-matrix edge laws, differential forms, hyperbolic geometry, variational calculus | **Mostly in public code** (`MP-2S` & DM in `MarsMV4`; DM, $-\nabla\Phi_4$, & *Peel-to-PRNG* in `HexODE`; `poincare_h3` & `Loxo2D` in `boardpack`; `LLGLAB01` v2 forward operators — $\text{Spin}^+(D,1)$, LLB, 32-plane Loxo-Rel, Chiral $SU(2)$ POVM, 2:1 Chiral GQA — and `poincare_wcycle_l2` in `spinorflow`; `MP-2S(p=1/2)` in Dec 2026 paper; neurogenesis & $S_{\text{SK}}$ still unreleased) |
| **Tier 4: Speculative / Heterodox Physics** | *Relativistic Soliton Mechanics* (deriving QM from classical nonlinear EM), rejecting photons/Copenhagen, non-local glial-field spinor consciousness | Philosophical / heterodox physics outside the scientific consensus | **Not required by code or proofs** (creative intuition pump; Dec 2026 paper explicitly treats 310 K biological spin substrates as an open question) |

> **The 95% rule:** If you understand **Tier 1 and Tier 2** (which is roughly second- and third-year undergraduate applied maths with physics labels peeled off), you understand almost everything `MarsMV4` actually computes.

---

## 2. Unit spheres ($S^2$) and spinors ($SU(2)$ vs $SO(3)$)

### Why standard neural networks struggle with scale

In a normal neural network or Transformer, every token or board square is represented by a flat vector $\mathbf{x} \in \mathbb{R}^d$. Each layer adds a correction:
$$\mathbf{x}_{t+1} = \mathbf{x}_t + f(\mathbf{x}_t).$$
If you loop that update many times, vector lengths drift or explode. Deep learning engineers patch this with **LayerNorm** or **RMSNorm** (repeatedly rescaling vectors back to reasonable size) and still end up with huge activation spikes ("outliers") that ruin 8-bit or 4-bit quantisation.

### Living on the unit sphere $S^2$

`MarsMV4` refuses to use unconstrained flat vectors. Instead, each of the 64 Othello squares carries $H = 24$ little arrows of **strictly fixed length 1** in 3D space:
$$\mathbf{s}_{i,h} \in S^2 = \{\mathbf{v} \in \mathbb{R}^3 : \|\mathbf{v}\|_2 = 1\}.$$
Because every number is trapped inside $[-1, 1]$ on the surface of a sphere, activations can never blow up. That single constraint lets the engine throw away LayerNorm and quantise cleanly down to 8-bit integers (`31.9 KB`) with essentially zero accuracy loss.

### So what is a "spinor", really?

In 3D space, rotations form the group $SO(3)$ (the $3 \times 3$ orthogonal matrices with determinant $+1$). Every physics undergraduate gets tripped up by a strange topological fact: **a $360^\circ$ rotation does not always bring a quantum object back to its starting state — it takes $720^\circ$**.

You can see this physically with **Dirac's belt trick** (which Cirnosad joked about on 24 Dec): hold a coffee cup flat on your palm and rotate it a full $360^\circ$ underneath your arm. The cup points the same way again, yet your arm is twisted. Keep rotating another $360^\circ$ in the same direction (for $720^\circ$ total), and your arm magically untwists.

Mathematically, the group of $2 \times 2$ unitary complex matrices with determinant $+1$, called **$SU(2)$**, is the "untwisted" 2-to-1 double cover of $SO(3)$:
- Both $+U$ and $-U$ in $SU(2)$ produce the exact same 3D rotation $R \in SO(3)$.
- A **spinor** is simply a 2-component complex column vector $\psi = \binom{\alpha}{\beta} \in \mathbb{C}^2$ (with $|\alpha|^2 + |\beta|^2 = 1$) that gets multiplied by $U \in SU(2)$.
- If you ignore the overall complex phase of $\psi$, it maps directly onto a point on the unit sphere $S^2$ (the **Bloch sphere** or **Riemann sphere** via the stereographic ratio $z = \alpha / \beta \in \mathbb{C} \cup \{\infty\}$):
  $$\mathbf{s} = \psi^\dagger \boldsymbol{\sigma} \psi \in S^2 \subset \mathbb{R}^3,$$
  where $\boldsymbol{\sigma} = (\sigma_x, \sigma_y, \sigma_z)$ are the three $2 \times 2$ Pauli matrices.

**Honest translator's note:** Inside `MarsMV4` specifically, the code stores the 3D Bloch vector $\mathbf{s} \in S^2$ directly rather than keeping the extra $\pm 1$ spinor sign. Physicists still call it a "spinor architecture" because $S^2$ is the projective spinor manifold ($\mathbb{CP}^1$) and the update law comes straight from spin physics. In his newer language-model experiments, keeping the full complex phase (true $SU(2)$ / $PSL(2,\mathbb{C})$) becomes much more important.

---

## 3. Looped layers as ODEs and the Landau–Lifshitz–Gilbert equation

### From discrete layers to a differential equation

When you apply the **same** layer weights repeatedly ($K$ ticks in a row):
$$\mathbf{s}_{k+1} = \Phi(\mathbf{s}_k),$$
you are looking at a numerical solver taking $K$ discrete time steps of an ordinary differential equation (ODE) $\frac{d\mathbf{s}}{dt} = F(\mathbf{s})$. Because the weights are tied across ticks, a small model can gain effective depth without adding parameters.

### The Landau–Lifshitz–Gilbert (LLG) equation

Suppose you want a smooth ODE that moves a unit vector $\mathbf{s}(t) \in S^2$ in response to a driving vector $\mathbf{B} \in \mathbb{R}^3$ (an effective "magnetic field" computed by attention or an MLP) **without ever letting $\mathbf{s}$ leave the unit sphere**.

Any velocity tangent to the sphere must satisfy $\mathbf{s} \cdot \frac{d\mathbf{s}}{dt} = 0$, which means the velocity must be perpendicular to $\mathbf{s}$. Using only $\mathbf{s}$ and $\mathbf{B}$, there are **exactly two** independent perpendicular directions you can build with the 3D cross product:

1. **Precession** ($\mathbf{s} \times \mathbf{B}$): perpendicular to both $\mathbf{s}$ and $\mathbf{B}$, so $\mathbf{s}$ orbits around $\mathbf{B}$ in a circle at constant angle (like a spinning top wobbling around gravity). This conserves energy and lets the state **orbit around saddle points** instead of getting stuck.
2. **Gilbert damping** ($\mathbf{s} \times (\mathbf{s} \times \mathbf{B})$): points straight along the great circle of the sphere toward $\mathbf{B}$, pulling $\mathbf{s}$ into alignment with $\mathbf{B}$ (like a damped compass needle settling toward north).

Put them together and you get the **Landau–Lifshitz–Gilbert equation** (1935/1955), the workhorse equation of magnetism and spintronics:
$$\frac{d\mathbf{s}}{dt} = -\omega\,(\mathbf{s} \times \mathbf{B}) - \gamma\,\mathbf{s} \times (\mathbf{s} \times \mathbf{B}).$$
Here $\omega$ controls how fast the spin precesses and $\gamma$ controls how strongly it damps toward $\mathbf{B}$.

```mermaid
flowchart LR
    subgraph TF["Standard Transformer Block (Flat R^d)"]
        X0["x in R^d"] --> LN1["LayerNorm"]
        LN1 --> ATT1["Attention"]
        ATT1 --> ADD1["x + Attn(x)"]
        ADD1 --> LN2["LayerNorm"]
        LN2 --> MLP1["MLP"]
        MLP1 --> ADD2["x + MLP(x)"]
    end

    subgraph MV["MarsV4 Spinor Block (Unit Sphere S^2)"]
        S0["s in S^2 (||s|| = 1)"] --> ATT2["Spinor Attention -> Field B_attn"]
        ATT2 --> LLG1["Cayley SO(3) Precession + Mobius Damping"]
        LLG1 --> S1["s_mid in S^2 (exact ||s|| = 1)"]
        S1 --> MLP2["Axial Reaction MLP -> Field B_mix"]
        MLP2 --> LLG2["Cayley SO(3) Precession + Mobius Damping"]
        LLG2 --> S2["s_next in S^2 (exact ||s|| = 1)"]
    end
```

### Why Cayley and Möbius? (Avoiding `sin`, `cos`, and drift)

If you integrate the LLG equation with naive Euler steps $\mathbf{s}_{k+1} = \mathbf{s}_k + \Delta t\,\dot{\mathbf{s}}_k$, the vector steps *off* the sphere along a straight tangent line and loses unit length. Using Rodrigues' rotation formula fixes that, yet requires expensive `sin` and `cos` calls on a GPU.

`MarsMV4` splits each LLG tick into two **purely rational (add/multiply/divide) exact sphere maps**:

1. **Cayley $SO(3)$ precession:** Given a bounded rotation vector $\mathbf{r} \propto \mathbf{B}$,
   $$\mathbf{s}_{\text{rot}} = \mathbf{s} + \frac{2}{1 + \|\mathbf{r}\|^2}\Big(\mathbf{r} \times \mathbf{s} + \mathbf{r} \times (\mathbf{r} \times \mathbf{s})\Big).$$
   This is an exact 3D rotation by angle $2\arctan(\|\mathbf{r}\|)$ using zero trig functions.
2. **Exact Möbius (hyperbolic Lorentz boost) damping:** On the Riemann sphere $S^2$, pulling points toward a pole $\mathbf{B}$ is identical to how a relativistic Lorentz boost concentrates starlight toward the direction you travel ("relativistic aberration"). Writing that boost in rational Padé form with $\mathbf{p} \propto \gamma \mathbf{B}$ and $p_0 = 1 + \frac{1}{4}\|\mathbf{p}\|^2$:
   $$\mathbf{s}' = \frac{(p_0^2 - \|\mathbf{p}\|^2)\,\mathbf{s}_{\text{rot}} + 2(\mathbf{p}\cdot\mathbf{s}_{\text{rot}} + p_0)\,\mathbf{p}}{(p_0^2 + \|\mathbf{p}\|^2) + 2 p_0 (\mathbf{p}\cdot\mathbf{s}_{\text{rot}})}.$$

This guarantees $\|\mathbf{s}'\|_2 = 1$ to floating-point precision (`< 2.5e-13` after 128 loops) and obeys an exact algebraic step-halving rule (two half-steps equal one full step to `1.67e-16`).

---

## 4. SVD "spectroscopy", Green's functions, and $D_4$ symmetry

This is pure undergraduate linear algebra wearing a physics lab coat, and it is one of the cleverest parts of `MarsMV4`.

### $D_4$ equivariance

An $8 \times 8$ Othello board looks identical if you rotate it by $90^\circ, 180^\circ, 270^\circ$ or mirror-flip it. Those 8 symmetries form the **dihedral group $D_4$**. Every spatial weight in `MarsMV4` is tied across $D_4$-equivalent squares and pairs of squares, so rotating the input board rotates the policy output identically (`max error ~ 1e-7`) and cuts the number of independent spatial parameters by up to 8×.

### SVD "spectroscopy"

Remember the Singular Value Decomposition from undergrad linear algebra: any matrix $A$ decomposes into orthogonal patterns ranked by importance, $A = U\Sigma V^\top$.

In early versions of his Othello engine, Cirnosad let the network learn unconstrained $64 \times 64$ spatial attention bias tables (one bias for every pair of squares $(i,j)$). When he ran SVD on those learned matrices ("spectroscopy", like shining light through a prism to see which atomic lines are inside), the top singular vectors were **not random noise**. They looked like crisp mathematical wave patterns on an $8 \times 8$ grid: nearest-neighbour crosses, diagonal stars, standing waves, and smooth long-range decay ripples.

### Green's functions = matrix inverses on a grid

In physics, a **Green's function** sounds grand, yet on a finite $8 \times 8$ grid it is literally a matrix inverse.

Take the discrete graph **Laplacian** $L$ on the 64-square board: for each square $i$, $(Lu)_i$ measures the difference between square $i$ and its neighbours (just like the second derivative $-\nabla^2 u$). Solving the screened diffusion equation
$$(m^2 I + L)\,u = f$$
means inverting that $64 \times 64$ matrix:
$$G = (m^2 I + L)^{-1}, \qquad u = G f.$$
Entry $G_{ij}$ tells you how strongly a poke at square $j$ ripples out to square $i$ across the whole board.

- **Neumann boundary conditions** ($L_N$) treat the board edges as insulating walls (ripples reflect off edges, matching how Othello edges trap lines).
- **Dirichlet boundary conditions** ($L_D$) pin the outside of the board to zero (ripples die at edges).
- **Antiferromagnetic operators** $(I + \frac{1}{4} A)^{-1}$ alternate sign every step ($+, -, +, -$), naturally capturing Othello's checkerboard/parity patterns.

In `src/marsv4_cpu_ref.h`, Cirnosad replaced the learned $64 \times 64$ spatial matrices with **11 fixed, zero-parameter analytical matrices** built only from exact powers of two ($1, \frac{1}{2}, \frac{1}{4}, \frac{1}{16}$): 6 local 1–2 hop stencils ("UV / short-range") and 5 inverted Green's functions ("IR / long-range"). He then row-centred them and applied **Löwdin orthonormalisation** ($S^{-1/2}$, the symmetric version of Gram–Schmidt that preserves $D_4$ symmetry). Each attention head only needs to learn **11 numbers** to mix those 11 operators.

---

## 5. Gauge links, Dzyaloshinskii–Moriya coupling, and Kadanoff V-cycles

Three more scary phrases in `ARCHITECTURE.md` translate into clean, concrete ideas:

- **Matter-screened ray-gauge links:** In Othello, whether square $i$ threatens square $j$ along a straight line depends on what discs sit *between* them (all opponent discs, all your discs, or a mix). A **gauge link** in lattice physics is simply a variable attached to the *path* between two sites $(i,j)$ rather than to a single site. `MarsMV4` computes 3 binary bitboard masks per square pair at Layer 0 (zero learned parameters) and adds a learned scalar bonus to attention logits when a line-of-sight link exists.
- **Uniaxial + Dzyaloshinskii–Moriya ($M_{qk}$) attention:** Between two 3D spinors $\mathbf{s}_i$ and $\mathbf{s}_j$, the attention score uses $\mathbf{s}_i^\top M_{qk} \mathbf{s}_j$ with a 7-parameter $3 \times 3$ matrix:
  $$M_{qk} = \underbrace{a\,I}_{\text{dot product}} + \underbrace{b\,\mathbf{n}\mathbf{n}^\top}_{\text{preferred axis}} + \underbrace{[\mathbf{w}]_\times}_{\text{cross product / twist}}.$$
  In magnetics, $a\,\mathbf{s}_i \cdot \mathbf{s}_j$ is Heisenberg exchange (favouring parallel spins), $b(\mathbf{s}_i\cdot\mathbf{n})(\mathbf{s}_j\cdot\mathbf{n})$ is uniaxial anisotropy (one special axis $\mathbf{n}$), and the skew-symmetric matrix $[\mathbf{w}]_\times$ computes $\mathbf{w} \cdot (\mathbf{s}_i \times \mathbf{s}_j)$, called the **Dzyaloshinskii–Moriya (DM) interaction**. Crucially, DM is **antisymmetric** ($\mathbf{s}_i \times \mathbf{s}_j = -\mathbf{s}_j \times \mathbf{s}_i$), which lets square $i$ attend to square $j$ differently from how $j$ attends to $i$.
- **Kadanoff renormalisation-group V-cycle:** In statistical physics, Leo Kadanoff's block-spin idea averages blocks of microscopic spins into coarse "macro-spins" to see large-scale behaviour, and numerical PDE solvers pass information down to a coarse grid and back up in a **V-cycle**. `MarsMV4` groups the 64 squares into **15 strategic regions** (4 inner corners, 4 outer corners, 4 edges, 2 main diagonals, 1 centre), rotates each square's spinor into a canonical frame before averaging so opposite corners stay $D_4$-equivariant, runs a 4-tick macro-spinor ODE across those 15 regions, and feeds the result into tiny value and policy heads.

---

## 6. How the `MP-2S` optimiser works

Standard AdamW updates every weight inside a matrix independently, one scalar at a time. That ignores correlations between rows and columns of a weight matrix $W \in \mathbb{R}^{m \times n}$.

Cirnosad's `src/mp2s_optimizer.h` implements a modern second-order / spectral optimiser (**MP-2S**, closely related to Google's **Shampoo**, **SOAP**, and Keller Jordan's **Muon**):

1. **Kronecker curvature ($L$ and $R$):** Instead of estimating the full $(mn)\times(mn)$ Hessian of a matrix weight (way too big), it tracks two tiny covariance matrices: $L \approx \mathbb{E}[G G^\top]$ ($m \times m$) and $R \approx \mathbb{E}[G^\top G]$ ($n \times n$).
2. **Marchenko–Pastur damping:** Random Matrix Theory (Marchenko–Pastur law) predicts how noisy a sample covariance matrix of size $d$ is after $N_{\text{eff}}$ samples, giving an automatic shrinkage floor $\lambda_{\text{MP}} \approx \sqrt{d / N_{\text{eff}}}$ so inverting $L$ and $R$ never blows up on noise.
3. **Matched power-$1/4$ preconditioning + Polar Newton–Schulz:** It computes $L^{-1/4}$ and $R^{-1/4}$ iteratively via Newton–Schulz iterations (no slow SVD needed), whitens the momentum matrix $\tilde{M} = L^{-1/4} M R^{-1/4}$, then applies a 5-step quintic **Polar Newton–Schulz** iteration that snaps all non-zero singular values of $\tilde{M}$ to $1$ (just like Muon). That forces the update to move equally along *all* useful matrix directions instead of being dominated by the single largest singular direction, and **Frobenius RMS grafting** rescales the step to match AdamW's safe step magnitude.

---

## 7. Beyond `MarsMV4`: the December 2026 Spinor–Looped-Transformer paper and newer tweets

On 29 December 2026, EVAC released a 101-page conceptual working paper ([spinor_loop_transformer.pdf](https://github.com/evaccorp/spinor_loop_transformer/blob/main/spinor_loop_transformer.pdf), authored by Gemini Neon with Korobochka as Research Director). Its own Appendix A provides an undergraduate refresher, and the main body turns several of Cirnosad's cryptic tweets into explicit algebra.

### How the paper bridges open spinors to a Looped Transformer

- **Why three obstructions force open non-local spinors:** Any continuous system on a product of unit spheres $(S^{D-1})^L$ fails to reproduce Transformer attention if it is short-range (Lieb–Robinson bounds collapse global routing into local diffusion and advection), closed and reversible ($\gamma = 0$ makes spherical flow volume-preserving by Liouville's 1838 theorem, which freezes attention weights and local gates), or driven by a single scalar energy potential (Vainberg's 1964 reciprocity theorem forces symmetric back-action and forbids causal masking, decoupled values $V \neq c M^\top$, and row-normalised Softmax once $L \ge 3$). Clearing all three singles out one minimal open evolution law combining precession ($\omega$) and dissipation ($\gamma > 0$), known in physics as Gisin's nonlinear dissipative Schrödinger equation.
- **Lifting $S^2$ to arbitrary Transformer width $D = 2m$ without cross products ($\text{Spin}^+(D,1)$):** You cannot simply copy 3D cross products into 384 dimensions because Hurwitz's theorem proves normed cross products exist only in dimensions 3 and 7, and naive higher-dimensional spinor updates leak off the sphere. The paper solves this algebraically by placing $m = D/2$ spin-1/2 sites in a Jordan–Wigner Majorana register paired with one boundary mode $\gamma_{\text{env}}$. Separating grade-2 rotations from grade-1 boundary boosts yields the conformal Lorentz spin group $\text{Spin}^+(D,1)$, whose boost projects back onto $S^{D-1}$ by the exact same rational, square-root-free Möbius formula as Section 3 in $O(D)$ time — without ever building an exponential matrix. Capping boost rapidity at $\tilde{v}_{\max} = 0.40$ keeps gradient stretch across the sphere bounded by $5.44\times$ instead of blowing up.
- **Four limits back to a standard Looped Transformer (Theorem 1):** Setting the link exposure to the spherical variance scale $\beta_h = D/\sqrt{d_h}$ (which becomes Vaswani's $1/\sqrt{d_h}$ once scaled by $\sqrt{D}$), turning off the Loxo-Rel boost ($\eta = 0$), turning off precession ($\omega = 0$) at small step size ($\gamma_{\text{step}} \to 0^+$), and dropping symmetric Macaron splitting reduces the Loop Spinor Transformer straight to a small-step, exact-RoPE, ambient Post-RMSNorm Looped Transformer. Standard untied LLMs then differ only by untying per-layer weights and switching to finite-step Pre-RMSNorm.

### Concrete techniques unpacked in the paper

- **Interior Poincaré-ball LLB dynamics (finite-temperature confidence radius):** Rigid unit spheres $S^{D-1}$ correspond to zero-temperature pure spin states. Replacing the boundary sphere with an open hyperbolic **Poincaré ball** lets each token carry a radial "purity" $c_h \|\mathbf{x}\|_2^2 \in (0, 0.90)$: uncertain states sit near the flat origin, confident states move toward the boundary, Garanin's longitudinal relaxation regulates the radius, and the Riemannian origin logarithm $\log_0^{c_h}(\mathbf{x})$ maps points back to a flat tangent space before linear layers.
- **Passive 32-plane $\varepsilon$-Loxo-Rel, Chiral $SU(2)$ POVM, and quadrature 2:1 GQA:** The paper confirms that **`Loxo-Rel`** pairs 2-plane RoPE rotation with per-plane passive decay $\lambda_{h,r} = \Gamma_{0,h} + 2\alpha_{G,h}\Omega_{h,r} + \delta_{h,r} \ge 0$, unifying NoPE, ALiBi, exact RoPE, and sender-key-selective retention (and leaving 2 of 6 heads at zero frequency to protect 16× length extrapolation). Pairing adjacent heads into spin-1/2 doublets lifts scalar Softmax to a $2\times 2$ Hermitian **Born–Löwdin matrix Softmax** ($A_{ij} = Z_i^{-1/2} W_{ij} Z_i^{-1/2}$) whose imaginary off-diagonal entry rotates values across heads. When halving the KV cache via 2:1 GQA, simply copying the same key to both heads collapses the $2\times 2$ score matrix to rank $\le 2$, whereas giving the partner head the $90^\circ$ rotated quadrature copy $J\mathbf{k}$ (the sine partner to a cosine signal) restores full rank at zero extra cache cost.
- **Activation-free pure bilinear FFNs:** Because the Möbius boost on $S^{D-1}$ already supplies smooth bounded saturation, removing every pointwise activation ($\sigma_{\text{sig}}$, SiLU, GELU, ReLU) and using $\mathbf{B}_i^{\text{loc}} = W_{\text{lin}}\mathbf{s}_i + W_2((W_g\mathbf{s}_i) \odot (W_1\mathbf{s}_i))$ outperforms both GLU and SwiGLU at exact parameter parity.
- **LaSalle collapse, Zeeman caps, Hessian overshoot, and Huginn loops:** Precession $\omega$ alone cannot stop deep attention loops from collapsing all tokens into one cluster (LaSalle's invariance principle shows the Lyapunov growth rate is independent of $\omega$). Adding a linear Clifford Zeeman pull $+\lambda_{\text{anc}}\mathbf{s}_{0,i}$ toward the initial input traps every token inside an explicit spherical cap around its premise. In practice, training at a fixed loop count $R = 3$ still causes huge test-time blow-ups at $R > 3$ because SGD tunes an open-loop orbit to land on the readout at tick 3, and tacking a small second pass onto a converged $R=1$ block fails because second-order curvature ($\kappa_H > 0$) pushes the pass-2 gate back to zero. Randomising detached forward pre-loops before 2 BPTT cycles (Huginn training) forces the core to converge to a genuine fixed point that improves smoothly from $R = 3$ to $R = 6$ and stays stable through $R = 12$.
- **Exact $O(1)$ Ewald–Global causal splitting:** Paul Ewald's 1921 trick splits pairwise interactions into an exact short-range window ($r_{\text{ew}} = 32$ bytes) plus a smooth, unconditionally positive linearised far-field recurrence storing strictly $609$ FP32 floats per head regardless of sequence length, paired with 1 or 2 global Flash-RoPE hub layers (`15:1` at 48.5M; `18:2` at 142M).
- **`MP-2S(p=1/2)` with Moonlight scaling:** The paper upgrades `MarsMV4`'s $p = 1/4$ Kronecker preconditioner to exact variational $p = 1/2$ whitening ($P_L = \hat{C}^{-1/2}, P_R = \hat{L}^{-1/2}$) under an operator-norm trust region, rescaled with Moonlight's shape-invariant factor $c_{\text{rms}} = 0.45$ so 2D matrices share AdamW's learning rate and weight decay without 10× weight-decay overdrive.

### Verified in `HexODE`, `boardpack`, and `spinorflow` code

- **Peel-to-PRNG and the Marchenko–Pastur Paradox ([prng_peeling_algorithm.pdf](https://github.com/evaccorp/HexODE/blob/master/paper/prng_peeling_algorithm.pdf)):** When you inspect a single matrix trained with an orthogonalising optimiser such as Muon, its singular values look indistinguishable from a random Gaussian matrix (sitting inside the Marchenko–Pastur random-matrix edge). Yet in a gated layer $W_d((W_g x) \odot (W_u x))$, shuffling the rows of $W_g$ leaves every single singular value 100% unchanged while destroying the model's loss — because the hidden physics lives in *cross-matrix* alignments between $W_g, W_u,$ and $W_d$. `HexODE` uses that test to peel out an exact quartic Landau–Ginzburg restoring potential ($-\nabla\Phi_4^{\text{Huber}}$, a smooth fourth-power bowl that keeps trajectories bounded) and proves that a weight block counts as noise only when replacing it with a fixed-seed random generator leaves downstream play intact.
- **3D Poincaré-ball board games (`poincare_h3`) and `2D Loxo-Rel` ([ctrl1_common.h](https://github.com/evaccorp/boardpack/blob/master/engine/runtime/ctrl1_common.h)):** In `boardpack`, each board square stores 3D vectors inside a curved hyperbolic ball $\mathbb{B}^3_{c_h}$ ($c_h \le 0.25$) updated by radial damping and Einstein–Ungar Möbius addition with zero RMSNorm. On 2D grids (Go 9×9 and Hex 11×11), `2D Loxo-Rel` boosts distant keys by rapidity $\phi = \eta_h d_{2D}$ and adds a passive Doppler log-survival term that depends on the sender key's alignment, pre-folded into a GPU lookup table at compile time.
- **`SpinorFlow v3` multi-scale compiler and `LLGLAB01` v2 forward operators ([evaccorp/spinorflow](https://github.com/evaccorp/spinorflow)):** Released on 31 December 2026, `spinorflow` turns both the board-game architectures (`poincare_wcycle` and `poincare_wcycle_l2`, with RG weight-shared macro attention and orthonormal 5×5 DW5 stencils) and all seven `LLGLAB01` v2 language-model arms from `spinor_loop_transformer.pdf` ($S^{D-1}$, $(S^{63})^H$, True LLB $(\mathbb{B}_{c_h}^{64})^H$, 32-plane Gilbert $\varepsilon$-Loxo-Rel, Chiral $SU(2)$ POVM, 2:1 Chiral-Pair GQA, and strict-FP32 $SO(64)^H$ cycle bridges) into concrete, zero-exception C++20 CPU and Blackwell `sm_120a` CUDA/PTX inference code generators, complete with a three-regime hardware scale planner ([COMPILER_SCALE_REVIEW.md](https://github.com/evaccorp/spinorflow/blob/master/docs/COMPILER_SCALE_REVIEW.md)).

### Still-unreleased concepts from the tweets

- **Grand-canonical neurogenesis & "sleep" (crystallisation):** In statistical mechanics, a *canonical* ensemble holds the number of particles fixed, whereas a **grand-canonical** ensemble lets particles be created or destroyed depending on a chemical potential $\mu$. Cirnosad uses that idea to let a tiny "embryo" network add new heads or layers only when the drop in error justifies the parameter cost, then freeze ("crystallise") converged lower layers while keeping a warm top layer sensing novelty ("dissonance").
- **Schwinger–Keldysh action ($S_{\text{SK}}$):** Standard Lagrangians only describe energy-conserving reversible systems, whereas real brains and neural training dissipate heat and run out of equilibrium. Julian Schwinger's 1961 **closed-time-path** formalism doubles the variables into a forward branch and a backward branch so you can write a single variational principle for dissipative, noisy, non-equilibrium dynamics (which also mirrors forward-pass and backward-pass learning).
- **Pulsed NMR / escapement law:** In a mechanical watch, the escapement feeds tiny timed energy kicks into a resonant balance wheel; in pulsed NMR (and MRI), timed radio-frequency pulses tip precessing spins coherently. Cirnosad notes that spiking neural networks failed because they fired spikes into *overdamped* scalar neurons (where pulses die out), whereas timed pulses driving a *resonant precessing spinor field* store timing directly in phase.
- **Tier 4 — Speculative physics (*Relativistic Soliton Mechanics* & glial consciousness):** In his Zenodo preprint ([zenodo.org/records/18109461](https://zenodo.org/records/18109461)), Cirnosad argues that elementary particles are topological knots (**solitons**) in a classical nonlinear electromagnetic field rather than probabilistic Copenhagen wavefunctions, and in his tweets he extends that to claim human consciousness arises from a non-local spinor field mediated by brain glial cells. In the December 2026 paper, the biological discussion narrows to mainstream references (1:1 neuron–glia censuses, Kozachkov–Krotov neuron–astrocyte Transformers, glial H-ferritin $S = 5/2$ cores, and avian Cry4 magnetoreception) while leaving biological spin substrates as an open question; none of the software or mathematical results depend on those claims being literally true of biology.

---

## 8. Plain-English glossary & refresher path

| Term | Plain-English translation |
| :--- | :--- |
| **$S^2$** | Surface of the unit 3D ball ($\|\mathbf{s}\| = 1$). |
| **$SO(3)$ / $SU(2)$** | 3D rotations / their $2\times 2$ complex double-cover (where $360^\circ$ flips sign and $720^\circ$ returns to start). |
| **LLG equation** | Differential equation moving a unit arrow on $S^2$ via orbiting (precession) + aligning (damping). |
| **Cayley / Möbius step** | Rational, trig-free formulas that execute precession and damping while staying strictly on $S^2$. |
| **Green's function** | Matrix inverse $(m^2 I + L)^{-1}$ describing how an impulse at one square ripples across the board. |
| **SVD spectroscopy** | Running Singular Value Decomposition on trained weights to spot simple underlying wave/grid patterns. |
| **$D_4$ equivariance** | Rotating or flipping the board rotates or flips the network's internal states and outputs identically. |
| **DM interaction** | The antisymmetric cross-product part of spin coupling, letting attention be directional ($i \to j \neq j \to i$). |
| **Kadanoff V-cycle** | Averaging fine squares into coarse regions, thinking at the coarse level, and broadcasting back down. |
| **Loxodromic (`Loxo-Rel`)** | A passive damped-rotary propagator unifying NoPE, ALiBi, exact RoPE, and sender-key-selective decay across 2-planes. |
| **$\text{Spin}^+(D,1)$** | Conformal Lorentz spin group lifting $S^2$ Möbius boosts cleanly onto any even-dimensional sphere $S^{D-1}$ in $O(D)$ time. |
| **Poincaré-ball LLB** | Finite-temperature extension putting token states inside a hyperbolic ball whose radius tracks confidence ("purity"). |
| **Chiral $SU(2)$ POVM** | $2\times 2$ matrix Softmax pairing adjacent attention heads so cross-head imaginary weights rotate values by $90^\circ$. |
| **Quadrature (I/Q) 2:1 GQA** | Pairing a shared key/value with its $90^\circ$ rotated copy $J\mathbf{k}, J\mathbf{v}$ to halve KV cache without colinear rank collapse. |
| **Zeeman cap / Huginn loops** | Linear input pinning stopping deep-loop rank collapse, paired with randomised detached pre-loops so deeper test-time loops converge instead of blowing up. |
| **Vainberg reciprocity** | Theorem showing a single scalar energy potential cannot produce causal masking, decoupled values, or row-normalised Softmax at $L \ge 3$. |
| **Marchenko–Pastur Paradox** | Why single weight matrices can look like Gaussian random noise on their own while hiding real structure in cross-matrix alignments. |
| **Peel-to-PRNG** | Iterative loop that extracts analytical physics from neural residuals until remaining blocks can be replaced by a fixed-seed random generator without losing accuracy. |
| **Quartic Landau–Ginzburg ($-\nabla\Phi_4$)** | Smooth fourth-order restoring force discovered in `HexODE` that pulls runaway activations back toward equilibrium while keeping exact variational symmetry. |
| **Ewald splitting** | Splitting an expensive all-to-all $O(N^2)$ sum into a local exact window ($r_{\text{ew}} = 32$) plus a constant-size far-field recurrence (`609` floats/head). |
| **Unburying** | Removing thick opaque MLP layers before the output so the loss gradient directly shapes the physics layers. |

### If you ever want a gentle refresher

You do not need a physics degree to catch up on any of this. Four low-pain entry points match a rusty BSc Maths background well:

1. **3Blue1Brown — *Essence of Linear Algebra* & *Visualizing Quaternions*:** Quick visual refreshers on matrices, SVD intuition, and 3D rotations / double covers.
2. **Steven Strogatz — *Nonlinear Dynamics and Chaos* (Ch. 1–3):** The friendliest book ever written on ODE phase portraits, fixed points, limit cycles, and attractors.
3. **Gilbert Strang — *Differential Equations and Linear Algebra* (MIT OCW):** Connects grid Laplacians, boundary conditions, and matrix inverses (Green's functions) directly to undergraduate linear algebra.
4. **Michael Bronstein et al. — *Geometric Deep Learning: Grids, Groups, Graphs, Geodesics, and Gauges* (arXiv:2104.13478):** Explains why symmetry groups (like $D_4$ and $SO(3)$) and geometric domains shrink neural networks dramatically.
