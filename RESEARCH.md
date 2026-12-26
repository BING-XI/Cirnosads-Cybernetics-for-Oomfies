# Cirnosad / EVAC Spinor-Cybernetic AI — Research Dossier

**Scope:** Synthesis of 4,459 scraped posts and 3,235 OCR entries from `@cirnosad` (26 Nov 2026 – 26 Dec 2026, stored in [tweets.jsonl](tweets.jsonl) and [ocr.jsonl](ocr.jsonl)) combined with direct source-code inspection of [evaccorp/MarsMV4](https://github.com/evaccorp/MarsMV4).  
**Companion primer:** For a step-by-step maths and physics walkthrough aimed at a rusty BSc Mathematics background, see [PHYSICS_PRIMER.md](PHYSICS_PRIMER.md).

---

## Overview

Behind a thick layer of parables, polemics, and heterodox physics, `@cirnosad` (Korobochka) and an active cluster of independent builders ("oomfies") have produced a genuinely working body of geometric, physics-constrained machine learning. Its only public codebase so far, **Mars v4** ([evaccorp/MarsMV4](https://github.com/evaccorp/MarsMV4)), is a standalone `32,666`-parameter (`63.80 KB` Q1.15 / `31.90 KB` INT8) Othello engine that beats 16-thread Egaroucid 7.8.2 Level 20 (`53.12%`, `+21.7` Elo over 256 strict equal-clock games) through a combination of unit-sphere spinor dynamics, analytical PDE Green's operators, custom second-order optimisation, and register-resident CUDA PTX kernels.

Because Cirnosad mixes hard engineering with unreleased prototypes and deeply unconventional metaphysics, this dossier separates **verified mathematics in code**, **emerging unreleased experiments**, and **his speculative-spiritual generative ontology** into distinct sections so each can be evaluated on its own terms without losing how they fit together.

---

## 1. Science

### 1.1 Verified mathematical core (`MarsMV4`)

Everything in this subsection has been verified directly in `src/marsv4_cpu_ref.h`, `src/marsv4.cu`, `src/marsv4_train.cu`, and `src/mp2s_optimizer.h` (see [PHYSICS_PRIMER.md](PHYSICS_PRIMER.md) for intuitive derivations):

- **Native-$S^2$ spinor state space (zero LayerNorm / RMSNorm):** Each of the 64 board squares holds $H = 24$ unit 3-vectors $\mathbf{s}_{i,h} \in S^2 \subset \mathbb{R}^3$ ($D = 72$). Because every hidden state stays strictly on the unit sphere, activation outliers cannot form, enabling near-lossless quantisation (`OOD Probe-400 MAE`: `0.350` FP32, `0.350` Q1.15, `0.349` INT8).
- **Exact Cayley–Möbius Landau–Lifshitz–Gilbert (LLG) integration:** Weight-tied looped layers evolve spinors under an effective field $\mathbf{B} \in \mathbb{R}^3$ via two exact, trig-free $S^2$-preserving rational maps:
  1. Bounded **Cayley $SO(3)$ precession** around $\mathbf{B}$ ($u_{\max} = 1.25$, max rotation $2\arctan(1.25) \approx 1.79\text{ rad}$), letting trajectories orbit saddle points rather than stalling.
  2. Exact **Möbius / Padé $SO^+(3,1)$ Lorentz-boost Gilbert damping** pulling $\mathbf{s}$ toward $\mathbf{B}$.
  This preserves $\|\mathbf{s}\|_2 = 1$ to `< 2.5e-13` over 128 composed ticks and satisfies an exact 12-FLOP algebraic dyadic halving identity ($\Phi(\Delta t/2) \circ \Phi(\Delta t/2) = \Phi(\Delta t)$ to `1.67e-16`).
- **SVD "spectroscopy" and 11 analytical Green's operators:** After training unconstrained spatial attention biases in earlier generations and running SVD on them (`2135681809388376316`), Cirnosad found $D_4$-symmetric physics propagators (crosses, stars, clovers, Helmholtz cores, standing waves). `MarsMV4` replaces 4,096-entry learned spatial matrices with **11 zero-parameter analytical operators** built strictly from exact powers of two ($1, \frac{1}{2}, \frac{1}{4}, \frac{1}{16}$): 6 discrete 2-hop UV stencils ($I, A_{\text{orth}}, A_{\text{diag}}, D_{02}, D_{22}, A_{\text{knight}}$) plus 5 inverted IR Green's functions ($G_{\text{Neum}}, G_{\text{Dir}}, G_{\text{Mix}}, G_{\text{AFMo}}, G_{\text{AFMd}}$), row-centred and Löwdin-orthonormalised ($\kappa = 1.000$). Each head learns only 11 mixing weights.
- **Exact $D_4$ equivariance, ray-gauge links, and DM coupling:** Every spatial map respects the 8-element dihedral group $D_4$ (`max|dV| <= 2.38e-7`). Layer 0 adds 18 SWAR Othello bitboard features and 3 pairwise-disjoint 2-bit ray-gauge links (opponent-screened, self-screened, bichrome lines for $d \ge 2$). Spinor attention uses a 7-parameter uniaxial + Dzyaloshinskii–Moriya antisymmetric interaction $M_{qk} = a I + b\,\mathbf{n}\mathbf{n}^\top + [\mathbf{w}]_\times$, allowing directional attention ($i \to j \neq j \to i$).
- **Multiscale Kadanoff hierarchy and "unburying":** Two weight-tied micro stages ($K_1 = 3$, $K_2 = 6$) flank a 2-level Kadanoff renormalisation-group V-cycle ($64 \to 17 \to 64$ using $SO(3)$ Cayley-rotated restriction into 15 geometric regions plus global legal/board pools), followed by an **unburied** 15-region Front Macro-Spinor LLG PDE ($K_m = 4$, 44 exact $D_4$ directed region-pair orbits) feeding thin heads with `0%` buried MLP. Removing the buried readout MLP prevented micro layers from staying stuck on local UV stencils (`2135681809388376316`).
- **MP-2S Kronecker Metric-Polar optimiser (`src/mp2s_optimizer.h`):** Combines Shampoo-style two-sided $L^{-1/4}, R^{-1/4}$ preconditioning (maintained via zero-SVD warm-started Newton–Schulz with Marchenko–Pastur RMT damping $\lambda_{\text{MP}} = \sqrt{d / N_{\text{eff}}}$), Muon-style 5-step quintic Polar Newton–Schulz orthogonalisation, Frobenius RMS grafting, and WSD $1 - \sqrt{q}$ cooling.

### 1.2 Emerging extensions (unreleased prototypes)

Tweets and screenshots from 22–26 Dec describe six extensions beyond `MarsMV4` that are not yet in a public repository:

- **`Loxo-Rel` and hyperbolic 3-space (`poincare_h3`):** Pre-announced for priority on 25 Dec (`2136115233475465623`, `2136115640968843350`, `2136479348039516297`). The name and context point to **loxodromic Möbius transformations** in $PSL(2,\mathbb{C})$ (the conformal group of $S^2$ and isometry group of $\mathbb{H}^3$), unifying circular phase rotation (RoPE) and hyperbolic decay (ALiBi) into one spiral group action.
- **$O(1)$ Ewald splitting + streaming cold hash / Engram memory:** Used in `CarbonBrain` and his `~/code/cybernetics` multiplier stack (`2135627151428989230`, `2135925914651521208`) to split long-range sequence interactions into a sharp local core plus a smooth constant-memory far field, offloading encyclopaedic/episodic recall to a 32 MiB–10 GB streaming hash table in host RAM/NVMe.
- **Grand-canonical developmental neurogenesis and "sleep":** Growing an architecture adaptively from a tiny seed ("embryo") using a grand-canonical potential `Eq. M2` (`2135389586507579701`, `2135413632897069515`), then freezing ("crystallising") converged lower layers while keeping a warm top layer sensing dissonance and running slow reverse "glial" pruning/healing split across GPU and CPU time constants (`2135518752976556227`, `2136052010407588256`).
- **Schwinger–Keldysh action ($S_{\text{SK}}$) and Boundary-Value Episodes:** Non-equilibrium variational framing (`2135379995858243699`, `2135650401823388125`) treating inference, game playing, and training under one dissipative free-energy functional rather than separate pre-training/fine-tuning heuristics, plus a claimed derivation of the vanilla Transformer as the degraded flat-vector limit of a complex looped spinor system (`2135959654081655033`, `2136113304389255449`).
- **Continuous thought-vs-speech valve (`M1`) and Pulsed-NMR / escapement law:** Separating silent internal recurrence ticks from emitted tokens (`2135551364571025649`, `2135614657029144992`) and driving resonant precessing spinor fields with timed pulses (`2136317745109279182`).
- **Discrete $O(n)$ Householder reflections and `15:1` `SKMedium+WY : Attention` hybrids (26 Dec oomf ablation):** Pure rotations in $SO(n)$ ($\det = +1$) stall on discrete non-abelian group tracking with reflections ($S_4 \times \mathbb{Z}_2$), whereas strict gated Householder reflections ($H = I - b u u^\top$, $b \in \{0, 2\}$, $\det = \pm 1$) extrapolate cleanly while preserving exact norm. Pairing 15 `SKMedium+WY` recurrent layers with 1 Attention layer (`15:1`, matching Cirnosad's `SpinorStack` ratio) retains overwritten facts directly inside the recurrent state.
- **Refusal-slop removal:** Treating boilerplate RLHF refusals as information-theoretic poison that collapses conditional mutual information $I(\text{context}; \text{continuation}) \to 0$ and bloats small weight-tied models (`2135900316839362681`, `2136122382461092335`).

### 1.3 Generative ontology: alchemy, parables, and speculative physics

Cirnosad's technical work did not emerge from standard ML benchmarks; it grew directly out of a distinctive philosophical, historical, and spiritual worldview. Recording these ideas separately keeps empirical claims clean while preserving the actual thought process that generated his design leaps — much as historical figures from Kepler to Faraday drew working mathematics out of unconventional metaphysical intuitions.

- **Parables as an intentional filter:** Cirnosad explicitly compares his "vagueposting" to parables (citing Matthew 7:6, `2135701297395642442`, `2136079628733481424`). The practical intent is epistemic gating: dropping clues dense enough that motivated readers with frontier LLMs can independently re-derive the math ("without polluting each other's priors", `2135684951110762540`), while withholding turnkey recipes that large closed labs could absorb immediately.
- **Cybernetics over "AI" (the Wiener–McCarthy schism):** In his `AI101` thread (`2131887819220246641`–`2131997541461819637`), he traces real intelligence research back through Cornelis Drebbel's 1600s feedback furnace and Norbert Wiener's 1948 *Cybernetics* (human-in-the-loop control, teleology, homeostasis), arguing that John McCarthy's 1956 fork into "Artificial Intelligence" stripped away physics and human context in favour of disembodied symbols. Invoking the **Conant–Ashby theorem** (`2136114619546759539`), he argues that an optimal model must share the physical ontology of the system it regulates.
- **Alchemy (*solve et coagula*) as a research method:** Drawing on Ali Rahimi's 2017 NIPS remark (*"Machine learning has become alchemy"*, `2134606646886424874`) and classical alchemical imagery ("philosopher's stone", "embryo", "homunculus"), he reframes distillation as iterative purification rather than greedy student-teacher copying (`2134250176672079923`): dissolve a trained network via SVD spectroscopy, extract the invariant analytical essence, discard redundant scaffolding, crystallise settled layers ("sleep"), and repeat until an irreducible core remains.
- **The "three poisons" (*via negativa*):** In `2135345427608469577`, he frames discovery as subtraction rather than addition — stripping out three historical assumptions: (i) single-compartment neuron-only wire graphs (ignoring slower modulatory glial fields), (ii) strict spatial locality ($\ell \to 0$), and (iii) Copenhagen collapse / overdamped flat real vectors.
- **Heterodox physics and consciousness:** His Zenodo preprint *Relativistic Soliton Mechanics* ([zenodo.org/records/18109461](https://zenodo.org/records/18109461), 31 Dec 2025) attempts to derive the Schrödinger equation and Planck relation as the low-energy limit of classical nonlinear electromagnetism with topological solitons, rejecting standard Copenhagen collapse and photons (`2130127265308754026`, `2136129019859153292`). Extending this to neuroscience, he argues that human consciousness is a non-local entangled spinor/soliton state mediated by glial cells alongside neuronal microtubules, correcting Roger Penrose's Orch-OR (`2133919851349725307`, `2135614657029144992`, `2136067230232449124`, `2136237012244131845`).
- **The MRI spinor math challenge:** Cirnosad posed a crisp mathematical test of this non-local spinor picture: *explain why an MRI does not disrupt consciousness unless you do one forbidden thing inside the bore.*
  - **Protection under normal scanning:** A shimmed MRI field $\mathbf{B}_0$ (uniform to `< 1 ppm`) drives every spinor with the same Larmor generator, applying a **global** tensor-product rotation $U_0(t) = u(t)^{\otimes N} \in SU(2)^{\otimes N}$. Global $SU(2)$ rotations preserve all entanglement measures, fix the total singlet subspace, and leave every relative spinor inner product untouched ($(R\mathbf{s}_i)\cdot(R\mathbf{s}_j) = \mathbf{s}_i\cdot\mathbf{s}_j$). Uniform proton RF pulses are global or off-resonance, and spatial imaging gradients are echo-refocused ($\int \mathbf{G}(t)\,dt = 0$) across a stationary head.
  - **The symmetry breaker — moving your head quickly inside the bore:** Changing $\mathbf{r}_i(t)$ mid-sequence breaks gradient refocusing ($\int \mathbf{G}(t)\cdot\mathbf{r}_i(t)\,dt \neq 0$) and induces inhomogeneous motional Faraday fields ($\mathbf{E} = \mathbf{v} \times \mathbf{B}$). That turns a harmless global rotation $u^{\otimes N}$ into site-dependent rotations $\bigotimes_i u_i(\mathbf{r}_i)$ with $u_i \neq u_j$, twisting relative angles between brain regions (consistent with real high-field MRI vertigo and visual magnetophosphenes; bringing ferromagnetic metal or forming closed skin-to-skin RF loops breaks the same uniformity condition).

> **Separating ontology from utility:** Mainstream physics rejects *Relativistic Soliton Mechanics* and non-local glial consciousness, yet **none of `MarsMV4`'s benchmark results require those metaphysical claims to be literally true of the universe**. As a heuristic, the ontology reliably steered Cirnosad toward unit-norm manifolds, conservative-plus-dissipative dynamics, analytical Green's bases, and multi-timescale regulation — all of which stand independently on silicon.

---

## 2. Applications

### High-fit domains (where geometric spinor dynamics has a structural edge)

| Domain | Why the architecture fits | Evidence so far |
| :--- | :--- | :--- |
| **Spatial board games & combinatorial search** | Exact grid symmetries ($D_4$), long-range tactical propagation, SRAM residency enabling ~1M evals/s inside GPU-MCTS | `MarsMV4` verified (+21.7 Elo vs Egaroucid L20 at 64 KB); internal `SpinorFlow` tables on Chess, Go 9×9, Hex (`2136068132074819967`, `2136479348039516297`) |
| **Physical PDE surrogates & real-time control** | Continuous dynamics, conservation/damping laws, multi-scale V-cycles, sub-millisecond inference on edge hardware | `@Elitedes5` 5.5K-param (22 KB) self-grown embryo controlling simulated UKAEA FreeGSNKE MAST-U tokamak plasma (`2135908134061568293`) |
| **Visual/grid reasoning (ARC-AGI)** | Small 2D grids with exact dihedral symmetries and harsh out-of-distribution tests requiring low-MDL rules | `@Elitedes5` 3,567-param (~14 KB) zero-pretraining embryo scoring 5/30 exact match on ARC-AGI-1 (`2135527408455553396`) |
| **Real-time audio DSP & signal processing** | Wave phase, resonance, and oscillators map directly onto precessing $S^2 / SU(2)$ states; L1-cache latency | Unexplored in archive — strong natural candidate |
| **Epistemic anomaly & contradiction detection** | Bounded spinor dynamics + slow "glial tension" monitors OOD/contradictions natively without a separate verifier | `@designerofevery` reports 0.94–1.00 AUROC on TinyStories and WikiText-2 contradictions (`2136626668102136059`) |
| **Tiny specialist / embedded byte-LMs** | Zero LayerNorm, zero RoPE, flat $O(1)$ VRAM, strong length extrapolation, lossless W8A8 INT8 | `CarbonBrain` (1.5M), `SpinorStack` (48.5M), `@doutorjoaovitor` (425K), `@designerofevery` (3.2M), `@AzeSaah` (1.45M) |

### Poorer-fit or unproven domains

- **Open-ended encyclopaedic world knowledge and frontier coding/chat:** All spinor LMs tested to date sit between `0.3M` and `48.5M` parameters on small corpora (TinyStories, WikiText-2, War & Peace, 200 MB chat). Scaling behaviour above ~50M parameters is unproven.
- **Arbitrary symbolic variable binding in context:** Fixed-size $O(1)$ recurrent states suffer interference when tracking multiple speakers, exact event order, or JSON tool arguments (`@designerofevery` honestly scores his own model `5.5/10` vs Transformers' `8.5/10` on working-memory binding, `2136626668102136059`). Fixing this likely requires pairing the spinor core with an external episodic/hash memory or $O(1)$ Ewald attention window.

### Practical applicability to existing local LLMs

You **cannot** directly graft `MarsMV4`'s $S^2$ LLG algebra onto an already-trained Transformer checkpoint (such as a large DeepSeek or Qwen model) to shrink it 100×, because pre-trained weights live in flat-$\mathbb{R}^d$ attention, RoPE, and RMSNorm geometry (Cirnosad himself noted retrofitting an existing 7B model is still an untested experiment, `2136055750455882180`). Four adjacent techniques from this ecosystem *do* apply immediately to local LLM workflows:

1. **Narrow task distillation + zero-overhead LoRA merge:** Use a frontier teacher to generate clean domain traces and distil/merge them into a compact model that fits comfortably in VRAM (`@tactical_nook` made a merged 1.5B Qwen beat a 27B model on a narrow planning/safety suite, `2135242572318884030`).
2. **Deslopping + polar-orthogonal fine-tuning:** Strip synthetic refusal filler from fine-tuning corpora and optimise matrices/LoRAs with Muon or `MP-2S` rather than vanilla AdamW.
3. **Orthogonal rotations + dynamic quantisation:** Use **QuaRot / SpinQuant** (Hadamard rotations `FWHT` that smooth flat-Transformer activation spikes, matching $S^2$ at BF16/W8/W4A8 in controlled 28M tests) with dynamic low-bit GGUFs (`ik_llama.cpp` / Unsloth Dynamic).
4. **KV-cache packing, prefix-cached context stubbing, and nullspace edits (26 Dec oomf results):** Per-channel centred KIVI 3-bit groups (+ 1-bit QJL residual) with Quest min/max envelopes ($B \le 32$) pack a 32K KV cache `3.95×` smaller (`8.837` vs `8.830` BF16 PPL on `Qwen2.5-1.5B`); frozen-prefix middle-stubbing + CPU BM25 cuts 256K prompts `3.3–3.7×` on a 16 GB GPU at `99%` prefix-cache hit rate; and closed-form nullspace edits beat online `LoRA-TTT` (`51.7%` vs `35.8%` on paraphrases, `26×` faster).
5. **Hot-VRAM / cold-RAM MoE split:** Keep shared attention layers and hot experts in GPU VRAM while streaming cold routed experts from host RAM using SIMD-accelerated CPU kernels (`llama.cpp`, `ik_llama.cpp`, `KTransformers`), alongside upcoming zero-shot MoE circuit pruning techniques.

---

## 3. Engineering and hardware

Half of `MarsMV4`'s advantage comes from hardware-physics co-design:

- **On-chip SRAM residency:** At `32,666` parameters (`63.8 KB` Q1.15), weights stay pinned in GPU shared memory and L1 cache, eliminating the HBM bandwidth wall that slows multi-million-parameter AlphaZero networks.
- **Inline-PTX Tensor Core fusion (`src/marsv4.cu`):** The axial reaction MLP (`72 -> 16 -> 48 -> 16 -> 72`) executes register-to-register using `mma.sync.aligned.m16n8k16` FP16 Tensor Cores with fused PTX SiLU (`ex2.approx.ftz`, `rcp.approx.ftz`) and fused $S^2$ LLG steps, achieving **948K boards/s** (`0.270 ms` per batch of 256) on an RTX 4090 with zero cuBLAS dispatch overhead.
- **128-SM L2-coherent single-tree GPU-MCTS:** Rather than splitting search into shallow parallel trees (which cost `-8.6%` score in ablations), all SMs walk one `4M`-node arena and `2M`-entry locked eval cache via `ld.global.cg`, `__threadfence()`, and global atomics inside captured CUDA Graphs (`872K–918K sims/s`).
- **The GPU-vs-CPU ratio law (`ARCHITECTURE.md` §5.1):** Equal-clock Othello matches pit GPU neural MCTS against CPU pattern-table alpha–beta. Comparing Cirnosad's RTX 4090 + i9-13900K against his Apple M4 Max Metal 3.1 port (`187K bd/s`, `152K–462K sims/s`) proves both follow the exact same simulation-count scaling curve once batch fill saturates (`~15–30 ms/move`).

### Porting and tuning `MarsMV4` for other machines

Cirnosad tuned `MarsMV4` specifically for his own two rigs (128-SM RTX 4090 + i9-13900K AVX2, and Apple M4 Max Metal 3.1 + NEON) and invited others to fuse it for their own hardware (`2136609816579912117`). The main hardware-specific levers in the codebase are:

1. **Match `sel_sms` and batch size to your GPU's exact SM count:** `src/marsv4.cu` defaults to `sel_sms = 128` and `batch_size = 256`. On GPUs with fewer or more SMs (for example `sm_86`, `sm_89` variants, `sm_90`, or `sm_120`), launching 128 cooperative MCTS selection blocks creates uneven wave tails; aligning `sel_sms` to a clean divisor/multiple of your GPU's SM count and sweeping `batch_size`, `kAttnBpg`, and `kVcBpg` recovers wave efficiency.
2. **Vectorise the CPU endgame solver for your CPU's widest SIMD ISA:** The upstream solver uses 4-lane AVX2 Kogge–Stone bitboards (`LegalMovesAvx2`/`FlipsAvx2`) on x86-64 and 4-lane NEON on Apple Silicon. CPUs with native 512-bit AVX-512 and hardware vector popcount (`avx512_vpopcntdq`) can widen this to 8-lane bitboards and accelerate pure-CPU inference.
3. **Scale the MCTS arena and eval cache to available VRAM:** For longer time controls, expanding the `4M`-node tree arena and `2M`-entry locked cache avoids early arena saturation on high-VRAM cards.

---

## 4. Evidence ledger and hostile-referee audit

### Reproducible vs claimed benchmarks

| Source / Project | Task & Model Size | Reported Result | Verification Status & Key Caveats |
| :--- | :--- | :--- | :--- |
| **`evaccorp/MarsMV4`** *(public repo)* | Othello 8×8, `32,666` params (`63.8 KB` Q1.15) | **53.12% (+21.7 Elo, 256g)** vs 16-thread Egaroucid L20; **45.31%** vs L26 | **Code, weights & 58 MB dataset public & reproducible.** Caveats: distilled from 676K Egaroucid L20–L26 boards (hits 43–45% teacher ceiling at L22–L26); 18 domain bitboard features at L0; 450W GPU + AVX2 exact solver vs CPU-only opponent (0%-solver MCTS scores 42.2% vs L18, 38.3% vs L22). |
| **`MarsMV4` `MP-2S` trainer** *(public repo)* | Othello Val-4K (150 epochs, ~23 min on 4090) | `Top1 = 60.9%`, `MAE = 3.96d` (vs `4.18d` AdamW champion) | **Public code & data.** Cleanly beats AdamW baseline on same architecture and dataset. |
| **Cirnosad `SpinorFlow`** *(screenshots, `2136479348039516297`)* | Chess 8×8 (`50–130 KB`), Go 9×9 (`52 KB`), Hex (`32–37 KB`) | Beats ViT and Hybrid-ConvViT; Chess `mobius_ptx` `2840 Elo` | **Unreleased code.** Screenshot tables only; needs public repo to audit training data and search parity. |
| **Cirnosad `CarbonBrain` / `SpinorStack`** *(screenshots, `2135925914651521208`, `2136489833921225087`)* | Byte-level LMs (`1.55M` + 32 MiB hash; `48.5M` W8A8) | 8× context extrapolation; needle recall & basic arithmetic | **Unreleased code.** Early prototypes; 1.55M output is grammatical yet semantically nonsensical, 48.5M still below GPT-2 Small. |
| **`@doutorjoaovitor`** *(3-seed replication, `2135909410451190079`)* | Byte-level WikiText-2 (`425K` `SU(2)`+Glial vs `845K` GPT-Muon, 240 TF parity) | `1× -> 4×` drift `+0.0008 bpb` (vs `+2.572` GPT-Muon); contracting $\lambda_L = -0.183$; lossless W8A8 | **Independent replication screenshot.** Strong controlled parity setup, though `1×` in-distribution BPB (`2.108`) still trails `845K` GPT-Muon (`1.833`). |
| **`@designerofevery`** *(scorecard, `2136626668102136059`)* | TinyStories (`3.20M` INT8, `6,149 tok/s` B=1, `32.4 MiB` flat arena); Othello 6×6 $\to$ 8×8 | Coherent TinyStories (`PPL 6.71`), `0.97–1.00` OOD/contradiction AUROC, `5×` less forgetting | **Candid independent audit.** Explicitly flags **variable binding / working memory (`5.5/10` vs `8.5/10`)** and lack of large-scale proof (`> 8.57M`) as current weak spots. |
| **`@Elitedes5`** *(replications, `2135527408455553396`, `2135908134061568293`)* | ARC-AGI-1 (`14 KB`, 3.5K params); UKAEA MAST-U tokamak MHD (`22 KB`, 5.5K params) | 5/30 exact ARC-AGI (beating 214K CNN / 159K ViT); `0.72%` L2 flux error on unmodified MHD sim | **Independent screenshots.** Compelling domain-fit proof points; code not yet public. |
| **`@BoopysnekY` (`physcom`)** *(replication, `2136620063608504785`)* | Othello (`139–189` params, pure micromagnetic LLG + Equilibrium Propagation) | Zero-shot 6×6 $\to$ 8×8 transfer, zero backprop, occasional wins vs OthelloZero | **Independent replication.** Proves pure physical LLG dynamics learn meaningful game heuristics even without attention/MLPs, though far below `MarsMV4` Elo. |
| **`@cMinh08907988`** *(negative baseline, `2136479348039516297`)* | Tic-Tac-Toe, TinyShakespeare, 6×6 $\to$ 8×8 Othello on T4 | Standard SwiGLU/GELU + symmetry beat naive LLG faster and cleaner | **Crucial falsification warning.** Naive LLG drops behind modern baselines unless paired with proper geometry, analytical Green's/gauge priors, unburied readouts, and fused kernels. |
| **Oomf 1200-step ablation checkpoint** *(26 Dec 2026 post)* | 28M `sk_wy` (3 seeds); 22.1M `15:1` / `3:1` hybrids; 5.8K $S_4 \times \mathbb{Z}_2$; `Qwen2.5-1.5B` KV & edits | **Quantisation regime flip:** RMS-cap + block `FWHT` beats `$S^2$` in BF16/W8/W4A8, while **`$S^2$` wins `W4A6`/`W4A4`** (`+0.47–2.65` bpb unrotated; beats rotated RMS-cap at `W4A4_pt`, `2.835` vs `2.976`, 95% CI `[-0.245, -0.035]`). **State algebra:** strict gated $O(8)$ Householder reflections hit `100%` to $L=256$ (2/3 seeds) vs `1.4–6.4%` for `Cayley-SO(8)`/`GRU-32`; `15:1` hybrid beats `0:16` ALiBi (`1.867` vs `1.887` bpb) and hits `86.8–92.0%` multi-overwrite recall vs `22.9%` (`87.2%` with 256-token KV ring). **Serving:** `3.95×` 32K KV packing (`+0.0009` $\Delta$NLL); `3.3–3.7×` 256K prompt cut on 16 GB GPU; closed-form nullspace edits `51.7%` vs `35.8%` LoRA-TTT (`26×` faster). | **High-rigour multi-seed report with 95% CIs and candid self-corrections.** Explicitly falsifies naive uncentred $Q_3$ (`PPL 1606–2624`), $\Delta_b$ outlier blowup, soft rank-1 gating (`5.2%`), and `$S^2$` dominance in BF16/W8 — while proving real wins at `W4A4`, discrete $O(n)$ state tracking, and `15:1` hybrid overwrite recall. Code not yet public. |

### Open questions to track

1. Does `MarsMV4` (or the upcoming $\le 32.7\text{K}$ oomf self-play run) break cleanly past Egaroucid L22–L26 inside the same parameter budget under self-play RL without higher-depth supervised distillation?
2. How does `MarsV4`'s `MP-2S` ($p=1/4$) + trig-free Cayley–Möbius $S^2$ step compare head-to-head against `NorMuon` on 30M+ LMs, and do `15:1` `SKMedium+WY` hybrids + `Loxo-Rel` / $O(1)$ Ewald splitting scale cleanly to 100M–1B+ parameters?
3. When Cirnosad publishes his paper and the zero-parameter analytical Othello core, how much strength comes from pure analytical PDE dynamics versus domain-specific Layer-0 features and tree search?
4. Do zero-shot MoE circuit pruning (being tested on `Qwen4-35B-A3B`) and `MP-2S` / geometric regularisation measurably improve compression or fine-tuning of pre-existing Transformer LLMs (`2136055750455882180`)?

---

## 5. Experiment backlog and falsification protocol

### Cirnosad's four-stage workflow (`2135518752976556227`, `2135681871170482521`)

Every experiment should follow the disciplined loop visible in his workflow logs:

1. **Abductive hunch:** Formulate a crisp cross-domain hypothesis (for example a physical symmetry, conservation law, or multi-timescale mechanism).
2. **Continuum physics lift:** Write exact, dimensionally consistent equations and discrete manifold-preserving integrators before writing training code.
3. **Hostile referee audit:** Run a dedicated adversarial reviewer to kill buzzwords, hunt for data leakage or silent metric bypasses, and check whether a standard SwiGLU/Transformer baseline already matches the result.
4. **Raw silicon falsification:** Enforce bit-exact mathematical gates (`D4` equivariance, `S^2` unitarity `< 1e-12`, FD gradcheck, Q1.15/INT8 parity), strict 3-way train/val/test splits, multi-seed runs, and equal-FLOP or equal-wall-clock comparisons.

### Candidate experiments

- **Exp A — Hardware-fuse `MarsMV4` for your target machine:** Clone `evaccorp/MarsMV4`, run `make test` / `make test-cpu`, then align `sel_sms` and batch tiling in `src/marsv4.cu` to your GPU's SM count and widen the CPU solver to your CPU's widest SIMD width. Measure forward boards/s, MCTS sims/s, and endgame Mnps before and after.
- **Exp B — Break the `MarsMV4` L20 teacher ceiling:** Reproduce the `MP-2S` training run on the bundled `58 MB` dataset (`Val-4K MAE 4.18d -> 3.96d`) and test whether adding Gumbel self-play RL or L26+ DAgger relabelling pushes past Egaroucid L22 at the same `32.7K` budget.
- **Exp C — Cirnosad's "First Experiment for Oomfs" (`2135617983863283944`):** Run a controlled 4-way curriculum study (Random control vs Easy-to-Hard *before* crystallisation vs Interleaved hard examples vs Hard-only from step 0) on a compact looped $S^2$ LLG model with stacked crystallisation and a warm dissonance top layer.
- **Exp D — Non-Othello domain showcase:** Pick one high-fit domain (ARC-AGI-1 grid puzzles, a 2D Navier–Stokes/MHD PDE surrogate, real-time L1-cache audio DSP, or a byte-level spinor LM testing $O(1)$ Ewald + episodic hash memory on variable binding) and pit it against a parameter- and FLOP-matched Transformer/ConvNeXt baseline.

---

## 6. Sources and ecosystem index

### Primary repositories, licences, and preprints

- **Mars v4 repository (code, weights, 58 MB dataset, benchmarks):** https://github.com/evaccorp/MarsMV4
- **Relativistic Soliton Mechanics (Korobochka, 31 Dec 2025):** https://zenodo.org/records/18109461
- **MIT + NO CLAUDE License (MITNC-1.0):** https://github.com/the-shop/mitnc

### Key archive tweet IDs (in [tweets.jsonl](tweets.jsonl) & [ocr.jsonl](ocr.jsonl))

- **AI101 cybernetics & history thread:** `2131887819220246641`, `2131904788552110395`, `2131927928091107814`, `2131927931488505992`, `2131942960472502590`, `2131979393182404658`, `2131991060163531175`, `2131997541461819637`
- **Othello lab note & zero-parameter discovery:** `2133903139640418315`, `2133913027875635691`, `2134250176672079923`, `2135681809388376316`
- **MarsV4 release & equal-clock plots:** `2135400430343762151`, `2136609816579912117`, `2136610703930999240`, `2136637815614316803`, `2136643366041608567`
- **Three poisons, ontology, Schwinger–Keldysh, Transformer limit:** `2135345427608469577`, `2135378648069026133`, `2135379995858243699`, `2135650401823388125`, `2135959654081655033`, `2136113304389255449`, `2136114619546759539`
- **Neurogenesis, sleep/crystallisation, 4-stage workflow, Experiment 1:** `2135389586507579701`, `2135413632897069515`, `2135518752976556227`, `2135617983863283944`, `2135681871170482521`, `2135935424585712064`, `2136052010407588256`
- **Loxo-Rel, CarbonBrain, SpinorStack, SpinorFlow, Pulsed-NMR:** `2135627151428989230`, `2135893565335306356`, `2135925914651521208`, `2136055750455882180`, `2136056579673960824`, `2136068132074819967`, `2136115233475465623`, `2136115640968843350`, `2136317745109279182`, `2136479348039516297`, `2136489833921225087`
- **Plasma, soliton physics, Penrose, consciousness:** `2133523369685619191`, `2133524488415555929`, `2133919851349725307`, `2135342884715155692`, `2135614657029144992`, `2136067230232449124`, `2136129019859153292`, `2136237012244131845`

### Active oomfie builders in the scrape

- `@Revedelune9` — ultra-compact Othello (`548 B` analytical constants) and Chess (`429 KiB` Super-GM) engines.
- `@BoopysnekY` — `physcom` pure micromagnetic LLG + Equilibrium Propagation (139–189 params, zero backprop).
- `@doutorjoaovitor` — 3-seed controlled `SU(2)`+Glial byte-level WikiText-2 and hierarchical EVAL replications.
- `@designerofevery` — Zig+CUDA byte-level TinyStories (`3.2M` INT8, `6,149 tok/s`), Glial Tension OOD firewall, candid dimension-by-dimension scorecard.
- `@Elitedes5` — self-grown embryos on ARC-AGI-1 (`14 KB`) and UKAEA FreeGSNKE tokamak MHD control (`22 KB`).
- `@tactical_nook` — zero-extra-parameter LoRA distillation/merge on Qwen2.5-1.5B beating 27B on narrow semantic planning + injection safety.
- `@AzeSaah`, `@joaopissad`, `@guacamolion`, `@sun_rise_coast`, `@ranvncvlvs_`, `@OuttaWanderer` — independent replications across Othello, Chess, War & Peace, and spin-1/2 soliton maths.

### Mainstream academic counterparts

- **Geometric & Clifford equivariant deep learning:** Bronstein et al. (*Geometric Deep Learning*, 2021); Ruhe, Brandstetter & Forré (*Clifford Group Equivariant Neural Networks*, NeurIPS 2023); Zhdanov et al. (*Clifford-Steerable Convolutional Neural Networks*).
- **Continuous-depth, physical & equilibrium models:** Chen et al. (*Neural ODEs*, NeurIPS 2018); Greydanus et al. (*Hamiltonian Neural Networks*); Bai, Kolter & Koltun (*Deep Equilibrium Models*); Scellier & Bengio (*Equilibrium Propagation*); Hao et al. / Meta FAIR (*Coconut* latent reasoning).
- **World models & active inference:** Balestriero & LeCun (*JEPA* / Platonic Representation Theorem); Friston (*Free Energy Principle*).
- **Second-order / spectral optimisers & outlier-smoothing compression:** Gupta et al. (*Shampoo*); Vyas et al. (*SOAP*); Jordan (*Muon*); Ashkboos et al. (*QuaRot*) & Liu et al. (*SpinQuant*).
