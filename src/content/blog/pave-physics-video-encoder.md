---
title: "Beyond Masked Prediction: What It Actually Takes for a 105M Video Encoder to Learn Physics"
description: "Why bidirectional masking lets video encoders cheat, why starting from scratch beat VideoMAE and V-JEPA initialization, how a 105M causal MoE discovers physical specialists without labels, and how Baseline-Adjusted Cross-Entropy (BACE) stops a frozen VLM from free-riding during alignment."
date: 2026-12-10
tags: [video-encoder, representation-learning, physics, moe, post-training]
lang: en
---

*Paper coming soon.*

![Conceptual illustration: a causal video stream passing through a geometric routing prism into three specialized physical pathways—robotic manipulation, rigid-body collisions, and fluid ripples—alongside a continuous shared backbone](/images/blog/pave-physics-video-encoder/hero_pave.png)

> **TL;DR**
> - General-purpose vision encoders (`SigLIP 2`, `DINOv3`, `VideoMAE`, `V-JEPA`) excel at semantics and spatial layout, yet leave physical dynamics under-specified—either because they only see static frames, or because bidirectional masking lets them interpolate from surrounding frames instead of learning causal physics.
> - **PAVE** is a **105M active-parameter** causal video encoder trained in two stages: (1) **causal future-feature prediction + SIGReg** on *PhysCentric* (515,377 clips across real-world videos, robot manipulation, and physics simulations), and (2) **Physics Knowledge Alignment** with **Baseline-Adjusted Cross-Entropy (BACE)**, which subtracts a frozen VLM's cached logits so gradient signal focuses on physical cues the baseline misses.
> - **Two findings that surprised us:** (a) replacing the last four dense blocks with a top-1 sparse MoE (8 routed experts + 1 shared expert, adding only 19M active parameters) jumped accuracy by **+8.58 pp** on MVBench and **+10.96 pp** on PhysBench, with experts spontaneously specializing in hand/gripper manipulation, rigid-body collisions, and fluid media; (b) **training from scratch beat initializing from VideoMAE V2-B and V-JEPA 2.1-B**.
> - With ~65% fewer active parameters than 300M+ baselines, PAVE reaches **58.93%** on MVBench (+3.08 pp over DINOv3-L) and **70.04%** on PhysBench (+2.01 pp over VideoMAE V2-L)—and the same frozen encoder transfers to video generation (**+9.7 pp** VideoPhy SA), 3D spatial reasoning (**+6.4** VSI-Bench), and robotic manipulation (**+3.2 pp** RoboTwin 2.0, including **+13 pp** on *Hanging Mug*).

---

## 1. The Shortcut Hidden Inside Video Pretraining

Look at a single frame of a wooden block sitting on a table, or an oar resting against the surface of a lake. You can name the objects and their layout immediately. What you *cannot* tell from appearance alone is how heavy the block is, how slippery the table is, or how the water will ripple once the oar pushes forward. Those properties only become visible over time, through contact, deceleration, and deformation.

This is why JEPA-style video pretraining—predicting hidden video representations in latent space rather than reconstructing pixels—is an appealing starting point for learning physics. Pixel reconstruction has to spend capacity on unpredictable texture: every fluttering leaf, specular glint, or compression artifact. Predicting in representation space lets an encoder discard that noise and focus on how objects move and interact.

In practice, though, moving from pixels to latents is not enough on its own. **Even in latent space, the training objective decides whether the encoder learns physical dynamics or finds an easier shortcut.**

Think about what happens under bidirectional attention or random spatiotemporal masking. Neighboring video frames are highly redundant. When a model can look at frames both *before* and *after* a masked region, local interpolation is often enough to drive the loss down—the encoder never has to infer *why* an object's trajectory changed after contact.

We tested this directly in a controlled 30-epoch pretraining ablation on our corpus, holding the architecture, data, and optimization schedule fixed while changing only the attention mask and prediction strategy:

| Pretraining Objective (30 epochs) | MVBench ↑ | PhysBench ↑ |
| :--- | :---: | :---: |
| Bidirectional attention | 52.92% | 54.55% |
| Random mask (non-causal) | 55.07% | 59.78% |
| **Causal future-feature prediction (PAVE)** | **56.37%** | **61.40%** |

Switching from bidirectional attention to causal future prediction adds **+3.45 pp** on MVBench and **+6.85 pp** on PhysBench, and still beats non-causal random masking by **+1.30 / +1.62 pp**. Requiring every representation at time $t$ to depend only on frames $\le t$—and asking a predictor to forecast unseen future features from an observed prefix—closes the interpolation shortcut.

---

## 2. Stage I: Causal Prediction, Simple Collapse Prevention, and Why From-Scratch Won

### Preventing collapse without an EMA schedule
Every latent-prediction objective faces **representation collapse**: if the encoder maps every clip to the same constant vector, the predictor gets zero MSE without learning anything. Most JEPA pipelines prevent collapse with asymmetric encoders and carefully tuned exponential moving average (EMA) teacher schedules.

We wanted Stage I to be simpler and easier to ablate:

```text
Full clip V (16 frames, 4×4 segment sampling, 224×224)
  ├─► Observed prefix V[1:X] ──► Causal Encoder f_θ ──► Z_ctx ──► Predictor p_φ(Z_ctx, M_fut) ──► Ẑ_tgt
  │                                                       │                                         │
  │                                                       ▼                                    MSE loss
  │                                                SIGReg (λ=0.3)                                   │
  └─► Full clip V[1:N] ────────► Causal Encoder f_θ ──► stop-grad slice [X+1:N] ───────────────► Z_tgt
```

- **Causal self-target:** The prediction target $Z_{\text{tgt}} = \operatorname{sg}([f_\theta(V)]_{M_{\text{fut}}})$ comes from the *same* causal encoder run on the full clip, with a stop-gradient. Because attention is temporally causal, each future target token aggregates only its own frame and preceding context, so no future information leaks backward.
- **SIGReg instead of EMA heuristics:** Following LeJEPA (Balestriero & LeCun, 2025), we apply **SIGReg** to the context features $Z_{\text{ctx}}$ ($\lambda_{\text{reg}} = 0.3$). SIGReg projects features along random 1D directions and matches those marginal distributions to a standard Gaussian, preventing collapse directly without maintaining a second teacher network.

### Why data breadth hits physical reasoning twice as hard
A clean objective still depends on what the encoder gets to observe. General video corpora are heavy on static talking heads and camera pans, with uneven coverage of sliding, collisions, pouring, and contact manipulation. We curated **PhysCentric**: **515,377 unlabeled clips** from 9 public sources spanning three regimes:
- **Real-world everyday & physical scenes (351,374 clips):** Something-Something V2 (130K), Ego4D (91K), WISA-80K (80K), OpenVid (50K).
- **Robot manipulation trajectories (130,000 clips):** DROID (80K), BridgeData V2 (50K).
- **Controlled physics simulations (34,003 clips):** Physion (24K), CLEVRER (5K), PISA-PSFT (5K).

To keep the corpus clean and balanced, we filter out decode errors, duplicates, clips shorter than 16 frames, and any source videos overlapping with downstream benchmarks; we also cap redundant sources (at most 4 clips per DROID episode, 1 scene per OpenVid video, and a 4K cap on CelebV). Each clip is split into four equal temporal segments, from which we sample four frames uniformly (`4×4` = 16 ordered frames at `224×224`), keeping both full-clip coverage and local motion detail.

How much does this scale actually matter? We trained an identical 30-epoch run on a source-stratified **20% subset** (exact same source proportions, 5× fewer clips):

| Data Scale (30 epochs) | MVBench ↑ | PhysBench ↑ |
| :--- | :---: | :---: |
| 20% PhysCentric (stratified) | 51.60% | 52.70% |
| **100% PhysCentric (515K clips)** | **56.37%** | **61.40%** |

Cutting the data to 20% drops MVBench by **4.77 pp**, but drops PhysBench by **8.70 pp**—nearly twice as much. Physical reasoning is noticeably less forgiving of narrow event coverage than general video QA.

### The ablation that broke our intuition: random init beat VideoMAE and V-JEPA
When training a new 12-block video encoder from scratch on 515K clips, the default instinct is to warm-start from an existing pretrained video backbone. We tested initializing PAVE from `VideoMAE V2-B` and `V-JEPA 2.1-B`: each Transformer block copied the corresponding pretrained block, and in the four MoE blocks we copied the pretrained FFN into the shared expert and all eight routed experts. Then we ran the exact same 30-epoch pretraining recipe:

| Initialization (30 epochs) | MVBench ↑ | PhysBench ↑ |
| :--- | :---: | :---: |
| `V-JEPA 2.1-B` | 50.20% | 52.83% |
| `VideoMAE V2-B` | 53.40% | 59.60% |
| **Random Initialization (Ours)** | **56.37%** | **61.40%** |

**Random initialization beat both pretrained backbones cleanly**—by **+2.97 / +1.80 pp** over `VideoMAE V2-B`, and by **+6.17 / +8.57 pp** over `V-JEPA 2.1-B`.

Our working explanation is that warm-starting introduces two forms of friction at once. First, dense non-causal video encoders carry feature geometry tuned for bidirectional reconstruction rather than causal forward prediction. Second, copying the same pretrained FFN into every routed expert starts the MoE blocks completely symmetric, making it harder for experts to break symmetry and specialize early in training. When both the attention pattern and the FFN topology change, inherited weights can act more like inertia than a head start.

---

## 3. Why Physics Needs Sparse Experts—and What Emerged Without Labels

Different physical phenomena ask for very different visual features. Judging a rigid-body collision depends on abrupt velocity shifts and contact geometry; tracking a robot gripper depends on fine finger-object contact and occlusion; following water ripples or drifting clouds depends on continuous, low-frequency fluid motion. Packing all of those cues into one dense FFN stack creates capacity contention.

PAVE splits the 12 Transformer blocks into two roles:
- **Blocks 1–8 (Dense):** shared low- and mid-level spatiotemporal processing.
- **Blocks 9–12 (Sparse MoE):** **8 routed experts** with **top-1 routing**, plus **1 always-active shared expert**:

$$\text{MoE}(h) = E_{\text{sh}}(h) + \sum_{i=1}^{8} g_i(h)\,E_i(h)$$

The shared expert preserves a common visual pathway for every token, while the router learns end-to-end—with *zero* physical category labels—which specialist should handle a given token.

The effect in our main evaluation (Table 2) is larger than we expected:

| Variant | Active Params | MVBench ↑ | PhysBench ↑ |
| :--- | :---: | :---: | :---: |
| `PAVE-Dense` (12 dense blocks) | 86M | 50.35% | 59.08% |
| **`PAVE` (8 dense + 4 MoE blocks)** | **105M** | **58.93%** *(+8.58)* | **70.04%** *(+10.96)* |

Adding **19M active parameters** lifts MVBench by **+8.58 pp** and PhysBench by **+10.96 pp**.

### Case study: experts spontaneously partition the physical world
A fair skeptical question for any vision MoE is: *are the routed experts actually learning meaningful physical specialization, or just load-balancing arbitrary texture clusters?*

To check, we visualized the token routing distributions across diverse physical scenes (Appendix C, Figure 7 in the paper). Even though PAVE never receives a single category label like "hand", "rigid body", or "fluid", individual experts settled into sharply separated physical regimes:

![Expert routing on representative physical scenes: Expert 3 handles hand and gripper manipulation, Expert 6 handles rigid-body collisions, and Expert 7 handles slow fluid media](/images/blog/pave-physics-video-encoder/fig7_expert_routing.png)
*Figure 1. Token routing distributions across representative physical scenes (Appendix C, Figure 7). Each example shows three frames and the routing share over all eight experts; percentages mark the dominant expert.*

| Expert | Dominant Physical Regime | Routing Share Across Representative Clips |
| :--- | :--- | :---: |
| **Expert 3** | Contact manipulation by hands and grippers | **79.5% – 95.9%** (`79.5%`, `89.3%`, `95.9%`, `91.5%`) |
| **Expert 6** | Rigid-body motion and collisions on plain backgrounds | **79.6% – 89.6%** (`89.6%`, `87.3%`, `81.3%`, `79.6%`) |
| **Expert 7** | Slow fluid media (water, ripples, clouds) in landscapes | **72.7% – 100.0%** (`100.0%`, `97.1%`, `92.5%`, `72.7%`) |

Three things stand out in these routing traces:
1. **Manipulation vs. passive rigid motion are separated.** Expert 3 activates heavily when an agent (human hand or robotic gripper) actively grasps, places, or adjusts an object; Expert 6 takes over when solid bodies slide, collide, or rebound on their own.
2. **Fluid dynamics gets its own specialist.** Scenes dominated by water surfaces, ripples, and cloud drift route overwhelmingly to Expert 7—reaching `92.5%–100.0%` on clean landscape fluid clips.
3. **Common structure stays in the shared expert.** Because every token still passes through $E_{\text{sh}}(h)$, the routed experts do not have to re-learn generic edges or spatial layout; they can dedicate their capacity to regime-specific dynamics.

---

## 4. Stage II: Post-Training the Encoder with BACE

After Stage I pretraining (we take the epoch-69 checkpoint), PAVE already beats `V-JEPA 2.1-L` and `DINOv3-L` on PhysBench (`64.85%` vs. `59.05%` and `60.90%`). Still, purely predictive pretraining has a well-known ceiling—the same gap Meta's Perception Encoder highlighted for contrastive pretraining: **predicting future latent features weights all predictable motion equally.** It does not tell the encoder which subtle physical cues are actually discriminative for reasoning about mass, support, buoyancy, or causal outcomes.

Stage II (**Physics Knowledge Alignment**) bridges that gap using over 30,000 physical video QA examples. We attach PAVE (via a temporary MLP projector $g_\psi$) alongside the frozen native visual encoder $E_0$ of a **frozen `Qwen3-VL-2B` language model** $F_{\text{LM}}$, and update *only* PAVE ($\theta$) and the temporary projector ($\psi$):

$$z_0 = F_{\text{LM}}(E_0(V), q), \qquad z_V = F_{\text{LM}}\big([g_\psi(f_\theta(V));\, E_0(V)],\, q\big)$$

### Why standard Cross-Entropy lets PAVE free-ride
Here is the catch we ran into when setting up Stage II. Suppose you supervise $z_V$ with standard cross-entropy $\mathcal{L}_{\text{CE}} = -\log P_{\theta,\psi}(y_{\text{GT}} \mid V, q)$ alone. Because the frozen `Qwen3-VL-2B` branch $E_0(V)$ is already a strong model, it can answer a large fraction of questions using static appearance and language priors alone.

Look at what that does to the gradient:
- On questions where the frozen baseline is already confident and right, $\mathcal{L}_{\text{CE}}$ is tiny—PAVE receives almost no signal.
- Worse, PAVE can achieve low training loss simply by **staying out of the way** or outputting redundant static features that echo $E_0(V)$. The auxiliary encoder gets credit for what the frozen backbone already knew.

### Baseline-Adjusted Cross-Entropy (BACE)
To eliminate free-riding, we introduce **BACE**. Before computing the softmax over the four multiple-choice options, we subtract the scaled, stop-gradient baseline logits from the PAVE-augmented logits:

$$p_{\text{corr}}(k) = \frac{\exp\!\big(z_V(k) - \alpha\,\operatorname{sg}(z_0(k))\big)}{\sum_{j=1}^{4} \exp\!\big(z_V(j) - \alpha\,\operatorname{sg}(z_0(j))\big)}, \qquad \mathcal{L}_{\text{corr}} = -\log p_{\text{corr}}(y_{\text{GT}})$$

and minimize $\mathcal{L}_{\text{align}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{corr}}\,\mathcal{L}_{\text{corr}}$ (with $\alpha = 1.0, \lambda_{\text{corr}} = 1.0$).

A quick numerical check makes the behavior obvious. Take a 4-option question where option `C` is correct, and suppose the frozen baseline already leans toward `C` with logits $z_0 = [0.2, 0.1, 2.0, 0.1]$:

```text
Case 1 — PAVE echoes the baseline (z_V = z_0):
  Standard CE:  p(C) = 0.67  →  low loss (free ride!)
  BACE (α=1):   z_V - z_0 = [0, 0, 0, 0]  →  p_corr(C) = 0.25 (uniform, full penalty!)

Case 2 — PAVE adds discriminative physical evidence (z_V = [0.0, -0.1, 3.4, 0.0]):
  BACE (α=1):   z_V - z_0 = [-0.2, -0.2, +1.4, -0.1]  →  p_corr(C) = 0.61 (rewarded!)
```

Three practical properties make BACE easy to adopt:
1. **It optimizes *incremental* physical evidence.** Whenever $\alpha = 1$, echoing the baseline yields a uniform distribution. To lower $\mathcal{L}_{\text{corr}}$, PAVE has to push $(z_V(y_{\text{GT}}) - z_0(y_{\text{GT}}))$ strictly above $(z_V(k) - z_0(k))$ for competing options—effectively optimizing the residual margin beyond what the frozen VLM already sees. (If you work in LLM post-training, this has the same flavor as subtracting a reference policy in DPO or centering rewards against a baseline.)
2. **Almost zero extra compute.** Because $E_0$ and $F_{\text{LM}}$ are completely frozen, $z_0$ is computed **once offline and cached**. During training, BACE adds a single vector subtraction over 4 logits.
3. **No projector crutch.** As soon as alignment finishes, **we throw away the temporary projector $g_\psi$**. Downstream models receive only the frozen PAVE weights.

In our controlled ablation starting from the exact same pretrained checkpoint (Table 3), BACE delivers a clean second jump on top of standard alignment:

| Training Stage | MVBench ↑ | PhysBench ↑ |
| :--- | :---: | :---: |
| Stage I: Pretraining only | 52.65% | 64.85% |
| + Stage II Alignment (CE only, w/o BACE) | 56.43% *(+3.78)* | 67.04% *(+2.19)* |
| **+ Stage II Alignment (with BACE)** | **58.93%** *(+2.50)* | **70.04%** *(+3.00)* |

Crucially, MVBench is evaluated **zero-shot**—no MVBench training data appear in alignment or evaluation—yet BACE still adds **+2.50 pp** on MVBench alongside **+3.00 pp** on PhysBench. Removing the baseline shortcut makes the encoder genuinely more transferable, not overfit to one QA template.

---

## 5. One Frozen Encoder, Four Downstream Worlds

The real test of a vision encoder is whether its frozen features transfer across tasks it was never trained for. We plugged the same frozen PAVE checkpoint into **four distinct downstream systems**.

### 1. Physical & General Video Understanding (MVBench & PhysBench)
All external encoders are evaluated under an identical `Qwen3-VL-4B` protocol: freeze the encoder, train a fresh projector plus the last four LM blocks on PhysBench for three epochs, and evaluate on both PhysBench (6,002 test examples) and zero-shot MVBench (4,000 test examples):

| Visual Encoder | Active Params | MVBench ↑ | PhysBench ↑ |
| :--- | :---: | :---: | :---: |
| `Qwen3-VL-4B` (native ViT) | 415M | 50.82% | 55.86% |
| `SigLIP2-L` | 316M | 51.88% | 55.58% |
| `VideoMAE V2-L` | 304M | 52.92% | 68.03% |
| `V-JEPA 2.1-L` | 305M | 53.83% | 59.05% |
| `DINOv3-L` | 303M | 55.85% | 60.90% |
| `PAVE-Dense` (Ours) | 86M | 50.35% | 59.08% |
| **`PAVE` (Ours)** | **105M** | **58.93%** | **70.04%** |

With roughly **65% fewer active parameters** than the 300M+ baselines, PAVE surpasses the strongest encoder on MVBench (`DINOv3-L`) by **+3.08 pp** and the strongest encoder on PhysBench (`VideoMAE V2-L`) by **+2.01 pp**.

### 2. Video Generation (`CogVideoX-2B` + `VideoREPA` on VideoPhy)
Can an encoder trained for physical understanding help a diffusion model *generate* more physically consistent motion? Using the `VideoREPA` relational alignment framework on `CogVideoX-2B`, we swapped *only* the teacher encoder (`VideoMAE` vs. `PAVE`), keeping the 3.2K WISAt training subset, schedule, and hyperparameters identical, and evaluated on a 310-video subset of **VideoPhy**:

| Teacher Encoder | Overall SA ↑ | Overall PC ↑ | Solid–Solid (SA / PC) | Solid–Fluid (SA / PC) | Fluid–Fluid (SA / PC) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `VideoMAE` | 0.4613 | 0.2387 | 0.3462 / 0.1231 | 0.6015 / 0.3158 | 0.3830 / 0.3404 |
| **`PAVE` (Ours)** | **0.5581** | **0.2839** | **0.4308 / 0.1539** | **0.7143 / 0.3534** | **0.4681 / 0.4468** |

Swapping in PAVE improves overall **Semantic Adherence by +9.7 pp** and **Physical Commonsense by +4.5 pp**, with gains across every interaction type—most sharply on **Fluid–Fluid Physical Commonsense** (`0.3404 → 0.4468`, **+10.6 pp**). Visually, on prompts like *an oar stirring ripples across a calm lake* or *clamping a wire with pliers*, the PAVE-aligned generator produces coherent wave propagation and consistent tool-object contact where the VideoMAE teacher drifts:

![Qualitative video generation comparison on VideoPhy between VideoMAE and PAVE teachers under VideoREPA](/images/blog/pave-physics-video-encoder/fig4_videophy_qualitative.png)
*Figure 2. Qualitative comparison on VideoPhy under VideoREPA (CogVideoX-2B) at matched temporal positions: oar-induced water ripples (top) and clamping a wire with pliers (bottom).*

### 3. 3D Spatial Intelligence (`GUIDE` + `PAVE` on VSI-Bench)
We also tested frozen PAVE inside `GUIDE` (a `Qwen3-VL-4B`-based spatial reasoning MLLM), pooling PAVE's temporal outputs into `[B, 8, 768]` physical tokens and injecting them via cross-attention at six layers. On **VSI-Bench**, `GUIDE + PAVE` lifts the average score from **63.4 → 69.8 (+6.4 points)** and improves **all eight subtasks**—including Absolute Distance (`48.8 → 56.6`), Room Size (`64.2 → 73.5`), Relative Direction (`80.2 → 87.3`), and Route Planning (`37.1 → 47.4`).

### 4. Embodied Robotic Manipulation (`LingBot-VA` on RoboTwin 2.0)
Finally, we tested whether PAVE's representations help an embodied policy execute physical contact tasks. Starting from `LingBot-VA`, we injected frozen `VideoMAE` or `PAVE` tokens into the embodied backbone via cross-attention, trained jointly on 550 demonstrations per task across five **RoboTwin 2.0** manipulation tasks, and evaluated over 100 episodes per task with matched environment seeds and unseen instructions:

| Method | Hanging Mug | Place Can Basket | Place Bread Skillet | Place Burger Fries | Stack Bowls Three | Average ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LingBot-VA` | 19% | 69% | 72% | 82% | 74% | 63.2% |
| `+ VideoMAE` | 17% | **70%** | 76% | 90% | **78%** | 66.2% |
| **`+ PAVE` (Ours)** | **30%** | 69% | **81%** | **91%** | 76% | **69.4%** |

PAVE pushes the five-task average to **69.4%** (**+6.2 pp** over `LingBot-VA`, **+3.2 pp** over `+ VideoMAE`). The gains are not uniform across tasks—VideoMAE edges PAVE out by 1–2 points on *Place Can Basket* and *Stack Bowls Three*—but PAVE pulls far ahead on **Hanging Mug** (`17% → 30%`, **+13 pp** over VideoMAE), the task most sensitive to sustained grasp stability and precise contact geometry:

![Embodied manipulation rollouts on RoboTwin 2.0 comparing LingBot-VA, VideoMAE, and PAVE on Hanging Mug and Place Bread Skillet](/images/blog/pave-physics-video-encoder/fig5_robotwin_manipulation.png)
*Figure 3. RoboTwin 2.0 rollout progression on Hanging Mug and Place Bread Skillet, comparing LingBot-VA, LingBot-VA + VideoMAE, and LingBot-VA + PAVE.*

---

## 6. Takeaways, Trade-Offs, and What's Still Open

Three lessons from building PAVE generalize well beyond this specific encoder:

1. **Right objective + right inductive bias beats brute-force parameter count.** A 105M active-parameter encoder beat 300M–415M generalists because each piece—causal future prediction, SIGReg, PhysCentric breadth, sparse MoE routing, and BACE—closed a concrete failure mode of generic video pretraining.
2. **Whenever you align an auxiliary encoder through a frozen backbone, guard against free-riding.** Standard cross-entropy lets the strong frozen model solve the easy examples and starves the new pathway of gradient. Subtracting cached baseline logits (BACE) is a one-line fix that forces the new encoder to earn its keep on the cases the baseline gets wrong.
3. **Pretrained weights can hurt across paradigm shifts.** Moving from non-causal dense reconstruction to causal predictive MoE changed both the temporal geometry and the FFN symmetry enough that training from scratch beat VideoMAE and V-JEPA warm starts.

**Where this leaves off:** PAVE currently operates on fixed `16-frame`, `224×224` clips, pretrains without action conditioning, and aligns on ~30K VQA examples. Scaling this recipe to higher spatiotemporal resolution, longer causal horizons, and action-conditioned world-model prediction (as in V-JEPA 2) are the natural next steps—and an open test of how far physics-aware sparse encoders can go.

---

<details>
<summary><strong>Training & Evaluation Reference</strong></summary>

- **Architecture:** 12 Transformer blocks (8 dense + 4 top-1 MoE blocks with 8 routed experts and 1 shared expert), `105M` active parameters (`86M` for `PAVE-Dense`).
- **Stage I Pretraining:** 515,377 PhysCentric clips (`16` frames via `4×4` segment sampling, `224×224`), AdamW, `bf16`, global batch size `128` across 8 GPUs, linear warmup `1e-6 → 7.5e-5` (3 epochs) then cosine decay to `2.5e-5`, weight decay `0.05`, SIGReg weight `0.3`. Main results align from the epoch-69 checkpoint; all pretraining ablations compare 30-epoch runs.
- **Stage II Alignment:** >30K physical VQA pairs through frozen `Qwen3-VL-2B` (LM + native ViT frozen), constant LR `2e-5` (PAVE) and `1e-6` (projector), global batch size `16`, BACE $\alpha = 1.0$, $\lambda_{\text{corr}} = 1.0$, frozen baseline logits cached offline. Alignment projector discarded before downstream transfer.

</details>
