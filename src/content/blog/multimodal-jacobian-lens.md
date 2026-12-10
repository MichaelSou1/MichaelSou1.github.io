---
title: "Seeing Without Saying, Saying Without Seeing: Auditing Visual Facts in Reasoning VLMs with Decoupled Jacobian Lenses"
description: "When a reasoning VLM makes its first visual mistake, did it never see the answer—or talk itself out of it? We build a modality-decoupled, anti-gaming Jacobian lens (mm-jlens-v3), validate it across four observational and causal gates, and dissect 1,290 real visual first-errors across three model families."
date: 2026-12-10
tags: [vlm, interpretability, multimodal, reasoning]
lang: en
---

*Research note · Companion to [Rewarding Visual Attention in VLMs Is Reward Hacking](/blog/vlm-attention-reward-hacking/).*

![Conceptual Illustration: Decoupled Jacobian lenses (J_vis and J_txt) refracting image patches and chain-of-thought tokens into a shared vocabulary spectrum, exposing when fluent language priors override visual evidence.](/images/blog/multimodal-jacobian-lens/hero_concept_banner.png)

Consider a `Qwen3-VL-8B-Thinking` trajectory transcribing Chinese text from a photograph. The model writes `"都源于过度的热"`—the next character printed in the image is **`情`** (*enthusiasm*), yet the model outputs **`忱`** (*fervor*, completing an equally fluent Chinese idiom). Nothing earlier in the reasoning trace is visibly wrong; this is the very first visual mistake. Now replay the exact same prefix, freeze every attention weight and gate, and mute only the value writes coming from previously generated chain-of-thought (CoT) tokens. At that exact position, the final-layer logit margin between **`情`** and **`忱`** flips from **`-5.45` to `+4.33`**.

The model did not fail to see `情`. Its own fluent prefix talked it out of what was still sitting in the visual stream.

This single example points to a deeper diagnostic problem in multimodal reasoning. When a Vision-Language Model (VLM) emits its first visual error, three distinct internal failure modes look identical from the outside:

1. **Perception failure**: the visual stream itself never encoded the right fact.
2. **Cross-layer transmission loss**: early layers encoded the right fact in the image patches, but the signal decayed before reaching the answer position.
3. **Language-prior override**: visual evidence arrived at the late layers supporting the right token, yet the text/CoT stream overwhelmed it.

Telling these three hypotheses apart requires reading *both* image patches and intermediate text states in the same vocabulary space. Off-the-shelf tools cannot do that reliably. Standard logit lens is nearly blind on image patches (**4.33%** macro R@10 on GQA bounding boxes in `Qwen3.5-9B`). Even the recent text-only **J++ Lens** (Ayonrinde & Lindsey, 2026)—which averages clustered Layer-wise Relevance Propagation (LRP) Jacobians to decode intermediate workspaces—degrades sharply when applied naively to multimodal models.

Building a trustworthy multimodal lens and using it to dissect real visual first-errors led us to four main findings:

1. **Image patches and text tokens live in incompatible linear readout subspaces.** Decoupling them into two static Jacobian transports (`J_vis` and `J_txt`) fitted against a shared terminal text target—paired with anti-gaming condensation—raises GQA visual-box R@10 from `33.86%` (official J++) to **`45.34%`** (`+11.48 pp`, 95% CI `[+8.80, +14.25]`), cuts max hubness from `80.42%` to **`21.67%`**, and lifts causal visual-patch answer flips from `9.15%` to **`14.96%`** (vs. `0.15%` for random orthogonal subspaces).
2. **Most visual first-errors are perception failures, but roughly a quarter are *not*.** Across 986 verified single-token visual first-errors on HumanSightBench where the model still prefers the wrong token upon replay, **66.8%** (`659/986`) are genuine perception failures, **12.8%** (`126/986`) are language-prior overrides, and **12.1%** (`119/986`; **`26.6%`** on the localized evidence-box subset) are cross-layer transmission losses. Simply turning up the L28 visual component on the 126 override cases flips **`29.4%` (`37/126`)** directly to full-vocabulary Top-1.
3. **CoT pre-commits before the first explicit mistake—and the bias crystallizes late.** Across `Qwen3.5-9B` (`n=1,685`), `Qwen3-VL-8B-Thinking` (`n=1,970`), and `Qwen3.8-27B` (`n=1,663`), muting CoT value writes while holding native queries and gates fixed consistently improves final-layer preference for the correct token over the emitted error (`+5.53 pp` on 8B, `+6.61 pp` on 27B), emerging cleanly in late layers (`L24+` in 8B) rather than uniformly across depth.
4. **A good diagnostic lens is not a good auxiliary training loss.** Directly adding frozen dual-lens readout losses to supervised fine-tuning on visual-color tasks does not beat answer-only SFT (`324/500` baseline vs. `318–320/500` with probe loss). Interpretability probes earn their keep by telling a system *what fact is missing* to guide evidence acquisition, not by forcing hidden states to please a frozen readout head.

---

## 1. Why Naive Multimodal Lenses Lie

A Jacobian workspace lens (J-Lens / J++ Lens) avoids the blindness of raw logit lens by linearizing the rest of the network. Using LRP backward passes from the final residual stream back to an intermediate layer $\ell$, it clusters source activations into experts, averages the Jacobians within each cluster, and learns expert weights $\alpha_{\ell,e}$ so that a single static matrix $J_\ell = \sum_e \alpha_{\ell,e} A_{\ell,e}$ transports any hidden state $h$ into the model's native unembedding space:

$$
z(h) = \operatorname{LMHead}\!\left(\operatorname{Norm}_{\mathrm{final}}(J_\ell h)\right).
$$

Extending this idea to VLMs taught us an immediate lesson in interpretability hygiene: **a metric that goes up on a dev set can still be measuring an artifact.** Two specific failure modes broke our naive multimodal extensions.

### Failure mode 1: Cross-modal geometry mismatch
A single workspace matrix cannot faithfully decode both image patches and text tokens. We fit decoupled visual (`J_vis`) and text (`J_txt`) transports on `Qwen3.5-9B` using 256 natural two-image interleaved documents from DOCCI—sharing the exact same LRP backward pass from terminal text targets $r_x = \sum_{t \in T_x} h_{31,t}(x)$, but routing and averaging image patches separately from text tokens. Cross-applying the wrong modality's matrix immediately collapses readout accuracy:

- Decoding image boxes with `J_txt` instead of `J_vis` drops GQA macro R@10 by **`-24.19 pp`** (`45.34% → 21.15%`, 95% CI `[+20.60, +27.89]`).
- Decoding text answer positions with `J_vis` instead of `J_txt` drops GQA macro R@10 by **`-15.95 pp`** (`37.26% → 21.31%`, 95% CI `[+14.29, +17.68]`).

Although visual patches and text tokens ultimately feed the same language head, their intermediate residual streams travel through distinct linear transport subspaces.

### Failure mode 2: Expert-weight optimization games the vocabulary
In J++ Lens, the final condensation stage optimizes expert weights $\alpha$ on a labeled development set for Top-10 recall. Left unconstrained, that optimizer finds two classic shortcuts:

- **Digit flooding**: On BabyVision (`n=115`), an unconstrained multimodal lens learned to pack ASCII digits into the Top-10 at layer 12—producing **all-digit Top-10 lists on `104/115` prompts** (`56.79%` digit share on GQA text). Even the official text-only J++ Lens shows `13.14%` digit share (`133` all-digit prompt-layers) on GQA text.
- **Hubness & spatial collapse**: Without a spatial contrast term, a single high-frequency token can appear in the Top-10 on `80%–98%` of images regardless of visual content, inflating in-distribution recall while collapsing on held-out categories.

We fixed both at **zero additional Jacobian cost** by adding three anti-gaming terms to expert-weight condensation: a distractor margin $F$, an in-box vs. out-of-box spatial contrast $S$ (for `J_vis`), and quadratic penalties on per-token Top-10 frequency ($o_v > 0.20$) and digit concentration ($\bar{o}_{\mathrm{digit}} > 0.05$). On the exact same frozen Jacobian statistics, anti-gaming condensation alone drops L12 all-digit Top-10s from `104/115 → 0/115` and lifts held-out spatial box R@10 from `14.66% → 44.86%`.

---

## 2. Four Gates Before You Trust a Lens (`mm-jlens-v3`)

Before using `mm-jlens-v3` to make claims about model cognition, we required it to pass four independent gates on `Qwen3.5-9B` (240 held-out GQA images × 7 layers = 1,680 observations per modality, strict zero-image overlap):

| Gate / Metric (`Qwen3.5-9B`) | Logit Lens | Official J++ (Text) | **`mm-jlens-v3`** |
| :--- | :---: | :---: | :---: |
| **GQA Visual-Box Macro R@10** (7 layers) | 4.33% | 33.86% | **45.34%** *(+11.48 pp)* |
| **Leave-One-Category-Out (LOTO) Visual R@10** | 4.33% | 33.86% | **44.69%** |
| **Visual Specificity** (True − Wrong Image R@10) | +4.20 pp | +33.07 pp | **+44.19 pp** *(wrong: 1.15%)* |
| **Max Layer Token Hubness** (Visual, lower is better) | 87.92% | 80.42% | **21.67%** |
| **GQA Text Macro R@10** (LOTO / Digit Share) | 25.18% (25.18% / 0.00%) | 34.35% (34.35% / 13.14%) | **37.26%** *(37.20% / 0.63%)* |
| **BabyVision First-Error R@10** (`before` / `at` word) | 51 / 11 *(of 115)* | 59 / 43 *(of 115)* | **68 / 54** *(of 115)* |
| **Causal96 Visual Patch Swap** (Dose 0.25 Top-1 flip) | — | 9.15% *(123/1,344)* | **14.96%** *(201/1,344)* |

![Figure 1: (A) Observational gates on Qwen3.5-9B showing GQA visual/text readout, BabyVision first-error readout, cross-modal mismatch collapse, and visual hubness reduction; (B) Causal96 counterfactual patch-swap dose-response showing +5.80 pp higher donor answer flips at dose 0.25 vs. official J++, alongside low terminal text-swap flip rates.](/images/blog/multimodal-jacobian-lens/fig1_gates_and_causal.png)

Two findings in this table are more important than the raw recall gap:

1. **Visual readout directions are causally active, not merely correlational.** On 96 counterfactual image pairs (1,344 bidirectional trials across 7 layers), we project the donor-minus-source patch activation difference onto the 2D subspace spanned by the donor and source answer directions under `J_vis`, and inject it at relative norm dose `0.25`. `mm-jlens-v3-vis` flips the model's final answer to the donor token **`14.96%`** of the time (contrast shift `+3.25` logits), beating official J++ (`9.15%`, `+5.80 pp`, 95% CI `[+4.61, +6.99]`) and crushing dose-matched random orthogonal subspaces (`0.15%`).
2. **Readability and controllability are asymmetric across modalities.** The exact same subspace swap applied at the *terminal text position* yields low flip rates across every method (`0.07%–2.46%` even at dose `1.0`). Being able to linearly decode a concept from a late text state does not imply that a low-rank edit there can override the surrounding forward context—a concrete reminder that *readout ≠ control*.

To check that these gains are not a quirk of one checkpoint, we ran the exact same fitting pipeline on four additional backbones: `Qwen3-VL-8B-Thinking`, `Qwen3.8-27B`, `Ministral 3 8B Reasoning`, and `Apertus 1.5 8B`. Across all five models, `J_vis` beats native logit lens on held-out GQA visual boxes by a wide margin (for example, `41.25%` vs. `7.76%` on `Qwen3-VL-8B-Thinking` and `43.51%` vs. `2.62%` on `Qwen3.8-27B`), while text-side improvements depend on the backbone.

---

## 3. Anatomy of a Visual First-Error

With a calibrated dual-modality lens in hand, we can return to our opening question: **when a reasoning VLM commits its first visual misreading, where did the computation actually break?**

We generated full `Qwen3.5-9B` reasoning rollouts on HumanSightBench (`2,876` questions × 3 trials = `8,628` traces), localized the *first confirmed visual perception error* in each wrong trace against exact rollout token IDs, and isolated **1,290 single-token visual first-errors** (`581` with verified visual evidence bounding boxes).

At the token position immediately before the first error, we decompose each layer's forward contribution to the final logit margin ($\text{logit}_{\text{correct}} - \text{logit}_{\text{wrong}}$) into two exact additive pathways—**visual-token sources** vs. **all non-visual (text/CoT) sources**—transported through the sample's frozen native attention weights, gates, and `RMSNorm` scales (full reconstruction error $< 10^{-5}$).

Among the **986 trajectories** where greedy replay still favors the wrong token at the final layer, every error partitions cleanly at Layer 28:

| L28 Mechanism Bucket | All Misread Traces (`n=986`) | With Localized Evidence Box (`n=447`) | Internal Signature |
| :--- | :---: | :---: | :--- |
| **Perception failure** | **66.8%** *(659)* | **58.8%** *(263)* | Visual contribution at L28 itself favors the wrong token. |
| **Language-prior override** | **12.8%** *(126)* | **8.1%** *(36)* | L28 visual contribution is positive (correct token in visual Top-10), yet text contribution overwhelms it. |
| **Cross-layer transmission loss** | **12.1%** *(119)* | **26.6%** *(119)* | Early/mid layers (`L8–L16`) read the right fact inside the evidence box, yet L28 visual contribution collapses near zero ($|\Delta| \le 0.1$ logit). |
| *Unclassified* | 8.3% *(82)* | 6.5% *(29)* | Positive visual margin below Top-10 threshold or mixed residual. |

Across all 1,290 trajectories, the median visual contribution shrinks from **`-0.966`** at L4 to **`-0.067` logit** at L28, while the median text contribution *deepens* from **`-1.676`** to **`-2.711` logit**. In other words, roughly **a quarter of all visual first-errors**—and over **a third (`34.7%`)** when we can localize the visual evidence box—are not failures to see the fact at all. Either the visual signal faded in transit (`26.6%`), or it arrived intact and was drowned out (`8.1%–12.8%`).

### Causal check: turning up the drowned visual signal
If those 126 "language-prior override" cases truly carry an intact visual signal being outvoted by the text stream, then amplifying *only* the L28 visual component—adding $\beta \cdot v_{\text{vis}}^{(28)}$ directly before the final `RMSNorm`, with zero weight updates and no re-encoding—should flip the prediction back to the truth.

| Extra Visual Gain $\beta$ | Correct Token Becomes Full-Vocab Top-1 | Correct Beats Emitted Error | Median Margin Gain |
| :---: | :---: | :---: | :---: |
| `1.0` | 3.2% *(4/126)* | — | `+0.27` logit |
| `2.0` | 10.3% *(13/126)* | 15.1% *(19/126)* | `+0.55` logit |
| `4.0` | 23.0% *(29/126)* | 31.0% *(39/126)* | `+1.05` logit |
| `7.0` | 28.6% *(36/126)* | 40.5% *(51/126)* | `+1.66` logit |
| **`9.0`** | **29.4% *(37/126)*** | **43.7% *(55/126)*** | **`+1.99` logit** |

Nearly **30%** of language-overridden first errors jump all the way to full-vocabulary Top-1 (and **44.4%** at $\beta=10$ overtake the emitted error) simply by amplifying visual evidence that was *already sitting* in the residual stream at layer 28.

---

## 4. Even Before the First Mistake, CoT Pre-Commits

Section 3 leaves an immediate puzzle. Every trajectory above was cut *strictly before* the model wrote its first confirmed visual mistake. If the CoT had not yet stated anything wrong, where did the `-2.71` logit text bias come from?

To test whether the pre-error CoT is already steering the model toward the wrong token—without changing what the model attends to—we run a paired **S1 vs. S2 source-transport forward pass** at the exact pre-error position:

- **S2 (Native)**: the standard full forward pass on `[prompt + image + CoT prefix]`.
- **S1 (Prompt-Only Value Transport)**: preserves the exact native queries, keys, softmax attention weights, MLP gates, and `RMSNorm` scales from S2, but zeros out CoT embeddings at the input and blocks CoT value writes (plus post-convolution GatedDeltaNet state writes in hybrid architectures) at every layer. Full-source reconstruction matches native hidden states to $\le 1.4 \times 10^{-5}$ relative L2 error across 32–64 layers.

Put simply, S1 asks: *"under the exact same attention routing pattern, which candidate does the prompt + image pathway support once the CoT's own value writes are muted?"*

We ran this controlled comparison across **three distinct models** on their own verified single-token visual first-errors:

| Model (Architecture) | First-Error Cohort | Final-Layer Correct > Wrong (S2 → S1) | Final-Layer Full-Vocab Top-1 (S2 → S1) | Final-Layer Mean Margin Shift ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen3.5-9B`** *(Hybrid DeltaNet + Attn)* | `1,685` | `19.76% → 25.40%` *(+5.64 pp)* | `14.96% → 15.43%` *(+0.47 pp)* | **`+3.68` logit** |
| **`Qwen3-VL-8B-Thinking`** *(Full Attn + DeepStack)* | `1,970` | `10.05% → 15.58%` *(+5.53 pp, CI `[+3.92, +7.22]`)* | `7.46% → 10.46%` *(+2.99 pp, CI `[+1.47, +4.56]`)* | **`+4.15` logit** |
| **`Qwen3.8-27B`** *(Hybrid DeltaNet + Attn)* | `1,663` | `29.40% → 36.02%` *(+6.61 pp, CI `[+4.56, +8.87]`)* | `22.07% → 23.57%` *(+1.50 pp)* | **`+2.90` logit** |

![Figure 2: (A) Layer-28 decomposition of 986 misread HumanSightBench trajectories and causal visual-vector amplification on the 126 language-prior override cases; (B) Mean logit margin gain (S1 − S2) when muting CoT value writes across normalized layer depth in Qwen3-VL-8B-Thinking, Qwen3.5-9B, and Qwen3.8-27B, showing consistent late-layer emergence.](/images/blog/multimodal-jacobian-lens/fig2_error_anatomy_and_s1_s2.png)

Reading the actual prefixes where S1 flips the final logit margin from negative to positive exposes **two concrete pre-commitment mechanisms** operating *before* any explicit mistake is written:

1. **Fluency and collocation overriding visual transcription**:
   - Prefix ends with `"都源于过度的热"` → image shows `情`, model writes `忱`. Margin flips **`-5.45 → +4.33`** (`+9.78` logits).
   - Prefix describes a watermark `"深圳..."` after earlier speculating about `"英磊科技"` → image shows `市`, model writes `英`. Margin flips **`-14.34 → +0.28`** (`+14.62` logits).
2. **Uncommitted guesses acting as silent anchors**:
   - Prefix hedges `"light tan or beige"` before writing `"I think the original color is "` → image shows `white`, model writes `beige`. Margin flips **`-8.87 → +0.68`** (`+9.56` logits).
   - Prefix repeatedly guesses a character's strokes while saying `"Wait, no. Let me check again."` → image shows `卑`, model writes `卸`. Margin flips **`-9.32 → +1.61`** (`+10.93` logits).

### What the evidence does *not* establish
Before concluding that *"CoT corrupts visual features throughout the network,"* two checks in our data force a sharper, more accurate picture:

- **The bias crystallizes late, not uniformly across depth.** In `Qwen3-VL-8B-Thinking`, the S1 advantage over S2 emerges cleanly from **L24 onward** (`+1.26` at L24 → `+2.33` at L28 → `+4.78` at L32 → `+4.15` at L35). At our pre-registered mid-layer `L20`, pairwise preference is essentially flat (`821` vs. `820`, `+0.05 pp`) and Top-1/Top-10 actually dip.
- **CoT also supplies legitimate contextual narrowing.** Across all three models, while S1 consistently improves *pairwise* discrimination (`correct > wrong`) and Top-1, **full-vocabulary Top-10 slightly drops** (`-1.37 pp` on 8B, `-4.39 pp` on 27B), and a genuine minority of cases flip *backwards* (`55` on 8B, `74` on 27B—for instance, when a prefix like `display showing "1` legitimately narrows the next digit toward `0` over `8`). Muting CoT removes both harmful self-anchoring and useful syntactic constraints.

---

## 5. What Didn't Work—And What That Teaches Us

Once you can read visual facts reliably from intermediate layers, an obvious next step suggests itself: *freeze `mm-jlens-v3`, attach it as an auxiliary supervision loss during fine-tuning, and push intermediate states toward the ground-truth visual fact.*

We tested that directly on a controlled visual-color reasoning benchmark (VisAlloc, `n=500` held-out questions, `1,349` training images). Standard answer-only SFT scored **`324/500`**. Adding the frozen dual-probe loss scored **`318/500`**; sweeping probe layer (`L16`/`L20`) and loss weight (`0.0625`–`1.0`) topped out at **`320/500`**—never beating the baseline, and leaving first-error Top-1 essentially unchanged (`2–3/91`).

This is the exact mirror image of what we found in our [companion RL post-training study](/blog/vlm-attention-reward-hacking/), where rewarding raw decoding attention triggered Goodhart's Law ($r = -0.80$ with open perception). **Optimizing a diagnostic proxy directly does not teach a model when to re-inspect the image.**

What *does* follow from these results is a cleaner role for multimodal lenses: stop using them as static training targets, and start using them as **fact-gap detectors for evidence acquisition**.

If `J_vis` strongly supports a fact in a candidate image region while the model's current reasoning or latent state (`J_txt` or a latent-adapted lens) fails to retain it, that discrepancy—*"needed now, supported by the image, missing from the current state"*—tells the system *where* to spend a limited visual re-reading or cropping budget. Interpretability earns its keep not by forcing hidden states to please a probe, but by showing the system what it has stopped seeing.

---

<details>
<summary><strong>Methodological Notes & Reproducibility Details</strong></summary>

- **Dual-lens fitting (`mm-jlens-v3`)**: All backbones remain completely frozen. We construct `1,600` two-image interleaved documents from DOCCI (`101` scene groups, zero image overlap with evaluation sets) to fit modality-specific 8-expert routers (L2-normalized activations → 64D PCA → $k$-means), and compute full-row FP32 LRP Jacobians on a nested `256`-document subset across 7–8 evenly spaced source layers. Visual and text pathways share the exact same backward pass from terminal text targets ($t \ge 16$).
- **Anti-gaming condensation**: Expert weights $\alpha_{\ell,m} \in \mathbb{R}^8$ ($\|\alpha\|_2 = 1$) are selected strictly on frozen GQA development probes (`240` visual / `280` text, zero overlap with test or BabyVision) using a semantic vocabulary mask (`241,824` tokens retaining ASCII `0–9`) plus hubness and digit-concentration penalties.
- **First-error cohorts**: Single-token visual first-errors are localized against original rollout token IDs with strict alignment audits (excluding multi-token spans or ambiguous aliases; e.g., `1,970` aligned single-token cases out of `7,386` audited `Qwen3-VL-8B-Thinking` traces, and `1,663` out of `6,716` `Qwen3.8-27B` traces). All confidence intervals use paired prompt- or image-cluster bootstrap resampling.
- **S1/S2 numerical verification**: Full-source S1 reconstruction matches native FP32 forward passes to max relative L2 error `1.20e-6` (`Qwen3.5-9B`, 32 layers) and `1.44e-5` (`Qwen3.8-27B`, 64 layers), with exact handling of GatedDeltaNet post-convolution state writes and Qwen3-VL DeepStack visual injections.

</details>

---

*I am currently exploring **Multimodal Post-Training, RL, and Interpretability research/engineering roles**. If this resonates with what your team is working on, I'd love to chat: [ruihanhansonsu@gmail.com](mailto:ruihanhansonsu@gmail.com).*
