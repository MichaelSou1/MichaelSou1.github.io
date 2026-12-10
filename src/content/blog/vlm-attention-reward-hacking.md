---
title: "Rewarding Visual Attention in VLMs Is Reward Hacking"
description: "In a controlled 10-arm GRPO comparison, decoding-attention rewards inflate raw image attention while cutting internal visual alignment in half (r = -0.80 vs. open perception). Here is what actually unlocks visual rechecking—and why freezing all 36 attention layers and training only MLPs still crosses the large-scale RL phase transition."
date: 2026-12-09
updated: 2026-12-10
tags: [vlm, post-training, rl, interpretability]
lang: en
---

*Paper coming soon.*

![Conceptual Illustration: Staring at background patches without seeing versus routing true visual evidence through distributed representations.](/images/blog/vlm-attention-reward-hacking/hero_concept_banner.png)

If you train a Vision-Language Model (VLM) to reason with long chains of thought, you quickly run into an annoying failure mode: the model talks itself out of what is right in front of its eyes. On a visual question like reading two Chinese characters (`劦荔`) or counting turns along a colored path, the model often answers correctly if you ask it to answer immediately—then flips to the wrong answer once you let it think. In our audit of 123 such flips on HumanSightBench, 106 began with a small visual misreading early in `<think>` (median position: token 69), and the model never recovered, even though the image stayed in its context the whole time.

Over the past year, a popular fix has spread across the multimodal RL literature—including *Remember-R1*, *Reflection-V*, and *VGPO*: **add an auxiliary reward that encourages the model to put more attention weight on image tokens during decoding**. The idea feels obvious. If long reasoning causes visual attention to fade, reward the model for looking at the image more, and it should catch its own visual mistakes.

We tested this idea directly in a controlled 10-arm online GRPO comparison—same base model, same starting checkpoint, same training data, same compute budget—and then inspected what changed inside each model. **The hypothesis fails, and the failure is instructive.** Models trained with decoding-attention rewards easily drive up the attention score they are paid to optimize, while their internal visual representations degrade and their benchmark scores fall to the bottom of the table. Across ten post-trained models, late-layer decoding attention to the image correlates *negatively* with open-ended visual perception accuracy ($r = -0.80$).

Tracing why this proxy backfires led us to a different picture of how multimodal post-training actually works:

1. **Decoding attention rewards are a reward-hacking trap.** Optimizing raw image-attention weights decouples attention mass from useful visual readout, cuts hidden-state visual alignment in half, and adds 8–10 seconds per RL step for worse accuracy.
2. **Reasoning VLMs do not "forget" the image—early claims lock subsequent layers out of it.** Writing an intermediate visual commitment ("I count 3") re-routes later attention queries so they ignore new visual evidence, even when that evidence is still sitting in the cache.
3. **SFT sets the starting geometry; large-scale online RL triggers the phase transition.** Offline SFT with rechecking traces rotates the internal control subspace by $53^\circ$, but cannot break long-chain visual lock-in by itself. Scaling online RL to 1,000 steps breaks through—and flips the underlying mechanism from prefill re-encoding to genuine decoding-time rechecking.
4. **Distributed MLPs are both necessary and sufficient for the RL phase transition.** With the vision encoder frozen, MLP layers absorb ~71% of RL weight updates (replicated across Qwen3-VL, InternVL3.5, OneThinker, and Vero) and ~79% of the causal gain in visual self-correction. Even more striking: freezing all 36 attention layers (zero change across all 216 attention tensors) and training only MLPs to 1,000 steps still crosses the visual-conflict phase transition (`71.0%`, vs. `27.5%` for Attention-Only)—while beating full-parameter RL by **`+3.1 pp`** on five-benchmark static accuracy.

---

## 1. Rewarding Visual Attention Backfires

### What we compared

To compare RL recipes without confounds, we started from a single clean `Qwen3-VL-8B` checkpoint (`SFT-Recheck`, trained with a frozen vision encoder) and trained ten online GRPO arms under the same budget: 500 steps, 64 prompts per step, 8 rollouts per prompt (320,000 trajectories per arm), using the same deduplicated verifiable RL pool.

- **Decoding-attention reward baselines**: *Remember-R1-Mem* (rewards late-minus-early image attention in the final layer), *Reflection-V* (rewards the ratio of second-half to first-half image attention on correct rollouts), and *VGPO* (weights token advantages by cosine similarity to visual token hidden states—zero extra labels and FlashAttention-compatible).
- **Outcome GRPO**: standard verifiable answer correctness + format reward.
- **Counterfactual Outcome RL (`Ours-*-CF`)**: our zero-label alternative, which uses pure outcome correctness on two simple visual tasks mixed into each RL batch (60% standard verifiable visual reasoning, 20% **paired image consistency**, and 20% **mid-chain image swaps**). Let's spell out those two counterfactual tasks because they are the whole method:
  - *Paired image consistency*: two images $(I_A, I_B)$ share the exact same question $Q$ (for instance, a real photo pair where an object count changes, or a bar chart where one bar is edited) so their ground-truth answers differ ($y_A \neq y_B$). A correct rollout on $I_A$ gets a `+0.5` bonus scaled by the group's accuracy on $I_B$. If the model guesses from language priors, it gets one right and the other wrong, so the bonus vanishes.
  - *Mid-chain swap rollouts*: we sample a `<think>` trace on $I_A$, cut it midway (35–55% through, after an initial visual observation is written), silently replace the image with $I_B$, and sample 8 continuations from that prefix. Policy gradients apply *only* to the continuation tokens, and the reward is simply whether the final answer matches $I_B$. No "wait" or "recheck" keywords are ever rewarded; no attention matrices are ever materialized.

![Method Overview: Comparing decoding-attention proxy rewards against Counterfactual Outcome RL (Ours-CF).](/images/blog/vlm-attention-reward-hacking/method_counterfactual_rl.png)

### What happened

| Model (all at 500 RL steps) | 5-Bench Avg (native / forced) | HallusionBench | Open Perception (`C→W` flips) | Mid-CoT Image Swap | Visual Conflict Update | Extra Reward Overhead | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Starting SFT Checkpoint* | *69.1 / 69.8%* | — | — | *21.6%* | *15.0%* | — | — |
| Outcome GRPO | 68.0 / 68.2% | 71.2% | 49.0% (110) | 22.0% | 15.9% | 0.0 s/step | 82.4 GB |
| Reflection-V | 67.5 / 67.8% | 70.9% | 48.0% (111) | 38.7% | 11.1% | +8.5 s/step | 81.5 GB |
| Remember-R1-Mem | 67.4 / 67.6% | 70.6% | 47.7% (111) | **40.1%** | 15.5% | +10.6 s/step | 81.7 GB |
| VGPO | 67.6 / 67.9% | 70.2% | **50.2%** (92) | 28.4% | 17.9% | +6.3 s/step | 81.9 GB |
| **Ours-Full-CF** | 67.7 / 67.8% | 70.2% | 49.7% (**71**) | 38.9% | **73.4%** | **0.0 s/step** | 81.0 GB |
| **Ours-MLP-Only-CF** (attn frozen) | 69.0 / 69.3% | **72.9%** | 49.5% (105) | 23.2% | 26.1% | **0.0 s/step** | 79.3 GB |
| **Ours-All-LoRA-CF** ($r=11$, 0.34% params) | **69.8 / 70.3%** | 70.3% | 47.7% (123) | 19.5% | 17.4% | **0.0 s/step** | **71.1 GB** |

*(5-Bench Avg averages HallusionBench, MMVP, MathVista testmini, MMStar, and VisualSwap Standard. Open Perception covers 1,122 questions across PerceptionBench, HumanSightBench, ChartQA, and CLEVR; `C→W` counts questions answered right without CoT that flipped wrong after thinking. Visual Conflict Update tests whether the model corrects itself when an early claim in `<think>` contradicts the real photograph.)*

At first glance, *Remember-R1-Mem* and *Reflection-V* look competitive on the mid-CoT swap benchmark (38.7–40.1%). Look across the rest of the row, though, and the trade-off falls apart: they finish last on both the five-benchmark static suite (67.4–67.5%) and open perception (47.7–48.0%), leave visual conflict updating stuck at 11.1–15.5%, and spend an extra 8.5–10.6 seconds every step just to materialize attention matrices during training.

![Case Study: Real rollout comparison on a CV-VQA visual conflict prompt. Remember-R1-Mem invents a nonexistent third person despite having the highest decoding image attention, whereas Ours-Full-CF overrides the stale claim.](/images/blog/vlm-attention-reward-hacking/hero_case_study.png)

To see why, we audited all eleven checkpoints (the starting SFT plus all ten RL arms) on 407 held-out visual questions, measuring both the rewarded attention proxies and direct internal grounding signals:

| Model | Late-Layer Image Attn | Attn Ratio (Layer 24) | Causal Readout Heads (Layer 24) | Hidden-State Visual Alignment |
| :--- | :---: | :---: | :---: | :---: |
| *Starting SFT* | 0.0133 | 0.822 | 0.126 | 0.081 |
| **Remember-R1-Mem** | **0.0144** *(highest)* | **1.098** *(highest)* | 0.099 | **0.049** *(collapsed)* |
| **Reflection-V** | **0.0134** *(2nd)* | **1.085** *(2nd)* | **0.091** *(lowest)* | **0.046** *(lowest)* |
| Ours-Full-CF | **0.0103** *(lowest)* | **0.572** *(lowest)* | 0.106 | 0.118 |
| Ours-MLP-Only-CF | 0.0115 | 0.767 | 0.115 | 0.128 |
| Ours-All-LoRA-CF | 0.0122 | 0.822 | 0.116 | 0.116 |

![Figure 1: Raw decoding attention correlates negatively with open perception (r = -0.80), while Layer-24 causal readout heads correlate strongly positively with 5-benchmark static accuracy (r = +0.90).](/images/blog/vlm-attention-reward-hacking/fig1_reward_hacking_scatter.png)

*Remember-R1-Mem* and *Reflection-V* pushed their target metrics—late-layer image attention and layer-24 attention retention—to the highest values in the study. **In doing so, they cut hidden-state visual alignment in half** (from 0.081 down to 0.046–0.049, while our counterfactual RL arms raised it to 0.116–0.128) and drove the actual causal readout heads in layer 24 to the lowest values in the table.

Across all ten RL models, raw late-layer image attention correlates **strongly negatively** with open perception ($r = -0.80$) and visual conflict updating ($r = -0.51$), and has zero correlation with HallusionBench ($r = 0.00$). Meanwhile, the causally identified readout heads in layer 24 correlate **strongly positively** with the five-benchmark average ($r = +0.90$), and hidden-state visual alignment correlates positively with open perception ($r = +0.60$).

This is Goodhart's Law in action. Attention weights are easy to game: the policy can dump probability mass onto uninformative background patches or sink tokens without routing useful visual features into the residual stream.

---

## 2. Why Reasoning VLMs Actually Stop Using the Image

If "fading visual attention" is the wrong mental model, what *does* happen when a VLM gets stuck on an early mistake?

### A concrete case study: the silent image swap
Take two real photographs from CV-VQA that differ only in object count—say, Image A has 3 dogs and Image B has 4. We let `Qwen3-VL-8B-Thinking` reason naturally on Image A until it finishes `<think>` and is about to emit the final number. Right before that final token, we intervene on its KV cache in three ways:

1. **Swap only the image tokens' KV cache to Image B.** Result across 619 trajectories: **0% change**. Every single trajectory still answers `3`.
2. **Swap the text-prompt KV cache to Image B** (the question and prompt tokens, which already absorbed visual information during prefill), while keeping the old `<think>` trace readable. Result: the logit margin shifts by only **`+2.89`**, and free-form answers barely move.
3. **Keep the exact same Image B prompt KV cache, but mask out the old `<think>` trace** so the answer token cannot read it. Result: the logit margin jumps to **`+11.47`**—a non-additive gap of `+8.58` logits—and **83% of trajectories flip to `4`**.

The visual evidence was never erased or forgotten. The chain of thought was actively suppressing how later layers read it.

### Content vs. Control
Self-generated reasoning tokens affect downstream computation in two distinct ways:
- **Content**: writing *"I see 3 dogs"* directly adds evidence toward the answer `3`.
- **Control**: writing an intermediate *commitment* rewrites subsequent query vectors so that later layers become insensitive to *any* new visual evidence.

Two quick checks show that the control effect—not wording or confidence—is what locks the model in:

- **Task role matters; hedging tone does not.** Holding the number, position, and length fixed, changing a sentence from confident (*"There are definitely 3"*) to hesitant (*"Let me double-check, maybe 3"*) barely changes visual sensitivity. Changing the *exact same number* from a candidate mention (*"Could it be 3?"*) to a count assertion (*"I count 3"*) immediately cuts visual sensitivity by `1.61` logits.
- **It is query-driven and holds across architectures.** Replacing only the query vectors at the answer position recovers ~90% of the visual sensitivity lost to an assertion. We checked four different VLM families—`Qwen3-VL` (standard GQA), `GLM-4.1V` (2-KV GQA), `Gemma 4 E4B` (35 sliding-window + 7 global layers), and `Qwen3.5-9B` (hybrid GatedDeltaNet + full attention). All four show assertion-induced visual lock-in under `<think>`, though each architecture implements it with its own hardware: concentrated readout heads in Qwen3-VL, distributed positive heads (363/416) in GLM-4.1V, collapse onto the 7 global layers in Gemma 4, and recurrent state overwriting across the 24 linear-attention layers in Qwen3.5.

### Why we cannot just steer it at test time
A natural question for any interpretability researcher: *if you found the control subspace and the key readout heads (like `L24 H28–31`), why not steer them at inference time instead of running RL?*

We tested that directly. Zero-mask steering on the top readout heads boosts controlled photo updating by `+16.4 pp` without breaking multi-step arithmetic. Yet on 1,122 open-ended perception questions, every static thinking-time intervention hurts natural trace completion (dropping it from 80.1% to 68.5–75.1%) and breaks roughly as many originally correct answers as it saves (30 rescued vs. 43 broken). A static steering knob cannot tell *when* the model should trust a valid deduction versus *when* it should doubt an observation and re-inspect the image. That policy has to be learned during post-training.

---

## 3. SFT Sets the Prior; Large-Scale RL Drives the Phase Transition

To separate what SFT does from what RL does, we ran a controlled 2×2 experiment on `Qwen3-VL-8B-Instruct` with the **vision encoder completely frozen**.

First, we built two 16,000-example visual reasoning SFT datasets with the *exact same questions, gold answers, and token lengths* (median length difference: `0.000%`, mean: `-0.156%`):
- **`SFT-Mono`**: 100% monotonic forward reasoning (no backtracking or hesitation).
- **`SFT-Recheck`**: 70% byte-identical to `SFT-Mono`, plus 30% realistic traces where the model makes an initial visual mistake, catches it, and corrects itself.

Then we scaled online counterfactual GRPO-RL (colocated SGLang + native FSDP2 with DAPO dynamic sampling) from both SFT checkpoints out to **1,000 steps** (512,000 trajectories per arm).

![Figure 2: Scaling curves from step 0 to 1,000 on Mid-CoT Image Swap and Visual Conflict Self-Correction, plus the step-1,000 benchmark gap between Recheck-RL and Mono-RL.](/images/blog/vlm-attention-reward-hacking/fig2_rl_scaling_phase_transition.png)

| Checkpoint | Clean `<think>` Visual Signal | Visual Conflict Update (`n=207`) | Mid-CoT Image Swap (forced) | 5-Bench Avg (native / forced) | Open Perception (native, `C→W`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base (`Qwen3-VL-8B-Instruct`) | 1.668 | 16.9% | 39.5% | — | — |
| `SFT-Mono` (step 0 RL) | 0.505 | 5.8% | 20.2% | 68.4% *(native)* | 50.3% (127) |
| `SFT-Recheck` (step 0 RL) | 1.108 | 15.0% | 21.6% | 67.6% *(native)* | 48.7% (125) |
| `Recheck-RL` @ 250 steps | 1.421 | 31.4% | 23.8% | — | — |
| `Recheck-RL` @ 500 steps | 1.654 | 73.4% | 37.3% | 67.7 / 67.8% | 49.7% (71) |
| **`Recheck-RL` @ 1,000 steps** | **1.791** | **74.9%** | **43.8%** | **65.1 / 65.5%** | **50.6% (51)** |
| `Mono-RL` @ 1,000 steps | 1.187 | 72.0% | 38.2% | 61.0 / 61.5% | 42.0% (68) |
| *Public ref: OneThinker-RL* | — | — | *41.3%* | — | — |

*(Clean `<think>` Visual Signal measures the normalized logit sensitivity to a paired image swap before any assertion is written.)*

Three post-training findings stand out:

1. **Monotonic SFT crushes visual sensitivity—and offline SFT alone cannot break long-chain lock-in.** `SFT-Mono` cuts the clean `<think>` visual signal by 70% (`1.668 → 0.505`) and drops visual conflict updating to `5.8%`. Mixing 30% rechecking traces (`SFT-Recheck`) keeps `2.2×` stronger visual signal (`1.108`) and preserves conflict updating (`15.0%`). Yet on the harder, long-chain Mid-CoT Image Swap benchmark (VisualSwap), *both* SFT checkpoints collapse from the base model's `39.5%` down to `20.2–21.6%`. Offline imitation sets a better prior, but it does not teach the model when to look back during long free-form reasoning.
2. **Online RL hits a sharp phase transition between 250 and 1,000 steps.** At 250 steps, `Recheck-RL` barely moves VisualSwap (`21.6% → 23.8%`). Between step 250 and step 1,000, the curve jumps: `23.8% → 37.3% → 41.5% → 43.8%`, beating the public `OneThinker-RL` reference (`41.3%`) while keeping the vision encoder frozen. Visual conflict updating climbs from `15.0%` to `74.9%`, and `C→W` flips on open perception drop from `125` down to `51`.
3. **The SFT starting point sets the Pareto ceiling for large-scale RL.** Pushing `Mono-RL` to 1,000 steps eventually pries open visual lock-in (`38.2%` on VisualSwap, `72.0%` on conflict updating), but breaking that entrenched habit damages general capabilities: at step 1,000, `Recheck-RL` strictly beats `Mono-RL` on every metric—`+5.6 pp` on VisualSwap, `+8.6 pp` on Open Perception, and `+4.1 pp` across all five static benchmarks (`MathVista +6.6 pp`, `VisualSwap Standard +7.2 pp`, `MMStar +3.2 pp`).

---

## 4. Inside the Black Box: What RL Actually Changes

If the vision encoder does not move at all (`0.0` change across all 327 ViT tensors) and rewarding attention weights backfires, what internal parameters actually drive this phase transition?

We ran weight-delta audits, subspace tracking, and cross-checkpoint causal patching across our controlled runs and three public RL chains (`InternVL3.5`, `OneThinker`, and `Vero`).

![Mechanistic Overview: Two-stage post-training dynamics from SFT subspace rotation to short-RL prefill re-encoding and large-scale RL decoding rechecking.](/images/blog/vlm-attention-reward-hacking/mechanism_two_stage.png)

![Figure 3: (A) MLPs consistently absorb ~67–75% of total RL weight-update energy across four VLM chains; (B) Cross-checkpoint KV-cache patching reveals a mechanism flip from prefill dominance at 250 steps to decoding dominance at 1,000 steps.](/images/blog/vlm-attention-reward-hacking/fig3_mlp_energy_and_mechanism_flip.png)

### SFT rotates the coordinate system; RL updates inside it
In `SFT-Recheck`, the first 187 steps of supervised training rotate the layer-23 control subspace by **`53.1°`** relative to `SFT-Mono`, flipping its conditional gating sign from strongly negative to positive. Online RL behaves very differently: from 250 to 1,000 steps, RL rotates the subspace smoothly by only `7.9° → 18.3°` (matching the `13.8°–19.1°` range we measured on public `Vero`, `InternVL3.5-RL`, and `OneThinker-RL`) while reusing 17–19 of the top-20 causal SFT heads. Crucially, the angle between `Recheck-RL` and `Mono-RL` stays wide (`53.1° → 56.2°`) through 1,000 steps—large-scale RL does not rotate a locked-in SFT model back onto the healthy trajectory.

### Distributed MLPs carry ~71% of the RL update—and ~79% of the causal gain
Across every RL chain we inspected, **MLP layers absorb 67–75% of the total weight-update energy** (`71.3%` in our `Recheck-RL`, `75.2%` in `InternVL3.5`, `69.2%` in `OneThinker`, `66.8%` in `Vero`), while all attention projections combined account for ~22%.

To test causality rather than norm size, we transplanted module-level weight deltas (`ΔW = W_RL - W_SFT`) back onto the starting SFT checkpoint:
- On our 1,000-step `Recheck-RL`, transplanting **all 36 MLP layers alone recovers 79.0%** of the visual conflict gain (and removing them eliminates 79.8%). Transplanting **all 36 attention layers recovers only 14.5%** (removing them eliminates 16.9%).
- On `Mono-RL-1000`, removing the MLP delta eliminates **95.6%** of the conflict gain.
- On public checkpoints, removing the MLP delta eliminates **82.6%** of the conflict gain in `OneThinker-RL` and **72.0%** in `InternVL3.5-RL`, consistently outperforming attention-only transplants.

### The two-stage mechanism flip: Prefill → Decoding
The most surprising result came from **KV-cache patching** between the SFT and RL checkpoints—running the prefill pass with one model and the decoding pass with the other:

- **At short RL scale (250 steps)**: `86.7%` of the conflict-updating gain lives in the **Prefill KV cache**. Feeding `RL-250`'s prefill cache into the *unmodified SFT decoder* jumps accuracy from `15.0%` to `21.3%` (13 wins / 0 losses), while feeding `SFT`'s prefill cache into the `RL-250` decoder barely moves (`15.9%`). Short RL mostly teaches the MLPs to encode cleaner, more interference-resistant visual states during prefill.
- **At large RL scale (1,000 steps)**: the mechanism **flips**. Basic clean-image reading still lives 100% in prefill, but free-form visual self-correction (`15% → 74.9%`) is now **Decoding-dominated**: `SFT Prefill + RL-1000 Decode` recovers **`81.5%`** of the gain (and `63.5%` on `Mono-RL-1000`), compared to `35.5%` (`6.6%` on Mono) for `RL-1000 Prefill + SFT Decode`.

That resolves the scaling puzzle: 250 steps of RL only sharpens initial visual encoding, which is why VisualSwap barely budges; 500–1,000 steps gives the distributed MLPs enough optimization signal to reshape the *decoding-time rechecking policy* itself.

---

## 5. Practical Recipes: Freezing Attention Crosses the Transition Without Static Forgetting

If MLPs carry 71% of the update energy and 79% of the causal gain, an obvious practical question follows: **what happens if we freeze all 36 attention layers during RL and train only the MLPs?**

We tested this in two stages: first across our 10-arm 500-step GRPO matrix (comparing full-parameter RL, `MLP-Only`, `Attn-Only`, and parameter-matched LoRA at ~30M trainable parameters / 0.34% of the model), and then via a **symmetric 500 → 1,000-step continuation** of `MLP-Only` vs. `Attn-Only` to match the learning-rate integral of the 1,000-step full-parameter schedule (`1.51×` higher integrated LR in the 1k cosine schedule).

![Figure 4: (A) Static accuracy vs. dynamic visual self-correction across all RL arms, showing MLP-Only-CF (1k) dominating the Pareto frontier; (B) Symmetric 500 → 1,000-step continuation: freezing all 36 attention layers still crosses the conflict phase transition (71.0%), while Attn-Only stalls at 27.5%.](/images/blog/vlm-attention-reward-hacking/fig4_pareto_recipes.png)

### The symmetric 1,000-step verdict: MLPs cross; Attention stalls

| Model & Equivalent Steps | Frozen Modules | Visual Conflict Update (`n=207`) | All Conflict Tasks (`n=623`) | Mid-CoT Image Swap | 5-Bench Static Avg (native / forced) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Starting SFT* | — | *15.0%* | — | *21.6%* | *69.1 / 69.8%* |
| `Ours-MLP-Only-CF` @ 500 | All 36 Attn layers (0.0 diff) | 26.1% | 59.6% | 23.2% | 69.0 / 69.3% |
| `Ours-MLP-Only-CF` @ 750 | All 36 Attn layers (0.0 diff) | **68.6%** | **74.6%** | **32.1%** | — |
| **`Ours-MLP-Only-CF` @ 1,000** | **All 36 Attn layers (0.0 diff)** | **71.0%** | **75.4%** | **31.4%** | **68.2 / 68.3%** |
| `Ours-Attn-Only-CF` @ 500 | All 36 MLP layers (0.0 diff) | 20.8% | 56.2% | 22.4% | 69.6 / 70.1% |
| `Ours-Attn-Only-CF` @ 750 | All 36 MLP layers (0.0 diff) | 26.1% | 58.6% | 26.1% | — |
| `Ours-Attn-Only-CF` @ 1,000 | All 36 MLP layers (0.0 diff) | 27.5% | 59.9% | 24.7% | — |
| *Ref: `Ours-Full-CF` @ 1,000* | *ViT only* | *74.9%* | — | *43.8%* | *65.1 / 65.5%* |

Once the learning-rate integral catches up, the split is stark:
- **MLPs alone cross the phase transition.** With all 216 attention tensors frozen at exact `0.0` change, `Ours-MLP-Only-CF` jumps from `26.1% → 68.6% (step 750) → 71.0% (step 1,000)` on visual conflict updating—nearly matching full-parameter RL (`74.9%`)—while raising mid-CoT image swap updating to `32.1%`.
- **Attention alone stalls.** Under the exact same 1,000-step budget and learning-rate schedule, `Ours-Attn-Only-CF` remains stuck at `27.5%`—a **`43.5 pp` gap** behind `MLP-Only`.
- **Freezing attention eliminates large-scale static forgetting.** At step 1,000, `Ours-MLP-Only-CF` holds **`68.2 / 68.3%`** on the five-benchmark static suite—**`+3.1 pp` higher than full-parameter `Ours-Full-CF-1000`** (`65.1%`), and higher than every decoding-attention reward baseline (`Remember-R1` 67.4%, `Reflection-V` 67.5%, `VGPO` 67.6%) as well as 500-step `Full-CF` (`67.7%`).

### Practical operating points
Depending on your deployment priority, three clean recipes sit on the Pareto frontier:

1. **Best overall balance (phase transition + minimal static forgetting) → `Ours-MLP-Only-CF` (1,000 steps)**
   Freezing the ViT and all 36 attention layers delivers `71.0%` visual conflict self-correction while keeping 5-bench static accuracy at `68.2%` (`+3.1 pp` over full-parameter 1k RL). At 500 steps, it also achieves the highest **HallusionBench** score in the study (`72.9%`).
2. **Maximum long-chain image-swap rate & lowest `C→W` flips → `Ours-Full-CF`**
   Updating the full LLM pushes Mid-CoT Image Swap all the way to `43.8%` (beating public `OneThinker-RL`) and cuts open-perception `C→W` flips to `51` (`71` at 500 steps), at the cost of ~3 pp static drift at 1,000 steps.
3. **Tightest VRAM budget & highest static average → `Ours-All-LoRA-CF` ($r=11$)**
   Training just 0.34% of parameters cuts peak training memory by **~11 GB** (`82.4 → 71.1 GB`) and achieves the highest five-benchmark average overall (**`69.8 / 70.3%`**, leading MathVista at `73.8%` and MMStar at `68.6%`). Among parameter-matched LoRA variants, `MLP-LoRA` still beats `Attn-LoRA` on HallusionBench (`72.0%` vs. `71.0%`).

---

## Takeaways for Multimodal Post-Training

1. **Stop rewarding raw decoding attention.** Attention mass is an easily gamed proxy that degrades internal visual alignment ($r = -0.80$ with open perception). Verifiable counterfactual outcome pairs give stronger visual grounding with zero extra per-step compute.
2. **Treat SFT as setting the coordinate system for RL.** Monotonic SFT locks the model into a bad control subspace that even 1,000 steps of RL cannot cleanly unwind without hurting general benchmarks. Mixing 30% realistic rechecking traces into SFT pays large dividends once RL scales.
3. **Train distributed MLPs—and consider freezing attention at scale.** Early RL (~250 steps) mostly sharpens prefill encoding; genuine decoding-time visual rechecking emerges later through distributed MLPs. Freezing attention during large-scale counterfactual RL still crosses the conflict phase transition (`71.0%` vs. `27.5%` for Attention-Only) while preventing the static-benchmark drift of full-parameter RL (`+3.1 pp`).

---

<details>
<summary><strong>Methodological Notes & Experimental Rigor</strong></summary>

- **Backbones & cross-architecture checks**: Main controlled SFT/RL scaling runs use `Qwen3-VL-8B` with the ViT frozen (`0.0` max abs diff across 327 vision tensors). Mechanism diagnostics and weight-delta / causal-patching checks were replicated across `InternVL3.5-8B`, `OneThinker-8B`, `Vero`, `GLM-4.1V`, `Gemma 4 E4B-it`, and `Qwen3.5-9B`.
- **RL infrastructure**: All controlled GRPO runs use colocated SGLang rollout workers paired with native PyTorch FSDP2 (on-policy sync, BF16 weights, FP32 reductions, DAPO dynamic sampling, `kl_beta = 0.001`).
- **Data hygiene & evaluation**: All SFT (16k paired) and RL pools (`25k` general verifiable + `4.5k` counterfactual pairs) were audited against all internal and external evaluation sets via exact SHA256, perceptual dHash ($\le 4$), and question-string matching. External five-benchmark averages (`5,529` full / `5,382` strict zero-overlap subset) show identical rankings. Open-ended judging used a fixed internal judge model with `0` unparseable / unknown verdicts across all runs.

</details>

---

*Paper and code release coming soon. I am currently exploring **Post-Training / RL research and engineering roles**—if this resonates with what your team is working on, I'd love to chat: [ruihanhansonsu@gmail.com](mailto:ruihanhansonsu@gmail.com).*
