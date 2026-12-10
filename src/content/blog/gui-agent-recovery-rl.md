---
title: "Why Outcome-Only RL Makes GUI Agents Recover Worse (and How to Fix It)"
description: "Training GUI agents with task-completion rewards alone raises accuracy, yet on OSWorld-Noisy it made successful recoveries slower than the base model (2.24 → 3.05 steps). Here is how InStride splices verified recovery demos at zero inference cost and uses a same-context, success-gated recovery bonus with a group std floor."
date: 2026-12-10
tags: [gui-agent, post-training, rl, robustness]
lang: en
---

*Paper coming soon.*

![Conceptual illustration: stepping cleanly past UI disruptions while keeping stride toward the goal](/images/blog/gui-agent-recovery-rl/hero_instride.png)

> **TL;DR**
> - Under environmental disruptions, even strong visual GUI agents lose roughly half their success rate and frequently get stuck in repetitive, ineffective loops.
> - **A surprising finding from our RL baseline:** optimizing task completion alone raises overall success rates, but on OSWorld-Noisy it made successful recoveries **slower** than the base model (**2.24 → 3.05** decisions).
> - **InStride** combines two ideas: (1) reusing clean trajectories to splice verified recovery demonstrations inside live environments at **zero model inference cost**, and (2) adding a **same-context, success-gated recovery bonus** with a standard-deviation floor in group-relative RL.
> - On `Qwen3.5-9B`, this lifts BreakingWeb intervention success from **15.06% → 25.30%** and OSWorld-Noisy from **20.87% → 32.28%**, cuts recovery steps by **33–35%** compared to outcome-only RL, and improves clean task performance at the same time.

---

## 1. The Failure Mode That Success Rate Hides

Consider a real episode from our BreakingWeb evaluation. We asked `Qwen3.5-9B` to open an unread message from *Alpine Lodge Retreat*. The page had a single disruption: a decoy message with the exact same subject from a similarly named property.

The agent found and opened the right message. Then it clicked the message again, opened the distractor instead, and kept interacting until its 40-step budget ran out. The final state satisfied the task criterion, yet the agent never stopped once the requested message was open.

That single trace captures what breaks when visual GUI agents meet real-world interface noise. On **BreakingWeb**, which injects controlled disruptions while leaving the user's goal and success criteria untouched, task success drops sharply across both open and API models:

- `Qwen3.5-9B`: **36.48%** (clean) → **15.06%** (perturbed)
- `Gemini 3.8 Flash`: **66.67%** (clean) → **36.14%** (perturbed)

Looking only at final success rates conceals *how* the policy breaks down at the moment a disruption hits. On **GUI-Robust**, we evaluated agent predictions at the first annotated anomaly (restricted to `click` and `wait` reference actions), separating *action type agreement* from *full action agreement* (exact target location and content):

| Model | Action Type Agreement | Full Action Agreement |
| :--- | :---: | :---: |
| `Qwen3.5-9B` | 70.65% | 46.74% |
| `GUI-Owl-1.5-8B-Think` | 80.43% | 38.04% |

Models usually recognize the *category* of response—they know a click or a wait is needed—but they miss the right control or lose track of the original workflow.

This reframes the problem. Handling GUI disruptions is not just about surviving a pop-up. It is about **keeping stride**: clearing an obstruction cleanly, ignoring background changes that do not interfere, and resuming the original plan without burning the step budget.

---

## 2. Data Without Model Sampling: Treating the Environment as a Trajectory Editor

If you want to initialize a GUI agent for disrupted environments with SFT, the standard recipe is to run a strong teacher model (or tree search) inside noisy environments and filter for successes. That works, but it is expensive, low-yield, and inherits whatever recovery habits the teacher happens to have.

There is a simpler observation: **environmental disruptions do not change the task goal; they only interrupt local execution.** We already have clean, successful trajectories $\tau^c$. We do not need a model to rediscover how to solve the task from scratch.

InStride reuses existing disruption-free trajectories by replaying them inside live web and desktop environments:

```text
Clean trajectory τ_c:   [ prefix actions ] ──────────────────────────► [ suffix actions ] ─► DONE
                                │                                              ▲
                                ▼ (inject disruption ξ)                        │ (resume & relocate)
Live replay τ̃:         [ prefix actions ] ─► [ scripted recovery κ_ξ ] ───────┘ ─► DONE ─► V_q(τ̃) = 1?
```

For each candidate triple $(q, \tau^c, \xi)$:
1. Replay the prefix of $\tau^c$ in the real environment and inject disruption $\xi$ (blocking pop-ups, dropped clicks, stale responses, decoy records, loading delays, window/focus changes, etc.).
2. Execute a rule-based recovery policy $\kappa_\xi$ that inspects the current interface and performs the standard response, paired with a brief rationale grounded only in visible UI cues (the disruption configuration $\xi$ is never provided to the agent).
3. Resume the remaining actions of $\tau^c$ in order, relocating targets when the layout changes.
4. Keep the resulting demonstration $\tilde{\tau}$ only if the disruption actually triggered, all original actions executed in order with complete screenshot records, the episode ended with `DONE` within the step limit, and the original task evaluator returned a full score ($V_q(\tilde{\tau}) = 1$).

Because every step runs in the live environment, every screenshot is a real observation—no offline image pasting—and the entire pipeline incurs **zero model inference cost**.

### Teaching restraint matters as much as teaching recovery

One design detail paid off immediately: we deliberately included non-interfering disruptions alongside blocking ones. In the LibreOffice Writer example below (*"Replace 'Monday' with 'Wednesday' and save"*), the same clean trajectory is disrupted right before saving—once by a blocking dialog (1 extra click) and once by a background mail notification (0 extra clicks):

![Two demonstrations from one Writer trajectory: blocking dialog vs. mail notification](/images/blog/gui-agent-recovery-rl/fig3_writer_demos.png)
*Figure 1. Reusing one successful Writer trajectory under two disruptions: dismiss a blocking dialog before saving (1 extra click), or ignore a non-interfering mail notification and save directly (0 extra clicks).*

If you only train on blocking pop-ups, the agent becomes overly reactive and wastes steps chasing harmless UI changes. Pairing both cases teaches the policy *when not to act*.

---

## 3. Why Outcome-Only RL Makes Recovery Slower—and Four Reward Design Choices

SFT gives the agent a solid starting policy, but imitation only covers scripted recovery paths. To handle unseen disruptions and messier on-policy states, we run online RL (a decision-level adaptation of GSPO) in perturbed web and desktop environments.

The natural starting point is outcome-only RL: score each rollout with the task evaluator $r_{\text{task}}(\tau) \in [0, 1]$ and let policy optimization figure out the rest.

When we ran that baseline for 50 policy updates, task success did climb (**+3.61 points** on BreakingWeb intervention and **+6.69 points** on OSWorld-Noisy over SFT). **Yet recovery efficiency moved in the wrong direction:** on OSWorld-Noisy, mean decisions to recover *increased* from **2.24** (base model) to **3.05**. Outcome-only RL rewarded persistence, not cleanliness—the policy learned to stumble past disruptions by trying more actions.

Fixing this sounds simple until you try to write down an efficiency reward that resists reward hacking and plays nicely with group-relative advantage normalization. Four design choices did all the real work.

### 1. Measure *local* recovery cost, not total trajectory length
Global trajectory-length penalties are too blunt for GUI tasks. Tasks vary widely in intrinsic length, and penalizing total steps can discourage necessary verification on hard workflows. Instead, we count $N_\theta$: the number of decisions strictly from **disruption injection** to the **first confirmed recovery** of the task interface. Steps spent continuing the original task afterward are untouched.

### 2. Anchor against a *same-context* reference budget ($N_{\text{ref}}$)
A fixed step threshold fails for the same reason. Closing a modal takes 1 click; navigating past name decoys in a patient portal might legitimately take 3 decisions.

To set a fair per-instance budget, we reset the environment with the same task and random seed, **replay the policy's own actions up to the moment of disruption**, reproduce the exact same disruption in that matched interface state, and run the scripted recovery rule to measure its decision count $N_{\text{ref}}$:

![Same-context recovery bonus for two successful web rollouts](/images/blog/gui-agent-recovery-rl/fig4_recovery_bonus.png)
*Figure 2. Both rollouts complete the task under the same name decoys. Agent A matches the three-step same-context reference ($N_{\text{ref}}=3$) and earns the 0.2 recovery bonus; Agent B takes two extra actions and receives only the base task reward.*

Because the reference replay starts from the policy's own pre-disruption state, $N_{\text{ref}}$ is guaranteed to be a feasible, apples-to-apples budget for that exact screen.

### 3. Gate the bonus on task completion and award it at most once
Putting this together, the trajectory reward is:

$$
R(\tau) = r_{\text{task}}(\tau) + \lambda \, \mathbf{1}\big[r_{\text{task}}(\tau) = 1\big] \cdot I_{\text{valid}}(\tau) \, \mathbf{1}\big[0 < N_\theta \le N_{\text{ref}}\big]
$$

where $I_{\text{valid}}(\tau)$ verifies that the disruption was actually exposed, recovery was determinable, and the reference replay matched. Two guardrails close off the obvious reward-hacking paths:
- **Success-gating ($\mathbf{1}[r_{\text{task}}(\tau)=1]$):** the agent cannot farm recovery bonuses by quickly dismissing pop-ups and giving up on the task.
- **One-time assignment:** the bonus is granted at most once per trajectory, so there is no incentive to repeatedly trigger recoverable states.

### 4. Put a floor on the group standard deviation ($\sigma_{\min}$)
This is a subtle detail in group-relative RL (GRPO / GSPO) that is easy to miss until you do the arithmetic. For a group of $G$ rollouts with rewards $R_i$, mean $\bar{R}$, and sample standard deviation $\sigma$, we compute the advantage as:

$$
\hat{A}_i = \frac{R_i - \bar{R}}{\max(\sigma, \sigma_{\min}) + \epsilon}
$$

Why does $\sigma_{\min}$ matter? Try a 4-rollout group with $\lambda = 0.2$:

```text
Group 1 (1 success, 3 failures):           R = [1.0, 0.0, 0.0, 0.0]   σ = 0.50   winner Â = +1.50
Group 2 (all succeed, 1 faster recovery):  R = [1.2, 1.0, 1.0, 1.0]   σ = 0.10   winner Â = +1.50  (without floor!)
Group 2 (with floor σ_min = 0.25):         R = [1.2, 1.0, 1.0, 1.0]   max = 0.25 winner Â = +0.60
```

Without a floor, dividing by the tiny within-group $\sigma = 0.10$ rescales a 0.2 efficiency tie-breaker into the **exact same gradient magnitude as a 0-vs-1 task failure**. Adding $\sigma_{\min}$ caps the post-normalization weight of the recovery bonus, enforcing a clean priority order in gradient space: *finishing the task always dominates; recovering efficiently breaks ties among successful trajectories.*

---

## 4. What Actually Happened: Three Findings Worth Remembering

We trained InStride on `Qwen3.5-9B` (SFT followed by 50 online RL updates) and evaluated across three benchmarks:
- **BreakingWeb**: 159 clean + 166 intervention web episodes (40-decision limit).
- **OSWorld**: 254 clean + 254 noisy desktop episodes with held-out ENVS perturbation templates (40-decision limit).
- **StressWeb-lite**: 70 tasks across 10 scenarios under clean, failed, and perturbed conditions—210 long-horizon episodes (100-decision limit).

Three findings stood out beyond the headline numbers.

### Finding 1: The recovery bonus reverses outcome-only RL's inefficiency—and raises recovery *rate* too

| Model | BreakingWeb Recovery ↑ | BreakingWeb Steps ↓ | OSWorld-Noisy Recovery ↑ | OSWorld-Noisy Steps ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B` (Base) | 35.62% | 6.96 | 88.81% | 2.24 |
| `Fara-1.5-9B` | 15.15% | 3.80 | 79.17% | 2.61 |
| `ScaleCUA-qwen3.5-osworld` | 29.51% | 5.28 | 78.31% | 3.07 |
| `InStride w/o recovery bonus` | 44.93% | 4.61 | 91.63% | 3.05 |
| **`InStride` (Full)** | **54.17%** | **3.10** | **94.86%** | **1.97** |

Compared to outcome-only RL, InStride reduces mean successful recovery decisions by **32.8%** on BreakingWeb (`4.61 → 3.10`) and **35.4%** on OSWorld-Noisy (`3.05 → 1.97`), while lifting recovery rates to **54.17%** and **94.86%**.

In concrete failure cases, the difference in behavior is immediately visible:

![Amazon false-success recovery: ScaleCUA takes 14 decisions vs. InStride takes 2 decisions](/images/blog/gui-agent-recovery-rl/fig6_amazon_recovery.png)
*Figure 3. Amazon false-success recovery. After a reported submission leaves the target review absent, ScaleCUA spends 14 decisions checking the list and refilling the form, while InStride resubmits directly in 2 decisions.*

We saw the same pattern on a Gmail task with stale empty search results: `Fara-1.5-9B` spent **10 recovery decisions** rewriting its query and bouncing back to the inbox, whereas InStride simply repeated the search directly.

### Finding 2: Training for disruptions *improves* clean tasks too

A common concern with robustness-oriented post-training is that specializing on noisy environments might degrade clean performance. Our stage-by-stage ablation showed the opposite—every component improved *all five* evaluation settings monotonically:

| Training Stage | BreakingWeb Clean | BreakingWeb Interv. | OSWorld Clean | OSWorld Noisy | StressWeb-lite |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-9B` | 36.48 | 15.06 | 17.72 | 20.87 | 7.62 |
| + Clean SFT | 43.40 | 18.07 | 28.35 | 22.44 | 9.05 |
| + Noisy SFT | 45.28 | 20.48 | 29.92 | 24.41 | 10.48 |
| + Task-reward RL | 48.43 | 24.10 | 32.68 | 31.10 | 11.43 |
| **+ Recovery Bonus (InStride)** | **50.94** | **25.30** | **33.46** | **32.28** | **13.33** |

Why would recovery training help clean OSWorld (`17.72% → 33.46%`) and clean BreakingWeb (`36.48% → 50.94%`)? In practice, real GUI environments are never completely sterile—even "clean" episodes have unexpected layouts, slow loads, and minor state quirks. Learning to check whether an action actually took effect and avoiding unproductive loops is a general multi-step execution skill, not a pop-up-specific trick.

### Finding 3: Generalization to unseen templates and longer horizons

Two checks indicate that the policy is not just memorizing our training rules:
1. **Held-out desktop perturbations:** OSWorld-Noisy evaluates on perturbation templates from ENVS that never appeared in training, yet InStride still reached a **94.86%** recovery rate (+6.05 points over base).
2. **Independent long-horizon benchmark:** On StressWeb-lite (100-step budget), our 9B model rose from **7.62% → 13.33%**, outperforming all open-weight models of comparable size (`GUI-Owl-1.5-8B-Think` at 12.86%, `UI-TARS-1.5-7B` at 10.48%, `MAI-UI-8B` at 8.10%, `ScaleCUA` and `Fara-1.5-9B` at 5.71%) and approaching much larger API models (`Gemini 3.8 Flash` and `DeepSeek V4.1 Flash 1017`, both at **13.81%**).

---

## 5. Limitations and What I Would Explore Next

InStride solves one specific slice of GUI agent reliability cleanly, and it leaves three bigger questions open:

1. **Moving beyond deterministic replay for $N_{\text{ref}}$.** Computing a same-context reference budget relies on resetting the environment with the same seed and replaying the policy's prefix. That works well in containerized web and desktop sandboxes, but it will not transfer directly to live, non-deterministic external services. A natural next step is replacing exact replay with a lightweight learned estimator—or comparing recovery step counts across sibling rollouts in the same RL group when they encounter equivalent disruptions.
2. **Sharper credit assignment inside the trajectory.** Although our reward isolates the *local* recovery cost $N_\theta$, the resulting advantage $\hat{A}_i$ is still assigned uniformly to every decision in the trajectory, including steps before the disruption occurred. Keeping the task-reward advantage trajectory-wide while restricting the recovery-bonus advantage to the recovery window itself is a clean way to reduce gradient variance on longer horizons.
3. **Unifying environmental disruptions with policy-induced errors.** InStride focuses on external interruptions that leave the user's goal intact. In longer workflows, agents also make *irreversible* mistakes of their own—overwriting a cell, deleting the wrong item, or submitting an incomplete form. Bringing external disruption handling and self-correction/rollback under the same training loop is where I expect the next real jump in GUI agent reliability to come from.

---

## Takeaways for Agentic RL Practitioners

If you are post-training multi-turn agents with RL, three lessons from this project transfer directly beyond GUI pop-ups:

1. **Outcome-only RL optimizes persistence, not efficiency.** On OSWorld-Noisy, adding task-reward RL raised success rates but *increased* recovery steps from 2.24 to 3.05. If intermediate behavior matters in your domain, inspect process metrics early—final accuracy will happily hide sloppy recovery loops.
2. **Watch how group normalization amplifies auxiliary rewards.** In GRPO/GSPO, whenever all rollouts in a group tie on the primary outcome, dividing by a tiny group $\sigma$ blows up a small shaping bonus into a full-scale policy gradient. A simple $\sigma_{\min}$ floor is an easy, principled way to keep the primary objective dominant.
3. **Reuse clean trajectories before spending compute on new rollouts.** When a failure mode is local and leaves the task goal intact, replaying existing successful trajectories through a live perturbed environment gives you real observations and end-to-end verification at zero model inference cost—just remember to include "do nothing" negatives so the policy learns restraint.
