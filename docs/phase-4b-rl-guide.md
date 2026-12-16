# Phase 4B (Post-DAgger): RL Guide for `BcPolicyV2`

Created: 2026-12-16  
Related docs: [`bc-policy-v2-plan.md`](bc-policy-v2-plan.md) · [`dagger-v2-plan.md`](dagger-v2-plan.md)  
Target code: `angband-traning/java/src/angband/training/bc/BcPolicyV2.java`

This document explains—in beginner/intermediate terms—what Phase 4B in `bc-policy-v2-plan.md` means:

> **Phase 4B (Post-DAgger):** Outcome-weighted self-play (AWR/ReST) or online PPO with KL-to-BC on top of `BcPolicyV2.core()`'s 768-dim LSTM.

---

## 1. Why Phase 4B Exists (Moving Beyond Imitation)

Each phase solves a different problem:

1. **Behavior Cloning (BC — Phases 2–3):**  
   `BcPolicyV2` learns strictly by copying recorded Borg decisions (`data/20261119-213357/`).  
   - *Limitation:* BC only learns *"what the Borg pressed,"* not *"what keeps the character alive or dives deeper."* If the student drifts into an unfamiliar state (low HP, poisoned, starving), it can panic or loop because the Borg rarely visited that exact mistake.

2. **Phase 4A: Borg-Oracle DAgger (`dagger-v2-plan.md`):**  
   The model plays live games and asks the built-in Borg oracle what *it* would press in the exact states the student actually visits.  
   - *What it fixes:* Covariate shift (recovery from student-caused dangerous states and low-temperature loops).  
   - *Remaining ceiling:* Even perfect imitation can **at best** match the Borg (~17.65 mean max depth in offline traces). It still copies the Borg's tactical quirks, suboptimal caster decisions, and occasional blunders.

3. **Phase 4B: Reinforcement Learning (RL):**  
   Instead of asking *"What would the Borg do?"*, the agent plays full games and asks *"Did this choice lead to surviving longer, gaining levels, and reaching deeper dungeon floors?"* This allows the policy to **surpass** the Borg.

---

## 2. What "`BcPolicyV2.core()`'s 768-dim LSTM" Means

In `BcPolicyV2.java`, the network is cleanly split into two stages:

- **`core()` — Perception & Memory ("the brain"):**  
  Reads the Row-0 message line (`msgNet`), Rows 1–22 map/body (`mapNet`), 21×21 local tactical crop (`cropNet`), deduplicated inventory/equipment/monster/spell panels (`fullRowNet`, `spellRowNet`, attention heads), and character stats (`statsNet`), fuses them, and feeds them into a **1-layer 768-dimensional LSTM** (`HIDDEN = 768`).  
  Its primary output is `context [N, 768]` (alongside updated LSTM states `h`, `c` and entity memory `mem [N, 96, 64]`). That 768-number vector is the agent's compressed summary of *"everything visible right now plus my memory of recent turns."*

- **`decode()` — Key Sequence Generator ("the hands"):**  
  Takes that 768-dim `context` vector (plus `mem` via 4-head cross-attention) and autoregressively predicts keystroke sequences like `*p3335m`, `m1a`, or `qa` over `ActionCodec.VOCAB` (509 tokens).

### Why attach Phase 4B on top of `core()`?
Training RL from scratch in Angband is impractical—random key presses almost never survive past town or earn meaningful rewards. Reusing the BC + DAgger `BcPolicyV2` weights means:
- `core()` **already understands** ASCII dungeon layouts, monster threats, status flags (`Poisoned`, `Blind`, `Confused`), inventory items, and spells.
- As planned in `bc-policy-v2-plan.md`, we attach a **scalar value head** (a small linear/MLP head, e.g. `768 → 1` or `768 → 256 → 1`) on top of `core()`'s 768-dim LSTM output to predict a single number $V(s)$: *"How good is my situation right now (expected future return)?"*

---

## 3. Option 1: Outcome-Weighted Self-Play (AWR / ReST)

**Core intuition:**  
Let the policy play thousands of games on its own (**self-play** = autonomous live rollouts against Angband, with no Borg oracle). Then re-train it using the same Behavior Cloning cross-entropy loss—**except give high weight to decisions that led to good outcomes, and near-zero weight to decisions that led to bad outcomes.**

### How AWR (Advantage-Weighted Regression) works
1. **Collect self-play games:** Run `BcPolicyV2` in parallel Angband games and record `(observation, keys_pressed, reward)` at each decision.
2. **Compute returns $R_t$:** Sum future discounted rewards from turn $t$ onward (e.g., reaching new depths, gaining XP/levels, surviving; negative reward on death).
3. **Measure Advantage $A_t$ using the Value Head:**  
   Compare the actual outcome $R_t$ against what the scalar value head on top of `core()` predicted:
   $$A_t = R_t - V(s_t)$$
   - $A_t > 0$: things went **better** than expected after this move.
   - $A_t < 0$: things went **worse** than expected.
4. **Weighted cross-entropy update:**  
   Assign each decision an exponential weight (clipped so extreme values don't destabilize training):
   $$w_t = \min\!\left(w_{\max},\; \exp\!\left(\frac{A_t}{\beta}\right)\right)$$
   Then train `BcPolicyV2` with standard `BcTrain`-style cross-entropy loss multiplied by $w_t$. Good moves get amplified; bad moves are effectively ignored.

### How ReST (Reinforced Self-Training) works
ReST follows a closely related iterative **Grow → Improve** loop:
1. **Grow:** Generate a batch of self-play trajectories with the current policy.
2. **Improve:** Filter or weight those trajectories by game outcome (e.g. keeping/upweighting deeper runs or positive-advantage steps and discarding blunders), fine-tune the policy on them with supervised loss, and repeat.

### Why AWR / ReST fits `BcPolicyV2` well as a first RL step
- **Reuses existing infrastructure:** `BcTrain` already trains `decode()` over `(observation, key_sequence)` pairs with weighted cross-entropy. AWR/ReST only swaps in outcome-derived per-step weights $w_t$ (plus training the value head).
- **High stability:** Because it only imitates successful actions the policy itself produced, it rarely breaks Angband command syntax or suffers sudden policy collapse.

---

## 4. Option 2: Online PPO with KL-to-BC

**Core intuition:**  
Instead of passively re-weighting recorded self-play runs, **PPO (Proximal Policy Optimization)** actively pushes action probabilities *up* for good moves and *down* for bad moves in tight online batches—while using a **KL-to-BC tether** so the agent doesn't forget basic Angband skills.

### How Online PPO works
1. **Rollout collection:** Run parallel Angband games (`AngbandEnv`), storing states, chosen key sequences, rewards, value estimates $V(s_t)$, and the exact log-probability $\log \pi_{\text{old}}(a_t \mid s_t)$ the policy assigned to the chosen key sequence.
2. **Advantage estimation:** Use the scalar value head $V(s_t)$ on top of `core()`'s 768-dim LSTM output to compute advantages $\hat{A}_t$ (typically via GAE — Generalized Advantage Estimation).
3. **Clipped policy update:**
   - Increase probability of key sequences with $\hat{A}_t > 0$.
   - **Actively decrease** probability of key sequences with $\hat{A}_t < 0$ (unlike AWR, which mostly ignores bad actions).
   - Clip the probability ratio $\frac{\pi_{\text{new}}(a_t \mid s_t)}{\pi_{\text{old}}(a_t \mid s_t)}$ inside $[1 - \epsilon, 1 + \epsilon]$ so a single noisy batch cannot wreck the network weights.
4. **Critic update:** Simultaneously train the scalar value head $V(s_t)$ with MSE loss against actual returns so its baseline stays calibrated as the policy improves.

### What "with KL-to-BC" means (and why it is critical)
- **KL divergence** ($\text{KL}(\pi_{\text{new}} \,\|\, \pi_{\text{BC}})$) measures how far the RL policy's token/action distribution has drifted from a **frozen reference copy** of the pre-trained BC/DAgger policy ($\pi_{\text{BC}}$).
- We penalize drift by adding $\lambda_{\text{KL}} \cdot \text{KL}(\pi_{\text{new}} \,\|\, \pi_{\text{BC}})$ to the loss (or subtracting a per-step KL penalty from the reward).
- **Why Angband needs it:** `BcPolicyV2.decode()` outputs multi-key commands (`*p3335m`, `m1a`, `q<item>`) across `ActionCodec.VOCAB = 509`. Without a KL anchor, pure PPO can **catastrophically forget** rare but vital mechanics (town shopping, reading scrolls, casting utility spells, menu navigation) while chasing short-term reward exploits. KL-to-BC acts like a rubber band: *"Optimize tactics and survival, but don't forget how to speak Angband."*

---

## 5. Side-by-Side Summary (`AWR/ReST → PPO`)

`bc-policy-v2-plan.md` orders them as **AWR/ReST → Online PPO with KL-to-BC** for practical engineering reasons:

| Dimension | Outcome-Weighted Self-Play (AWR / ReST) | Online PPO with KL-to-BC |
|---|---|---|
| **Learning mechanism** | Re-weights/filters self-play trajectories by outcome, then runs weighted BC loss | Actively increases prob of good moves & decreases prob of bad moves |
| **Complexity in Java/DJL** | **Lower:** Close to `BcTrain` + `DaggerCollect` | **Higher:** Needs rollout buffer, multi-token sequence log-probs in `decode()`, GAE, reward shaping, and KL tuning |
| **Stability** | **Very high:** Hard to corrupt multi-key command grammar | **Moderate:** Sensitive to reward scaling, clipping, and $\lambda_{\text{KL}}$ |
| **Performance ceiling** | Good step beyond Borg, conservative updates | Highest ceiling for discovering tactics better than Borg |
| **Use of `core()` 768-dim LSTM** | Shared backbone + scalar value head $V(s)$ for $A_t = R_t - V(s_t)$ | Shared actor-critic backbone + scalar value head $V(s)$ for GAE & critic loss |

---

## 6. Practical Prerequisites Before Starting Phase 4B

1. **Solid Phase 4A baseline:** Confirm `dagger-v2-plan.md` criteria are met (temperature collapse at `t=0.5 / 0.8` fixed, strong early-caster survival, no catastrophic forgetting on Borg `val`).
2. **Reward design (`AngbandEnv` / rollout logger):** Define clean, hard-to-exploit signals (e.g. first-time depth milestones `max_depth` rather than repeatable stair-scumming, `max_exp` / `clvl`, and death penalty).
3. **Value head architecture:** Attach a lightweight scalar head onto `BcPolicyV2.core()`'s `[N, 768]` output (and decide whether gradients from the value head update `core()` or start frozen/low-LR to protect visual representations).
4. **Sequence log-probs (for PPO):** Sum token log-probabilities across the key sequence generated by `decode()` up to `EOS`, masking padding tokens consistently with `BcTrain`.
