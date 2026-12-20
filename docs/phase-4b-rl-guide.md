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
2. **Reward & outcome design (`AngbandEnv` / rollout logger):** Use readiness-scaled consolidated depth, monotonic high-water-mark milestones, and potential-based build shaping rather than raw `max_depth` (detailed in Sections 7–9 below).
3. **Level-feeling observability (`StatusParser.java`):** ~~Parse `LF:<danger>-<stuff>` from Row 23 into `stats`~~ *(Done: `StatusParser` + `ObservationEncoder.StepState` floor-carry, `STATS: 35 → 38`, with automatic zero-padded widening for legacy `stats=35` checkpoints in `BcPolicyV2.loadParameters`; see Section 8.2).*
4. **C-side ground-truth telemetry (`main-headless.c`):** Add a non-breaking `telemetry` query for unique kills and combined `player->state` resistances/flags/speed/blows (Section 9).
5. **Value head architecture:** Attach a lightweight scalar head onto `BcPolicyV2.core()`'s `[N, 768]` output (and decide whether gradients from the value head update `core()` or start frozen/low-LR to protect visual representations).
6. **Sequence log-probs (for PPO):** Sum token log-probabilities across the key sequence generated by `decode()` up to `EOS`, masking padding tokens consistently with `BcTrain`.

---

## 7. Outcome-Weighted Self-Play Criteria & Reward Design

### 7.1 Why Raw `max_depth` Fails (and Hard Gates Stall)
- **The Kamikaze Stair-Diver Trap:** Weighting self-play games purely by `max_depth` gives a higher score to a `clvl 2` character that sprints down `>` five times and dies immediately on `L6` than to a careful character that clears `L1–L4`, equips Free Action + See Invisible, stocks Word of Recall + Cure Critical Wounds, kills early uniques, and reaches `L5` ready to survive.
- **The Rigid-Cliff Trap:** Hard boolean gates like `borg-prepared.c` (e.g. forbidding Mages from `L3` until `clvl 11` and `60 HP`) trap early policies in endless `L0–L2` yo-yo loops.
- **Design Goal:** Combine **permanent progression** with a **smooth, continuous Readiness Multiplier** $\rho(s, d) \in [0.2, 1.0]$ while ensuring no reversible action can be farmed in a loop.

### 7.2 The 7 Angband Progression & Readiness Pillars

1. **Vitality, Level & Offensive Throughput (`clvl`, `MHP`, `AC`, `MSP`, DPS/blows):**
   - Character growth: `max_clvl` and `log2(1 + max_exp)` (using peak values so temporary XP drain does not corrupt credit assignment).
   - One-shot HP/AC buffer: smooth breakpoints (~30 HP for `L2–4`, ~80–120 HP for `L10–15`, ~250–300 HP for `L25–35`, ~500+ HP for `L45–55`, ~800+ HP endgame).
   - Offensive throughput: actual melee blows/round × damage (penalizing overweight weapons at low STR), bow multiplier + matching ammo, or learned low-fail attack spells.
2. **Tiered Resistances & Status Locks (depth-dependent urgency):**
   - **`L10–L20` ("Insta-death locks" — urgent *before* elemental resists):** `FREE_ACT` (prevents 100-to-0 paralysis kills from Homunculi, Carrion Crawlers, Gelatinous Cubes) and `SEE_INVIS`, followed closely by `PROT_CONF` and `PROT_BLIND` (confusion/blindness disables scroll reading and spellcasting).
   - **`L20–L35` (Basic 4 Elements):** `rFire`, `rAcid`, `rCold`, `rElec` (`rFire`/`rAcid` weighted slightly higher early since they also protect scrolls/staves/armor from destruction).
   - **`L35–L55` (`rPois` + High Resists & Detection):** `rPois` (mandatory by `L35–40` against 500–800 dmg poison breaths from Drolems / Ancient Green Dragons), `HOLD_LIFE`, `TELEPATHY` (`ESP`), `rChaos`, `rDisen` (protects gear enchantments), `rNether`, `rNexus`, `rShard`, `rSound`, plus stat sustains (`SUST_CON`, `SUST_STR`, `SUST_DEX`, spell stat).
3. **Unique Monsters Killed (weighted by each unique's native `r_info.level`):**
   - Dead uniques (`r_ptr->max_num == 0`) permanently remove apex threats from future floors, drop high-tier ego/artifact gear, and serve as an **un-fakeable combat competence certificate** (a suicide-diver can step on `L15` stairs by luck, but cannot kill an `L15` unique without real combat power).
4. **Speed (`SPEED` — the #1 survival multiplier past `L30`):**
   - `+3` to `+5` speed (or reliable Haste / Speed consumables) by `L30–40`, scaling to `+10` to `+20+` permanent speed by `L45–65+` to prevent monster double-move insta-kills.
5. **Escape, Recall & Logistics ("Two-way ticket" readiness):**
   - **Word of Recall (`>= 1`, ideally `>= 2` from `L5+`):** Diving past `L6` without Recall forces a lethal food/fuel-draining walk back up.
   - **Non-spell escapes:** Phase Door (`L1+`) → Teleportation scrolls/staves (`L10+`, works with 0 MP or fear) → Teleport Level / Banishment (`L35+`).
   - **Healing tier:** CLW (`L1–9`) → CSW/CCW (`L10–35`, cures cuts/confusion/blindness) → `!Healing` / `*Healing*` / `!Life` / Rod of Healing (`L45+`).
   - **Light & Food:** Light radius `>= 2` or `NO_FUEL` permanent light by `L10+` (except Necromancer); safe food buffer or `Satisfy Hunger` / `SLOW_DIGEST`.
6. **Dungeon Spellbooks & Utility Spells (casters/hybrids):**
   - Acquiring dungeon-only class books (books 3–5) and learning key survival/detection/healing/haste/portal spells.
7. **Rune & Flavor Identification (`{??}` discovery in Angband 4.2):**
   - Identifying equipment runes and consumable flavors so gear scoring and emergency item selection operate on known properties.

### 7.3 Anti-Farming Mathematical Structure: High-Water Marks vs. Potential Shaping

Never pay positive cumulative reward for reversible state transitions (e.g. toggling a resist ring on/off, buying/selling loops, or stair-bouncing):

| Signal Category | Tracked Quantities | Safe Formulation (Zero Loop Gain) |
|---|---|---|
| **Consolidated Depth** | Newly reached & consolidated dungeon depth $d$ | **25% on first arrival + 75% on consolidation** (surviving $\ge 50$ game turns or earning XP at depth $\ge d$, or recalling out alive), multiplied by smooth readiness $\rho(s, d) \in [0.2, 1.0]$. |
| **Irreversible / Peak Milestones** | `max_clvl`, `log2(1 + max_exp)`, **Uniques killed** ($\sum_u w(d_u)$), Spells learned, Runes/flavors ID'd | **High-Water-Mark Delta ($\Delta \text{HWM}_t \ge 0$):** Paid **at most once per game** whenever the personal best increases. |
| **Reversible Build State** | Equipped locks/resists (`FA`, `SInv`, `rConf`, `rBlind`, `Basic4`, `rPois`, high resists), `SPEED`, `MHP`/`AC`, Recall/Escape/Heal reserves | **Potential-Based Shaping ($r_t^{\text{shape}} = \gamma \Phi(s_{t+1}) - \Phi(s_t)$):** Equipping an `rFire` ring yields $+\Phi$; unequipping yields $-\Phi$. Any cycle sums to $\le 0$. |
| **Penalties** | Death, turnless/frozen steps (`turn == prev_turn`), extreme L1 stalling | Terminal death penalty; escalating frozen-step penalty; mild turn discounting ($\gamma \approx 0.997$). |

### 7.4 Concrete Composite Score Sketch

Calibrated so an early `L1` death scores `~ -2..0`, a solid `L15` midgame run scores `~ +25..35`, and a prepared `L50` run scores `~ +120+`:

- **Consolidated Depth ($\Delta \text{HWM}$):** `+ (0.8 + 0.04 * d) * readiness(s, d)` per newly consolidated floor $d$ (25% arrival / 75% consolidated).
- **Unique Kills ($\Delta \text{HWM}$):** `+ (0.5 + 0.12 * unique_base_depth)` per unique killed (e.g. Fang `L1` = `+0.62`, Wormtongue `L8` = `+1.46`, Azog `L23` = `+3.26`).
- **Character Growth ($\Delta \text{HWM}$):** `+ 0.35 * Δmax_clvl + 0.25 * Δlog2(1 + max_exp) + 0.15 * Δspells_learned + 0.05 * Δrunes_known`.
- **Build Potential $\Phi(s)$ (via $\gamma \Phi(s_{t+1}) - \Phi(s_t)$):**
  - Locks: `+1.2 FREE_ACT`, `+0.8 SEE_INVIS`, `+1.0 PROT_CONF`, `+0.8 PROT_BLIND`, `+0.6 HOLD_LIFE`, `+1.2 TELEPATHY`.
  - Resists: `+0.7` each for `rFire`, `rAcid`, `rCold`, `rElec` (`+0.5` bonus when all 4 covered); `+1.5 rPois`; `+0.5` each for `rChaos`, `rDisen`, `rNether`, `rNexus`, `rShard`, `rSound`.
  - Speed: `+0.4 * clamp(perm_speed, 0, 10) + 0.2 * clamp(perm_speed - 10, 0, 10)`.
  - Logistics (gated on having basic light & non-starving food): `+0.6 * min(recalls, 2) + 0.3 * min(tele_escapes, 5) + 0.3 * min(ccw_or_better, 6)`.
- **Penalties:**
  - Death: `- (2.0 + 0.15 * max_clvl)`.
  - Turnless / frozen step (`turn == prev_turn`): `-0.02 * min(frozen_streak, 10)`.

---

## 8. Fatal-Floor Separation & Level Feelings ("Omens of Death")

Generated Angband floors at the *exact same depth* vary wildly in lethality—from quiet normal rooms (`LF:2`) to out-of-depth vaults, monster pits, and deadly uniques (`"Omens of death haunt this place"` / `LF:8–9`).

### 8.1 Should We Separate Steps on the Fatal Floor Visit From Earlier Survived Visits?

**Yes—segmenting by *floor visit* (rather than a fixed 50-step `DeathTailFilter` or whole-game score) is a major improvement, with one crucial rule for high-danger feelings:**

1. **Why floor-visit segmentation beats a fixed 50-step tail:**
   - Almost every non-winning Angband game ends in death. On a hard floor (vault, pit, or out-of-depth unique), the actual strategic mistake—cracking open a vault, waking a pit, or staying to explore after receiving `"omens of death"`—often happens **100–400 decisions before HP hits 0**, well outside `DeathTailFilter(50)`.
   - Conversely, all **earlier completed floor visits** (where the character entered depth $d$, fought/looted, and exited alive via stairs or Recall) are **verified survival segments**. Isolating them prevents a bad roll or sudden ambush on `L14` from dragging down 10,000 good buildup decisions on `L1–L13`.
   - *Important:* Segment by **floor visit** (each contiguous stay between level transitions), **not** by `depth == death_depth`, because a character may have visited `L4` safely three times earlier before dying on a newly generated `L4` later.

2. **Avoiding Survivor Bias on `"Omens of Death"` (`LF:7–9`) Floors:**
   - If you simply *delete* (`weight = 0`) every fatal floor visit in ReST/BC, consider what happens on `LF:8–9` ("omens of death") floors:
     - Games that stayed on `LF:9` and died get deleted.
     - Games that recklessly stayed on `LF:9` and got lucky **remain in the dataset with positive weight**—teaching the agent *to ignore "omens of death"*!
   - **How to handle this properly across ReST, AWR, and PPO:**
     - **In ReST / Filtered Imitation (no negative gradients):**
       1. Keep all **survived floor visits** (weighted by readiness-scaled progress).
       2. Mask/drop the **final fatal floor visit** (`weight = 0`) so fatal commitments are never positively imitated.
       3. **Explicitly upweight "Smart Retreat" visits (`+0.5` to `+1.0` bonus):** When a character enters a high-danger floor (`LF_danger >= 7`, or `LF_danger` far exceeding current readiness $\rho(s, d)$) and **leaves alive** (`<`, Recall, or Teleport Level) within ~150 turns of the feeling appearing, give that visit high positive weight. That directly teaches *"omens of death while under-prepared → leave the floor."*
     - **In Step-Level AWR ($A_t = R_t - V(s_t)$) & Online PPO:**
       - Do **not** drop the fatal floor when training the critic $V(s_t)$ (or PPO's negative-advantage steps)! $V(s_t)$ *needs* to see `LF:9` fatal visits so that the moment `"LF:9-*"` appears on Row 23, $V(s_t)$ drops sharply unless the agent heads for stairs/Recall—making `retreat` have $A_t > 0$ (high AWR weight) and `keep exploring` have $A_t \ll 0$ ($w_t \approx 0$ in AWR, active probability push-down in PPO).
       - Still use floor-visit boundary discounting (e.g. GAE $\lambda = 0.95$ or clamping negative fatal-visit TD errors from leaking backward past the stair-entry boundary into already-completed floors, *unless* the transition into that floor itself violated basic readiness like diving with 0 light/0 food).

### 8.2 Level-Feeling Observability (`StatusParser.java` + `ObservationEncoder.java`) — **Implemented**

In `BcPolicyV2.java`:
- `msgNet` encodes **Row `0`** only (where the prose feeling message flashes for **1 single turn** and disappears).
- `mapNet` encodes **Rows `1..22`** only.
- **Row `23`** (the persistent status bar showing `LF:9-5`, `LF:2-?`, etc. for the rest of the floor) is **never passed to any CNN**—the model sees Row 23 through `StatusParser.java`.

Implemented (`STATS: 35 → 38`, `StatusParser.COUNT: 16 → 19`):
1. `lf_known`: `1.0` once the danger digit in `LF:d-s` is `0..9` (vs `?`), else `0.0`.
2. `lf_danger`: `danger / 9.0f` (`0.0` when unknown; `8/9`–`9/9` = murderous / omens of death).
3. `lf_stuff`: `stuff / 9.0f` for `0..9`, `1.0` for `$` ("item of wondrous power" special feeling), else `0.0`.
4. `ObservationEncoder.StepState` carries the current floor's last-seen `LF:` across momentary dungeon menus/overlays that hide Row 23 and clears it on floor change (`depth != prevDepth`), town (`depth == 0`), or episode reset.
5. `BcPolicyV2.loadParameters()` transparently widens legacy `stats=35` checkpoints (`statsNet` first Linear `59 → 62`) with zero-initialized `lf_*` columns, preserving bit-identical logits at step 0 for both `BcTrain --init-from` / `--resume` and `BcPlay`.

---

## 9. Non-Breaking C Telemetry Hook (`main-headless.c`) — **Implemented**

`Snapshot` + `GearCatalog` + `ItemGroups` + `SpellPanel` already expose `depth`, `clvl`, `exp`, `HP/SP`, `food`, `turn`, learned spells, consumables, and static equipment flags in Java. Two signals needed for exact Phase 4B scoring are **not** in `ui_snapshot.h`:
1. **Unique kills (`r_info[u].max_num == 0` and each dead unique's `r_info[u].level`)** once the kill message leaves Row 0.
2. **True combined `player->state`**: racial/class intrinsics (e.g. High-Elf `SEE_INVIS`, Gnome `FREE_ACT`, Dwarf `PROT_BLIND`), temporary resistance buffs, actual `num_blows`, `speed`, and random hidden ego resists (e.g. random high resist on *Elvenkind* armor).

Implemented in `angband/src/main-headless.c` (`write_telemetry_frame()`) + `AngbandEnv.queryTelemetry()` (`TelemetryTest.java`):
- Read-only `telemetry` stdin command in `drive_agent()` right next to `oracle` / `oracle_reset` (leaving `ui_snapshot.h` and v3 `.btr.zst` trace compatibility 100% untouched).
- Replies with a fixed 54-byte `"TLMT"` binary frame containing:
  - `uint16 uniques_killed`, `uint16 max_unique_depth`, `uint32 unique_depth_sum`
  - `int16 res_level[13]` (`player->state.el_info[e].res_level` for `ACID..DISEN`)
  - `uint32 prot_flags` (`OF_FREE_ACT`, `OF_SEE_INVIS`, `OF_PROT_CONF`, `OF_PROT_BLIND`, `OF_PROT_FEAR`, `OF_PROT_STUN`, `OF_HOLD_LIFE`, `OF_TELEPATHY`, `OF_SLOW_DIGEST`, `OF_REGEN`, `OF_NO_FUEL`, `OF_SUST_*`, `OF_FEATHER`, `OF_TRAP_IMMUNE`, `heavy_wield`, `cumber_armor`)
  - `int16 speed` (`state.speed - 110`), `int16 num_blows` (×100), `int16 ac`, `int16 cur_light`, `uint16 known_runes`, `int8 lf_danger`, `int8 lf_stuff`.

---

## 10. Implemented Phase 4B Pipeline (ReST & Step-Level AWR)

- **Reward, Readiness & Floor-Visit Scorer:** `angband.training.rl.TrajectoryScorer` + `RlSidecar` (`.rlw` aligned per-step `restWeight` + `mcReturn` sidecar).
- **Self-Play Collector:** `angband.training.rl.SelfPlayCollect` (`scripts/collect-selfplay.sh`), reusing `BcPlay` inference and latest `gear`/`store` helpers with zero Borg-oracle overhead (~250–300 steps/s across 12 workers).
- **Critic & Training:** `angband.training.rl.ValueHead` (`768 → 256 → 1`, saved as `val-NNNN.params` so `bc-*.params` stay 100% compatible) + `BatchLoader` self-play lanes + `BcTrain` `--rl-mode rest|awr` (`scripts/train-rl.sh`, end-to-end `scripts/rl-iter.sh`).
- **Quick Start:**
  ```sh
  # Full iteration 1 (~2M self-play steps + 10M mixed AWR fine-tune + paired 50-game sweep):
  scripts/rl-iter.sh

  # Or ReST-only mode with 100-game eval:
  MODE=rest GAMES=100 scripts/rl-iter.sh
  ```
