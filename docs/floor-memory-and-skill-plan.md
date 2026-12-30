# Global Floor Memory & Tactical Skill Abstraction Plan

Created: 2026-12-29  
Related docs: [`experiments-log.md`](experiments-log.md) · [`bc-policy-v2-plan.md`](bc-policy-v2-plan.md) · [`dagger-v2-plan.md`](dagger-v2-plan.md) · [`phase-4b-rl-guide.md`](phase-4b-rl-guide.md)  
Status: **Architecture & Phased Roadmap Agreed (Replaces Brute-Force Primitive-Action Phase 4B Self-Play)**

---

## 1. Motivation: Why Primitive-Keystroke Imitation & Flat Self-Play Stall

Across Phase 2–4A (`experiments-log.md`), our best random-class policies (`dagger-m03-r1a` at `d_mean = 3.50`, `dagger-m04-m04d` at `3.46`) and early primitive-action RL trials (`rl-iter-01-awr` `2.38`, `rl-iter-01-rest` Warrior collapse `9.00 → 3.33`) hit three structural walls well below the C Borg's `d_mean = 17.65` (`d_med = 13.0`, `d_p90 = 43.0`):

1. **No Persistent Floor Map Memory (`66 × 22` viewport + 64-step BPTT vs. `198 × 66` floor):**
   - ~85% of all tokens in Borg traces are `1..9` movement keys.
   - `BcPolicyV2` only sees the active `66 × 22` panel (`cols 13..78, rows 1..22`) through a 768-dim LSTM trained with 64-step truncated BPTT. Once `<` / `>` stairs or unexplored frontiers scroll off-panel—or after >64 corridor steps—the agent forgets where stairs and dead ends are (`60,780` stuck + oscillate burst triggers in `iter-04-100p`).
2. **Unobserved High-Level Intent ("Mode Averaging"):**
   - Two visually identical corridor frames can have opposite expert actions (`4` vs `6`) depending on whether the agent is exploring, fetching an item, or retreating to remembered `<` stairs. Without explicit high-level intent, flat cross-entropy averages opposite walk directions, capping student-vs-Borg agreement at `40.66% → 40.65%` across DAgger iterations.
3. **Credit-Assignment Horizon Mismatch for Primitive-Keystroke RL:**
   - Reaching Depth 5–15 takes `10,000–30,000+` primitive keypresses, while survival hinges on `5–15` pivotal tactical/strategic choices (buying food/escapes, retreating to `<`, reading Phase Door at 35% HP instead of swinging again).
   - Consistent with the NetHack literature—**Hambro et al. 2022** (*NeurIPS 2021 NetHack Challenge*, `arXiv:2203.11889`), **Piterbarg et al. 2023** (*NetHack is Hard to Hack / HiHack*, `arXiv:2305.19240`), **Bruce et al. 2023** (*Learning About Progress From Experts*), **Henaff et al. 2025** (*Scalable Option Learning*, `arXiv:2509.00338`), and **Cupiał et al. 2026** (*Code-Based Skills for Language Agents*, `arXiv:2609.31076`)—episode-level RL over primitive walk keys reinforces L1–2 turn-farming and lucky corridor noise rather than deep progression, whereas **hybrid code skills + temporal abstraction** shrink the decision horizon by `25×–50×`.
   - In our own codebase, offloading combinatorial subroutines (`GearScorer` + `CombatCalc`, `StoreController` + `TownMemory`, `InvenScorer`) already delivered our largest single jump (`2.66 → 3.64`, `+0.98` random-class depth).

---

## 2. Design Space & Options Evaluated

### Axis 1: Recording & Maintaining Global Floor Knowledge (`198 × 66`)

Angband 4.2.6 floors are bounded at **`198 × 66`** (`DUNGEON_WID × DUNGEON_HGT` = `13,068` tiles, i.e., a `3 × 3` grid of `66 × 22` screen panels). Any human player can view the full remembered floor via the `M` overhead map command, so tracking seen tiles on a `198 × 66` per-floor grid is 100% legal player-observable state.

| Option | Mechanism | Pros | Cons |
|---|---|---|---|
| **1A. Pure Java Panel-Overlap Stitcher (`FloorMemory`)** | Track `@` step deltas; when Angband scrolls the panel by `33` cols or `11` rows (`ui-output.c:624–634`), register the `50%–75%` overlapping map region to recover `(Δwx, Δwy)`. | Zero C changes; works immediately on all 22 GB `BTRC v3` traces (`20261119-213357`, `iter-03/04`). | Long-range *Teleportation* (`range ~100`) into an unexplored panel has **zero tile overlap**, requiring a temporary disconnected chart until walking back into known terrain. |
| **1B. Backward-Compatible C Panel Offset + Java Stitcher Fallback** | Keep `ui_snapshot` at **`28,868` bytes (`v3`)**. Pack `(offset_y: 7b, offset_x: 8b, valid: 1b)` into `borg-trace.c`'s existing `uint16_t reserved` field (`0x8000 \| (wy << 8) \| wx`), add a non-mutating `panel` query in `main-headless.c` for live play, and fall back to **1A** whenever `reserved == 0` (legacy `v3` traces). | **100% backward compatible** with all 22 GB `v3` traces and checkpoints; exact global coordinates in live play even across blind Teleportation. | Touching ~25 lines of C in `borg-trace.c` / `main-headless.c` + `TraceReader` / `AngbandEnv`. |
| **1C. `ui_snapshot` v4 Layout Expansion** | Add `offset_x`, `offset_y` (or full cave dump) to `struct ui_snapshot`. | Direct fields in `Snapshot`. | Breaks `28,868`-byte `v3` contract across `Snapshot.java` and old traces unless dual-versioned everywhere. |

### Axis 2: Action Space & Navigation Abstraction

| Option | Mechanism | Pros | Cons |
|---|---|---|---|
| **2A. Hybrid Code-Skill Navigation + Neural Tactical Policy (*CodeHack* style)** | High-level controller selects discrete macro-skills (`EXPLORE`, `GOTO_UP_STAIRS`, `GOTO_DOWN_STAIRS`, `FETCH_LOOT`, `SAFE_REST`, `SEARCH_DEAD_END`, `TOWN_SHOP(0..6)`, `TOWN_DIVE`, `TACTICAL`). `FloorMemory` BFS executes navigation steps deterministically with **instant 1-tick panic interrupts** (`monster in LOS`, `HP drop`, `bad status`, `prompt`) that hand 1-step control to `BcPolicyV2`. | **Zero 50h low-level walk retraining needed**; eliminates corridor oscillation & stair amnesia on Day 1; shrinks floor horizon from `~2,000` keys to `~30–80` decisions. | Requires clean interrupt boundaries and door/rubble/trap handling in the Java skill executor. |
| **2B. Pure Neural Minimap + BFS Compass Channels** | Keep 100% neural keystrokes; feed `66 × 22` downsampled global minimap + `21 × 21` BFS distance-gradient channels into `BcPolicyV2`. | Uniform neural action loop; no runtime pathfinder logic. | Requires full 250M `BcPolicyV2` retrain (~50h MPS); CNN+LSTM can still oscillate under distributional shift. |
| **2C. Pure Neural Hierarchical Waypoint / Mode Decoder (*HiHack* style)** | High-level head predicts target `(gx, gy)` or mode; low-level decoder generates walk keys conditioned on goal. | Purely learned end-to-end hierarchy. | Highest training complexity and compute cost; re-learns 2D pathfinding that BFS solves exactly in `<0.1 ms`. |

### Axis 3: Training Supervision for High-Level Skills

| Option | Mechanism | Pros | Cons |
|---|---|---|---|
| **3A. Borg Internal State Supervision (`borg.goal.type`)** | Log C Borg's `GOAL_KILL..GOAL_DIGGING` + `fleeing/leaving/stair_less/more` + target `borg.goal.g`. | Direct access to Borg's internal flow label on new traces. | Unavailable on existing 22 GB `v3` corpus (`reserved = 0`); `borg.goal.type` is `0` on non-flow combat turns; leaks Borg quirks (`lunal_mode`, `munchkin_mode`). |
| **3B. Borg-Agnostic Hindsight Trajectory Relabeling + Short-Horizon RL** | Stream existing `20261119-213357` lives through `FloorMemory`, look ahead along each movement chain to label what it *actually achieved* (`EXPLORE`, `GOTO_DOWN_STAIRS`, `GOTO_UP_STAIRS`, `FETCH_LOOT`, `SAFE_REST`, `TOWN_SHOP(k)`, `TACTICAL`), train lightweight `SkillPolicy`, then refine via short-horizon skill/tactical RL. | **100% Borg-internal-agnostic**; unlocks existing 244.5M `golden-readonly` dataset immediately; labels match true behavioral outcomes; enables tractable 30–80 step/floor RL later. | Requires a deterministic offline trajectory segmenter (and Java panel-stitcher for legacy `v3` traces). |

---

## 3. Recorded Architecture Decisions

1. **Supervision (Option 3B — Borg-Agnostic Hindsight + Short-Horizon RL):**
   - Do **not** couple training to C Borg internal `GOAL_*` flags. Extract high-level skill labels retroactively from existing `v3` trajectories via hindsight outcome segmentation, and use the compressed skill horizon for subsequent self-play RL.
2. **Execution Model (Option 2A — Hybrid Code-Skill Navigation + Neural Tactical Policy):**
   - Use deterministic `FloorMemory` BFS/Dijkstra macro-skills for out-of-combat navigation/exploration/stairs/town routing, paired with strict 1-tick tactical panic interrupts that hand combat, spellcasting, consumables, and escapes directly to `BcPolicyV2` (`r1a` / future `TacticalPolicy`).
3. **Protocol & Compatibility (Option 1B — Strict `BTRC v3` Backward Compatibility):**
   - Keep `struct ui_snapshot` untouched at **`28,868` bytes**.
   - Implement Java panel-overlap stitching in `FloorMemory` so all existing `v3` traces (`data/20261119-213357`, `data-dagger/iter-03/04`) work unchanged.
   - Add exact `(Term->offset_x, Term->offset_y)` cleanly via `borg-trace.c`'s unused `uint16_t reserved` slot (`0x8000 | (wy << 8) | wx`) and an opt-in non-mutating `panel` query in `main-headless.c` so live games (and any future traces) never lose global coordinates after long-range Teleportation.

---

## 4. How Hybrid Navigation Interacts with Hindsight High-Level Commands

Hybrid navigation and Borg-agnostic hindsight relabeling share the **exact same discrete skill contract**, which is why we **do not need to retrain `BcPolicyV2` how to walk**:

### 4.1 Shared Skill Vocabulary (`Skill` Enum)

| Skill ID | Precondition (Mask = Legal) | Deterministic `FloorMemory` Executor Action | Completion Condition |
|---|---|---|---|
| `TACTICAL` | Hostile monster in LOS / awake nearby in `MONLIST`, or low-HP/bad-status emergency | Delegate 1 decision directly to `BcPolicyV2` (melee, ranged, spells, potions, scrolls, kiting) | 1 decision (re-evaluated next tick) |
| `EXPLORE` | `depth > 0` and reachable `frontier` tile or closed door exists | Step 1 tile along multi-source BFS gradient toward nearest unseen frontier (auto-`o`pen closed doors on path) | New tile(s) revealed or door opened |
| `GOTO_DOWN_STAIRS` | Reachable remembered `>` exists on floor (or town `>`) | Step along BFS path to nearest `>`; press `>` upon arrival | `depth` increases |
| `GOTO_UP_STAIRS` | `depth > 0` and reachable remembered `<` exists | Step along BFS path to nearest `<`; press `<` upon arrival | `depth` decreases |
| `STAGE_AT_UP_STAIRS` | `depth > 0`, reachable `<` exists, not currently standing on `<` | Step along BFS path onto `<` without ascending (safe anchor / recovery point) | `@` stands on `<` |
| `FETCH_LOOT` | Reachable remembered floor item tile (not marked ignored/full-pack-rejected) | Step along BFS path to item tile (auto-pickup or `--auto-inven` evaluates on arrival) | `@` reaches item tile |
| `SAFE_REST` | HP < max, MP < max, or recoverable timed debuff; tile safe & food/light above floor | Send `R&` (`Enter`) with existing rest-loop guard | HP/MP/status recovered |
| `SEARCH_DEAD_END` | `depth > 0`, `0` reachable frontier tiles, `0` known `>` stairs | Move to least-searched perimeter wall/corridor tip and press `s` (bounded max searches/tile) | Secret door found or search budget spent |
| `TOWN_SHOP(0..6)` | `depth == 0` and store `k` door known (or discovered on fixed town panel) | Step along BFS path around town buildings into store digit `'1'..'7'` (`StoreController` takes over inside) | Store screen entered |

### 4.2 Mandatory 1-Tick Panic Interrupts (Safety Contract)
While any multi-step navigation skill (`EXPLORE`, `GOTO_*_STAIRS`, `FETCH_LOOT`, `TOWN_SHOP`, `SEARCH_DEAD_END`) is active, **before every single keypress** the executor checks:
1. **Prompt / Menu Guard:** Is a `-more-`, direction prompt, item prompt, or store screen open? → Abort skill immediately (`StoreController` or prompt handler / `BcPolicyV2` handles it).
2. **Threat Interrupt:** Did any hostile monster enter LOS, or did `MONLIST` awake/LOS count increase, or did `CHP` decrease since last tick? → Abort navigation skill immediately and route this frame to **`TACTICAL` (`BcPolicyV2`)**.
3. **Status / Resource Interrupt:** Did `Poisoned`, `Cut`, `Blind`, `Confused`, `Afraid`, `Hallucinating`, `Hungry/Weak`, or `low light (<100 turns)` trigger? → Abort navigation skill and re-query `SkillPolicy` / `TACTICAL`.
4. **Progress / Anti-Stall Guard:** Did a step fail to change `(globalX, globalY)` and fail to open/tunnel a blocker within 2 attempts (e.g. invisible monster or rubble)? → Mark edge blocked/searched, abort skill, and fall back to `TACTICAL`.

### 4.3 Why This Avoids 50-Hour Walking Retraining
- **Offline Hindsight Extraction (`SkillExampleExtractor`):**
  1. Replay each life in `data/20261119-213357` sequentially through `FloorMemory` (plus `InvenCatalog` / `SpellPanel` / `StatusParser`).
  2. Partition frames into:
     - **Tactical frames** (monster in LOS / combat / spell / consumable use) → labeled `TACTICAL`.
     - **Navigation chains** (maximal contiguous runs of `1..9`, `o`, `+`, `s`, `R`, `<`, `>` with no monster in LOS) → inspect the *terminal outcome* of the chain $H$ steps ahead:
       - Ended in `>` → label decision entry (and periodic waypoints) as `GOTO_DOWN_STAIRS`.
       - Ended in `<` → `GOTO_UP_STAIRS` (or `STAGE_AT_UP_STAIRS` if it stopped on `<` and rested/fought).
       - Ended in store `1..7` → `TOWN_SHOP(k)`.
       - Ended on a remembered item pickup → `FETCH_LOOT`.
       - Ended in `R&` → `SAFE_REST`.
       - Ended revealing unseen tiles / opening unexplored doors → `EXPLORE`.
       - Ended in `s` searches with no frontier → `SEARCH_DEAD_END`.
- **Fast Strategic `SkillPolicy` Training (`angband.training.skill`):**
  - Input: Compact ~80–120 float vector combining `FloorMemory` summary (`explored_frac`, `frontier_count`, `dist_nearest_frontier`, `known_up_stairs`, `dist_up_stairs`, `known_down_stairs`, `dist_down_stairs`, `reachable_loot_count`, `turns_on_floor`, `level_feeling_danger/stuff`) + Character/Kit summary (`depth`, `maxDepth`, `clvl`, `hp_ratio`, `mp_ratio`, `food`, `light_turns`, `free_pack_slots`, `heal_potions`, `escape_scrolls_or_spells`, `recall_status`, `town_stores_visited_mask`).
  - Model: Lightweight CPU-portable MLP/ResMLP (like `GearScorer`, `InvenScorer`, and `StorePolicy`—trains in **<30 minutes**, runs inference on CPU in microseconds alongside `BcPolicyV2` on MPS).
- **Runtime Loop in `BcPlay`:**
  1. Update `FloorMemory` and `TownMemory` from current `Snapshot` (+ exact `panel` offset).
  2. If inside store → `StoreController`. If auto-study / `--auto-wield` / `--auto-inven` fires safely → helper action.
  3. If **Panic / Threat / Combat condition** holds → `BcPolicyV2` (`TACTICAL`) runs immediately with its existing battle-tested weights.
  4. Otherwise (safe navigation state):
     - If an active skill is still in progress and still legal/making progress → emit next BFS step (`1..9`, `o`, `<`, `>`).
     - Else query `SkillPolicy` (masked to legal skills on current `FloorMemory`) → start chosen macro-skill!

---

## 5. Optimal Task Ordering (Phased & Paired-Sweep Gated)

Every phase below is self-contained, keeps existing champions runnable, and has a concrete unit-test or paired `angband-sweep` (`n=100..200, seed=1`) gate before proceeding to the next phase.

### Phase 0: Lock In Current Auxiliary Sweep & Baseline Hygiene *(Immediate — Hours)*
1. Analyze completed `runs/sweep-20261228-212708` / `sweep-20261229-073922` (`InvenScorer` + refreshed Dec 28 `GearScorer` & `StorePolicy`) via `angband-sweep` against `r1a` baseline, specifically verifying single-visit duplicate store-buy elimination and starvation rate.
2. Promote/commit validated helpers so the auxiliary baseline is frozen and clean before navigation changes.

### Phase 1: `FloorMemory` + Backward-Compatible C `offset_x/y` + BFS Primitives *(Foundation — 1–2 Days)*
1. **C side (`angband/`):**
   - Pack `0x8000 | ((Term->offset_y & 0x7F) << 8) | (Term->offset_x & 0xFF)` into `borg-trace.c`'s `uint16_t reserved` (keeping `Snapshot.BYTES = 28,868`).
   - Add non-mutating `"panel"` command to `main-headless.c` (`"PANL"` + `uint16 offset_x, offset_y`, zero RNG/state perturbation).
2. **Java side (`angband.training.nav.FloorMemory`):**
   - Build `198 × 66` per-floor grid tracker with dual alignment: exact `(offset_x, offset_y)` when present + integer panel-overlap registration fallback for `reserved == 0` (`v3` corpus).
   - Implement multi-source BFS distance & next-step fields (`frontier`, `<`, `>`, `loot`, `town_shops`, `dead_end_search`).
3. **Verification Gate:**
   - Unit test `FloorMemory` panel-stitching accuracy across 100 recorded lives from `data/20261119-213357` (verifying >99.5% consistent stitch registration and stair coordinate persistence across multi-panel scrolls) + `BorgOracleTest` zero-RNG check.

### Phase 2: Rule-Gated Hybrid Navigation v0 (`--auto-nav` Unstick / Exploration Layer, **Zero Model Training**) *(Fastest High-Leverage Live Win — 1–2 Days)*
1. Wire `FloorMemory` + the interruptible macro-skill executor into `BcPlay` behind an opt-in `--nav-mode {off,unstick,hybrid}` flag **before** training `SkillPolicy`:
   - `unstick` mode: Whenever `BcPolicyV2` triggers oscillation/stuck detection (or wanders in town after all stores are done), `FloorMemory` BFS smoothly routes to nearest frontier / town `>` / known stairs with 1-tick threat interrupts.
   - `rule-hybrid` mode: Simple transparent readiness rules (dive when town shopping complete; explore until floor explored or pack full / low consumables; retreat to `<` when out of food/light/heals; `BcPolicyV2` handles 100% of monster/danger frames).
2. **Verification Gate:**
   - Paired `n=100, seed=1` `angband-sweep` (`r1a` with `--nav-mode off` vs `unstick` vs `rule-hybrid`).
   - **Why do this before Phase 3?** It validates every single edge case of BFS pathing, door opening, rubble, traps, town doors, and 1-tick combat interrupts in live Angband *without confounding executor bugs with neural `SkillPolicy` predictions*—and will likely deliver an immediate jump in `d_mean`, `stuck% → ~0%`, and `starv%`.

### Phase 3: Borg-Agnostic Hindsight Segmenter & Learned `SkillPolicy` *(Data-Driven Strategic Control — Completed 2026-12-30)*
1. Built `SkillExampleExtractor` streaming `data/20261119-213357` (`LifeIndex` quality-gated lives) through `FloorMemory` to emit `14.06M` train / `1.09M` val `(floor_and_char_features, hindsight_skill_label)` pairs (`runs/skill-data-v1`).
2. Trained CPU-portable `SkillPolicy` (`runs/skill-20261229-201308`, `val_acc = 83.10%`, `val_loss = 0.4174`).
3. Integrated `--nav-mode learned --skill-model PATH` into `BcPlay` and ran `n=300, seed=1` `runs/sweep-nav-phase3-100` (`2.82×` wall speedup, `4.6×` depth/1k actions, `0%` 50k-action limit games, `2.74` depth on `learned-dive-t0.8`).

### Phase 3.1: Non-Linear `DiveReadiness` & Stride-Balanced `SAFE_REST` (`skill-data-v2` — Completed 2026-12-30)
Forensics on `sweep-nav-phase3-100` (`games.csv` + `monster.txt`) confirmed that the 49 `Fang` / `Grip` deaths were **not** Town deaths (`town% = 0.7%`)—in Angband 4.2.6 `Fang` and `Grip` are **`depth:2` dungeon uniques**, and nearly all 49 deaths occurred on Depth 1–2 while the character was still **`clvl 1–2`** after premature diving. Meanwhile, `SAFE_REST` fired on only `0.6%` of nav steps due to 6:1 chain-stride dilution against 1-record `R&<Enter>` rests and binary HP/MP rest cues.

Recorded Phase 3.1 design decisions (**Option 1A — Train + Runtime, Unique-Kill Tracking Deferred**):
1. **Skip unique-monster kill tracking for now** (only materially informative at deeper levels `20–30+`; revisit when average depth reaches mid-game).
2. **Continuous Multi-Factor `DiveReadiness` Formula (`DiveReadiness.java`, shared by `SkillFeatureEncoder` & `LearnedNavPlanner`):**
   - **Non-linear early level + class fragility target** $L_{\text{req}}(d, \text{cls}) = \min\!\big(50,\; d_{\text{comp}}(d) + B_{\text{cls}} \cdot e^{-(d - 1)/8}\big)$ with class buffer $B_{\text{cls}}$ (`Warrior +1.0`, `Paladin/Blackguard/Ranger +2.0`, `Rogue +2.5`, `Priest/Druid +3.0`, `Mage/Necromancer +3.8`), deep compression above `d = 25`, and decaying level weight $w_{\text{lvl}}(d) = \frac{1}{1 + (d / 18)^2}$ so early `clvl` dominates on `L1–L12` while dungeon danger & kit dominate by `clvl 35–45`.
   - **Survivability MHP & Caster Spell-Kit readiness:** Smooth burst-damage MHP curve $\text{MHP}_{\text{req}}(d) = 14 + 8.5\,d^{0.85}$ (capturing low-CON HP gains per level) + `SpellPanel` capability unlocks for book classes (`hasAttackSpell`, `hasEscapeSpell`, `hasDetectSpell`, `hasHealOrCureSpell`, `log1p(MSP)`).
   - **Wield / Wear Equipment & Resist Readiness:** Deterministic `CombatCalc` melee/ranged power + AC + depth-ramped resistance/flag milestones (`FREE_ACT` across `d = 12..20`, `SEE_INVIS` `15..25`, `rPois` & `rBase4` `18..35`) inside `SkillFeatureEncoder`, plus optional cached live `GearEvaluator` kit-surplus over `EMPTY` slots (`sum_s max(0, V(eq[s]) - V(EMPTY_s))`) in `BcPlay` / `LearnedNavPlanner`.
   - **Dungeon Danger Feeling (`lfDanger`):** Increasing weight at `d >= 15` alongside resistances and escape/heal stocks.
   - **Runtime stair-bias modulation + anti-stall escape valve:** Replace flat `--skill-down-bias 1.0` with readiness-modulated dynamic stair bias (`DiveReadiness` suppresses premature `GOTO_DOWN_STAIRS` while `EXPLORE` or `FETCH_LOOT` remain on the floor, but **never** traps the agent once `frontierTiles == 0 && reachableLoot == 0`).
3. **Fix `SAFE_REST` via Model Training (`skill-data-v2` + `SkillTrain`):**
   - Add smooth HP/MP deficit features (`1 - chp/mhp`, `(1 - chp/mhp)^2`, `1 - csp/msp`, `wounded_and_stocked`) and `DiveReadiness` sub-scores to `SkillFeatureEncoder` (keeping backward-compatible loading for 98-dim v1 checkpoints in `SkillEvaluator`).
   - Compensate 1-shot `SAFE_REST` examples in `SkillTrain` (stride-compensation weight `--rest-weight`, e.g. `3.5..4.0×`, so 1-record `R&` rests aren't drowned out by strided movement chains) and split Sanity Probe #3 into stocked (`35/65 HP` + heals → `SAFE_REST`) vs depleted (`18/65 HP`, `0` heals → `GOTO_UP_STAIRS` or `SAFE_REST`).
   - Re-extract `runs/skill-data-v2`, train `SkillPolicy` v2, verify sanity probes (`5/5 PASS`), and validate with a paired `n=200, seed=1` `angband-sweep` against `runs/sweep-20261228-212708/full-t0.8` and `runs/sweep-nav-phase3-100/learned-dive-t0.8`.

### Phase 3.2: Smooth `minDescentLevel` Guardrail & Level-Transition Logging *(Completed 2026-12-30)*
- Added per-run `level-transitions.txt` logging in `BcPlay` (`DESCEND`/`ASCEND`, `from_depth`, `to_depth`, `race`, `class`, `clvl`, `skill`, `keys`) and modernized `scripts/eval-sweep.sh` presets to always enable the full auxiliary stack (`Gear` + `Inven` + `Store`) and vary navigation modes/settings.
- Added smooth depth-generalized `DiveReadiness.minDescentLevel(targetDepth, cls) = floor(requiredLevel(targetDepth, cls))` (e.g. Mage/Necro `5@d2, 7@d5, 10@d9, 12@d12, 28@d30`; Warrior `2@d2, 5@d5, 9@d9`) with per-level action cap `min(35_000, clvl * 4_000)` across `LearnedNavPlanner`, `NavExecutor`, `RuleNavPlanner`, and `BcPlay` (`TACTICAL` `>` guard when `navMode != OFF`), routing exhausted under-leveled floors up `<` to reset safely instead of diving.
- Paired `n=200, seed=1` sweep (`runs/sweep-nav-minclvl-200`) lifted `learned-ready-t0.8` to `3.13` depth (`+0.25`, `p=0.081`), `d>=5% = 23.0%` (`+5.0pp`, `p=0.076`), `clvl = 4.53` (`+0.37`, `p_holm=0.034`), Hybrid `3.98`, and cut `Fang` deaths in `learned-pure-t0.8` (`8.5% → 3.0%`).

### Phase 3.3: Bidirectional Word of Recall Navigation & Starvation-Tick Fix *(Next — Zero Retraining)*
Forensics on `runs/sweep-nav-minclvl-200` (`level-transitions.txt` + `starvation-poison-deaths.txt`) revealed why deep runs (`d >= 5`) still starve or never resupply in Town:
- **Only 6–8 of 40–46 deep (`d >= 5`) games** ever returned to Town from `d >= 3`, and **0 games** used Word of Recall from Town back to `maxDepth` (all multi-depth downward jumps were random `Scroll of Deep Descent` / `Teleport Level`).
- **Starvation-tick paralysis in `NavExecutor` Guard 2:** Once `food < 100`, Angband drains HP every turn (`57→55→53...`), triggering `hpDropped` on every frame and permanently handing control to `BcPolicyV2` (which oscillates `4 <-> 6` until death instead of escaping to `<` or recalling, e.g. `g40` d=5 w/ 1,731 AU, `g95` d=6 w/ 2,657 AU, `g169` d=4 w/ 6,031 AU).

Implementation plan (keeps `NavSkill.NUM_SKILLS = 15` unchanged so `runs/champions/skill` = `skill-v2-rw3.5` requires **zero retraining**):
1. **Round-Trip Recall Stocking (`StoreController` + `TownMemory` + Town routing):**
   - In `StoreController.mandatorySurvivalBuyOverride` (Alchemy Shop): buy `Scroll of Word of Recall` while `maxDepth >= 4 && st.recallCnt < 2` (unless holding a `Rod of Recall` or `Word of Recall` spell) so the player carries a round-trip pair (1 to recall down, 1 to recall back to Town).
   - In `TownMemory.mandatoryReserve`: lower Recall reserve threshold from `maxDepth >= 6` to `maxDepth >= 4` (for up to 2 scrolls) so earlier stores don't spend Recall gold before Alchemy.
   - In Town (`depth == 0`), when `maxDepth >= 4 && recallItems < 2 && !hasRecallSpell && !hasRodRecall && au >= 150` and Alchemy Shop is unvisited this trip, visit Alchemy before diving/recalling.
2. **Dungeon → Town Recall (`NavExecutor`, `depth >= 4`):**
   - When out of food (`isOutOfFood`), out of light (`isOutOfLight`), full sellable pack (`usedPackSlots >= 22 && hasAnySellable()`), or depleted heals deep (`depth >= 6 && healItems == 0 && !hasHealSpell && au >= 100`), and `!pack.isRecalling() && !pack.blind() && !pack.confused()`: emit deterministic Recall (`r<scroll>` / `z<ready rod>` / cast `Word of Recall`) with a cooldown (~40 actions) so it can never double-read and cancel Recall.
3. **Town → Deep Dungeon Recall (`NavExecutor`, `depth == 0`, `maxDepth >= 4`):**
   - Once Town shopping is finished and `GOTO_DOWN_STAIRS` is chosen, if `maxDepth >= 4` and the player has a round-trip recall (`recallItems >= 2 || hasReadyRodRecall || canCastRecallSpellNow`), emit Recall instead of walking to `>` into L1 (never stranding the agent deep with 0 recalls).
4. **Safe Recall Countdown Wait (`pack.isRecalling()`):**
   - While `pack.isRecalling()` is active and safe (no visible monsters in dungeon / no adjacent aggressive enemy in Town), emit 1-turn wait (`'5'`) so Recall fires cleanly in ~15–20 turns with instant 1-tick combat interrupts and without walking down `>` in Town or accidentally cancelling Recall.
5. **Fix Starvation-Tick Paralysis in `NavExecutor` Guard 2:**
   - Do not treat pure starvation HP drain (`food < 100`, `foodItems == 0 && !canCastFoodSpellNow`, no visible monsters, no unseen-threat message, not poisoned/cut, `prevChp - chp <= 6`) as unseen-monster damage, allowing `NavExecutor` to immediately read Word of Recall or sprint to `<` (`GOTO_UP_STAIRS`).

### Phase 4: Tactical Combat Specialization & Short-Horizon Skill/Tactical RL *(Closing the Gap Toward & Beyond Borg — Next Milestone)*
Once `FloorMemory + SkillPolicy` removes the 85% corridor-walking noise:
1. **Tactical Policy Refinement (Optional high-signal fine-tune):** Fine-tune or distill `BcPolicyV2` with local `FloorMemory` escape-direction features (`direction_to_known_up_stairs`, `corridor_vs_open_room`, `visited_escape_corridor`) focused on combat & escape survival, especially L1–3 fragile Casters.
2. **Short-Horizon Self-Play RL (Replaces flat primitive Phase 4B):**
   - **Strategic RL over `SkillPolicy`:** Only `~30–80` skill decisions per floor → clean episode/floor-progression credit assignment via PPO / ReST / AWR!
   - **Short-Horizon Tactical RL over Combat Encounters:** Credit assignment bounded strictly to `5–25` turn combat windows (*survived encounter + threat cleared/escaped - HP/consumable cost*), eliminating 10,000-step walk variance completely.
