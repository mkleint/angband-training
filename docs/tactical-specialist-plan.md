# Tactical Specialist `BcPolicyV2` & Breeder-Aware `SkillPolicy` Plan

Created: 2026-12-31  
Updated: 2026-12-31 *(revised after full codebase & ML review)*  
Related docs: [`floor-memory-and-skill-plan.md`](floor-memory-and-skill-plan.md) · [`phase-4b-rl-guide.md`](phase-4b-rl-guide.md) · [`dagger-v2-plan.md`](dagger-v2-plan.md) · [`experiments-log.md`](experiments-log.md)  
Status: **Reviewed Architecture & Phased Implementation Plan (Ready for Implementation)**

---

## 1. Motivation & Forensic Evidence

Across Phases 1–3.3 (`runs/sweep-nav-recall-200`, `n=200, seed=1, t=0.8`), `FloorMemory` + `SkillPolicy` v2 + bidirectional Word of Recall largely solved out-of-combat corridor amnesia, town shopping loops, and deep-floor resupply:

- **Bidirectional Word of Recall is active and clean:** Town→Deep (`0 -> d>=2`) rose from `0–2` transitions in Phase 3.2 (`sweep-nav-minclvl-200`) to **207** (`learned-pure-t0.8`), **80** (`learned-ready-t0.8`), and **42** (`learned-dive-t0.8`); Deep→Town (`d>=2 -> 0`) rose to **237 / 107 / 49**.
- **`learned-pure-t0.8` trended up on deep progression and reliability:** `d>=10%` rose `6.5% → 10.5%` (`+4.0pp`, `p=0.077`), `p90` depth rose `7.0 → 10.0`, max depth `15 → 18`, and `stuck%` fell `7.5% → 4.5%`.
- **Within-sweep verdict:** `learned-dive-t0.8` significantly regressed `d>=10%` vs `learned-pure-t0.8` (`3.0%` vs `10.5%`, `p_holm=0.0052`) and is dropped from future sweeps.
- **Yet overall mean depth barely moved (`3.06–3.10`)** because of two interlocking bottlenecks:

### 1.1 Over Half of All Games Die on Depth 1, and Explosive Breeders Are a 15.5% Silent Killer
Forensics across all 600 games of `sweep-nav-recall-200` against Angband 4.2.6's 23 `MULTIPLY` monster species (`monster.txt` + `monster_base.txt` `insect` base):

| Failure Mode (`sweep-nav-recall-200`, 600 games) | `pure` | `ready` | `dive` | **Total / Share** |
|---|---:|---:|---:|---|
| Died at `max_depth <= 1` | 51.5% | 50.5% | 53.0% | **>50% never reach `d=2`** |
| **Poison deaths caused by breeders** (`white worm mass`, `giant white rat`, etc.) | 11 / 14 | 14 / 17 | 15 / 17 | **40 / 48 (83%)** |
| **Starvation deaths involving breeders** | 2 / 5 | 2 / 4 | 0 / 4 | **4 / 13 (31%)** |
| **Direct kills attributed to breeders** (`giant white mouse`, `giant white louse`, `worm mass`, `giant fruit fly`, etc.) | 17 | 14 | 18 | **49 / 600** |
| **Combined breeder-linked deaths (lower bound)** | **30 / 200** | **30 / 200** | **33 / 200** | **93 / 600 (15.5% of ALL games)** |

Additionally, `experiments-log.md` (`lines 271–273`) and `StoreController.java:444-487` show that **~84% of poison deaths had `NO_POISON_CURE`** because `StoreController.mandatorySurvivalBuyOverride()` in `STORE_ALCHEMY` still omits `CAP_CURE_POISON` (`st.curePoisonCnt == 0`). Meanwhile, `HAD_FOOD` starvation (e.g. `pure/g115` with 8 rations, `ready/g77` with 15 food items) and `HAD_POISON_CURE` deaths (`ready`: 4/17) persist inside `BcPolicyV2` combat frames.

### 1.2 Architectural Principle: Perception in Code, Decisions in Neural Weights
Rather than turning `NavExecutor` / `BcPlay` into a hand-coded Borg (`if (breeders >= 3) flee()`, `if (starving) eat()`), we draw a clean boundary:

- **Deterministic Java provides only legal player perception, memory, and pathing primitives:**
  - `FloorMemory` (198×66 map memory — equivalent to human `M`, including remembering doors the player deliberately closed),
  - BFS step execution for a chosen navigation macro-skill,
  - Structured legal perception features (like Row-23 `LF:<danger>-<stuff>` and `MONLIST` `MULTIPLY` breeder counts — equivalent to human monster lore).
- **All tactical combat, survival, and floor-abandonment decisions remain learned** inside `BcPolicyV2` and `SkillPolicy`.

### 1.3 Why `BcPolicyV2` and `SkillPolicy` Have Not Learned Breeder Defense Yet
1. **Weak perception + short memory for breeders:** `BcPolicyV2` sees `MONLIST` only as raw 24×80 ASCII text through `fullRowNet`, and `ObservationEncoder.STATS` (`38` floats) has zero breeder features. Once `@` rounds a corner or Phase Doors away, the 64-step BPTT LSTM loses floor-level outbreak awareness. Likewise, `SkillFeatureEncoder` (`118` floats) has zero breeder features—and `LearnedNavPlanner.effectiveLegalMask()` (`line 155`) currently hard-masks `GOTO_UP_STAIRS = false` on fresh floors (`turns < 600 && tiles < 350`) regardless of breeders!
2. **Door re-opening conflict:** Even if `BcPolicyV2` closes a door (`c<dir>`) on a breeder room, LOS breaks and `NavExecutor` immediately sees `FloorTile.DOOR_CLOSED` as the nearest `EXPLORE` frontier (`FloorMemory.java:1398`) and re-opens it (`o<dir>`).
3. **85% corridor-walk dilution in training data:** `runs/champions/bc-random` (`dagger-m03-r1a`) and `anchor-bc-v2.1` (`bc-20261212-111551`) were trained before `NavExecutor` existed:
   - ~85% of the `244M` raw Borg corpus (`data/20261119-213357`) is out-of-combat walking; `<0.2%` of frames are breeder-outbreak escapes.
   - Pre-`NavExecutor` DAgger (`iter-03`/`iter-04`) spent most Borg bursts on corridor unsticking and town wandering.
   - Even inside C Borg (`borg-think-dungeon.c:1569`), `borg_attack()` runs before `borg_flow_stair_less()`, so naive filtering that drops all non-LOS frames would bias `BcPolicyV2` toward meleeing breeders unless immediate post-combat break-LOS/door-close disengagement steps are kept.
4. **No tactical RL outcome feedback yet:** Offline Borg traces rarely visit OOD states like `Starving 0%` in combat (the Borg eats at `Hungry`), so offline BC alone cannot cure OOD `HAD_FOOD`/`HAD_POISON_CURE` execution; Tactical DAgger and Phase 4.4 Short-Horizon Tactical PPO are required for OOD survival and surpassing Borg.

---

## 2. Core Insight: `NavExecutor` Unlocks Tactical Specialization

In live `BcPlay` (`--nav-mode learned`), **`NavExecutor` handles ~65% of all actions**, while `BcPolicyV2` is invoked **exclusively on `TACTICAL` frames** (Guards 1–5). Crucially:

- `BcPlay` (`lines 530–538, 715`) **already runs `policy.core()` on every `pendingNav` step**, keeping the 768-dim LSTM hidden state `(h, c)` and `ObservationEncoder.StepState` warm across out-of-combat navigation while skipping only `decode()`.
- `BatchLoader.encodeStep()` (`lines 379–387`) **already supports `actionMask = 0` context-only frames** (`nkeys == 0` in `.btr.zst` runs through `core()` to warm up `(h, c)` and `StepState` with zero decoder gradient).

Therefore, we can specialize `BcPolicyV2` into a **Tactical Combat & Survival Specialist** across four cleanly gated, non-confounded phases:
1. **Phase 4.1:** Shared Legal Breeder Perception + `FloorMemory` closed-door memory + `LearnedNavPlanner` retreat unmasking + `SkillPolicy` v3 (+ `StoreController` `CAP_CURE_POISON` town fix), validated standalone.
2. **Phase 4.2:** Backward-compatible `ObservationEncoder` (`38 → 41`) & `BcPolicyV2` widening + Offline Tactical Corpus Extraction (`TacticalTraceExtractor`) + conservative fine-tune (`2e-5 → 2e-6`), validated standalone.
3. **Phase 4.3:** On-policy `TACTICAL`-only DAgger (`DaggerCollect --nav-mode learned` + `borg-oracle.c` state-reset hygiene, respecting `experiments-log.md` §1 Hard Rule #7), validated standalone.
4. **Phase 4.4:** Short-Horizon Tactical PPO with KL-to-BC on `BcPolicyV2.core()` (true RL over 5–30 step combat windows, pushing beyond the C Borg ceiling).

---

## 3. Detailed Component Design

### Component 1: Shared Legal Breeder Perception & Floor Plumbing

#### 1.1 `angband.training.bc.BreederCatalog`
A zero-allocation parser over `Snapshot.MONLIST` matching all **23** Angband 4.2.6 `MULTIPLY` species (`16` explicit `MULTIPLY` in `angband/lib/gamedata/monster.txt` + `7` `base:insect` from `monster_base.txt:214`):

- **Exact `MONLIST` format (`angband/src/ui-mon-list.c:113-165, 211-308`, `mon-desc.c:50-63`):**
  - Renders two distinct sections: **`SECTION_LOS`** (`"You can see ..."`) and **`SECTION_ESP`** (`"You are aware of ..."`).
  - Non-unique counts are **always** formatted via `"%3d "` even when `count == 1` (e.g., `"w   1 white worm mass                                    1 N 2 W"`).
  - Call `.stripTrailing()` first (since `count > 1` rows are right-padded with spaces to col 79), match `^\\S\\s+(\\d+)\\s+(.+)$`, strip trailing location `"\\s+\\d+\\s+[NS]\\s+\\d+\\s+[EW]\\s*$"` (and `.stripTrailing()` again) before stripping `" (asleep)"` / `" (\\d+ asleep)"`; skip `[U]` unique lines, `"...and N others."`, and `"Your hallucinations are too wild..."` (`TMD_IMAGE`).
- **Exact `POISON` breeder subset (verified against `monster.txt` blow effects):**
  - **6 poison-dealing `MULTIPLY` species:** `white worm mass` (`d:1`), `clear worm mass` (`d:3`), `giant white rat` (`d:4`), `giant grey rat` (`d:9`), `blue icky thing` (`d:14`), `neekerbreeker` (`d:22`).
  - *(Note: `green worm mass` deals `ACID`, `yellow worm mass` deals `LOSE_DEX`, `red worm mass` deals `FIRE` — they are still counted in `totalBreeders` / `awakeBreeders`, NOT falsely tagged as poison.)*
- **Returned `BreederStats` record:**
  - `int losTotal`, `int losAwake` (strictly `SECTION_LOS`),
  - `int allDetectedTotal` (`SECTION_LOS + SECTION_ESP`),
  - `boolean losPoisonBreeder`, `boolean anyPoisonBreeder`,
  - `int losNonBreeders`.
- **Unit test (`BreederCatalogTest`):** Dynamically parses `angband/lib/gamedata/monster.txt` and `monster_base.txt` to assert 100% coverage of all 23 `MULTIPLY` species (singular + plural) and exact `POISON`-blow matching, plus `SECTION_LOS` vs `SECTION_ESP`, `count == 1` `"%3d "` format, asleep/partial-asleep, unique `[U]`, overflow, and hallucination rows.

#### 1.2 `FloorMemory` & `LearnedNavPlanner` Breeder-Safe Plumbing (No Hardcoded Combat!)
1. **Persistent `floorMaxBreeders` in `FloorMemory` (`FloorMemory.java`):**
   - Update `floorMaxBreeders = Math.max(floorMaxBreeders, stats.allDetectedTotal())` in `FloorMemory.update()` **before** the `isOverlayScreen(s)` early return (`line 223`) so item/spell/targeting menus never miss a breeder sighting.
   - Reset `floorMaxBreeders = 0` **only** in `startNewFloor()` and `reset()` — **never** in `clearFloorGrid()` / `chartReset` (`lines 328, 837`). This eliminates train/serve skew between offline stitcher-mode teleports (which trigger `chartReset`) and live exact-panel teleports (which do not).
   - Expose `FloorSummary.maxBreedersOnFloor()`.
2. **Remember player-closed doors (`FloorMemory.java:1059, 1398`):**
   - Mirror C Borg's `track_door`: record a spatial grid bit `playerClosedDoor[id]` whenever `BcPlay` executes `'c' + dir` (and in `SkillExampleExtractor` / `TacticalTraceExtractor`, also recognize C Borg's `r.keys() = {'c'}` + `r.queuedDirection() = '1'..'9'`).
   - Clear `playerClosedDoor` in `clearFloorGrid()` (unlike `floorMaxBreeders`, which persists across `chartReset`), and clear `playerClosedDoor[id]` if `ingestViewport()` later observes `DOOR_OPEN` at `id`.
   - When `floorMaxBreeders >= 2`, exclude `playerClosedDoor[id]` from `isFrontierCell()` (`line 1398`) and assign it a high finite edge cost (`COST_QUARANTINED_DOOR = 500`) in `ensureBfs()` so single-pass Dijkstra naturally routes around it unless no other path exists. This prevents `NavExecutor` from immediately re-opening a door (`o<dir>`) that `BcPolicyV2` just closed (`c<dir>`) on a breeder swarm!
3. **Unmask legal retreat in `LearnedNavPlanner` (`LearnedNavPlanner.java:155, 201`) & `NavExecutor`:**
   - Add `isBreederOutbreak(sc, sum)` (`(sum.maxBreedersOnFloor() >= 3 && clvl < 15) || sum.maxBreedersOnFloor() >= 5`) to `LearnedNavPlanner.needsDungeonRetreat()` so the fresh-floor anti-munchkin guard (`turns < 600 && tiles < 350`) **never** hard-masks `GOTO_UP_STAIRS = false` when `SkillPolicy` v3 wants to flee an early-room breeder outbreak.
   - When `isBreederOutbreak` holds and `<` is unknown/unreachable, keep `GOTO_DOWN_STAIRS` (or `NavExecutor.shouldRecallFromDungeon()` at `depth >= 2`) available as an anti-stall escape valve.
   - **Important:** `LearnedNavPlanner` does *not* force `GOTO_UP_STAIRS`—it only keeps the retreat legal so `SkillPolicy` v3's neural weights make the decision.

#### 1.3 Backward-Compatible `SkillFeatureEncoder` Widening (`FEAT_DIM: 118 → 120`)
- Append 2 floats at indices `118..119` (keeping `0..117` bit-identical):
  - `feats[118] = clamp(log1p(summary.maxBreedersOnFloor()) / log1p(12), 0, 1.5)`
  - `feats[119] = ((summary.maxBreedersOnFloor() >= 3 && clvl < 15) || summary.maxBreedersOnFloor() >= 5) ? 1f : 0f`
- `SkillPolicy.loadParameters()` (`lines 142–156`) and `SkillEvaluator.predictLogits()` (`lines 78–83`) already support dynamic `featDim` (`98 / 118 / 120`), keeping `skill-v2-rw3.5` runnable without breaking any checkpoint.
- In `SkillTrain.runSanityProbes()`, add a **Breeder Outbreak Sanity Probe** evaluated through **`LearnedNavPlanner.effectiveLegalMask(ctx)`** (with `turnsOnFloor = 120, exploredTiles = 80`, `clvl = 4`, `maxBreedersOnFloor = 5`) so both neural prediction and runtime unmasking are verified end-to-end.

#### 1.4 Backward-Compatible `ObservationEncoder` (`STATS: 38 → 41`) & `BcPolicyV2` Widening
- In `ObservationEncoder.StepState`:
  - Add `int floorMaxBreeders` and `boolean floorPoisonBreederSeen`, reset whenever `!hasPrev || depth != prevDepth || depth <= 0` (matching `lfKnown`/`lfDanger`/`lfStuff`), and persist both inside `StepState.update(s)` from `BreederCatalog.parse(s)` (`encode()` itself stays read-only on `StepState`).
- In `ObservationEncoder.encode()` (which runs **before** `stepState.update(s)` in both `BatchLoader` and `BcPlay`!):
  - Compute current-frame `effFloorMax` and `effFloorPoison` **without 1-frame lag**:
    ```java
    boolean sameFloor = !reset && prev != null && prev.hasPrev && depth > 0 && depth == prev.prevDepth;
    int effFloorMax = depth > 0
            ? (sameFloor ? Math.max(br.allDetectedTotal(), prev.floorMaxBreeders) : br.allDetectedTotal())
            : 0;
    boolean effFloorPoison = depth > 0
            && (br.anyPoisonBreeder() || (sameFloor && prev.floorPoisonBreederSeen));
    ```
  - Append 3 floats (`indices 38..40`, after `DELTA_OFFSET + 4`):
    - `stats[38] = clamp(log1p(br.losTotal()) / log1p(12), 0, 1.5)` — immediate in-LOS breeder count,
    - `stats[39] = clamp(log1p(effFloorMax) / log1p(12), 0, 1.5)` — floor-persistent outbreak memory,
    - `stats[40] = effFloorPoison ? 1f : 0f` — floor-persistent poison-breeder memory.
- In `BcPolicyV2.widenLegacyStatsNetIfNeeded(NDManager)` (`BcPolicyV2.java:498-545`):
  - Generalize widening to handle both `35 → 41` and `38 → 41` using explicit source vs destination offsets:
    - **`35 → 41`** (`oldCols = 59`, `newCols = 65`): `src[0..31) → dst[0..31)`, zeros `[31..34)`, `src[31..35) → dst[34..38)`, zeros `[38..41)`, `src[35..59) → dst[41..65)`.
    - **`38 → 41`** (`oldCols = 62`, `newCols = 65`): `src[0..38) → dst[0..38)`, zeros `[38..41)`, `src[38..62) → dst[41..65)`.
  - Replace `wasWidenedFromLegacy35()` with `int widenedFromStats()` (`0`, `35`, or `38`) across `BcPolicyV2`, `BcTrain`, and `BcPlay`.
  - Unit-test bit-identical step-0 logits for both `35 → 41` and `38 → 41` checkpoints in `BcPolicyV2Test`.

#### 1.5 Orthogonal Town Hygiene Fix (`StoreController`)
- In `StoreController.mandatorySurvivalBuyOverride()` (`StoreController.java:444-487`, `STORE_ALCHEMY`): add buying `CAP_CURE_POISON` (`Potion of Neutralize Poison` / cure) when `st.curePoisonCnt == 0 && !hasRPois && !hasCurePoisonSpell` and affordable (matching `TownMemory.isMandatorySurvivalWare()` #4 at `TownMemory.java:244-249`, which already marks it mandatory!). This closes the 84% `NO_POISON_CURE` town leak cleanly before Phase 4.2.

---

### Component 2: Offline Tactical Corpus Extractor (`TacticalTraceExtractor`)

New parallel CLI `angband.training.bc.TacticalTraceExtractor` streaming `data/20261119-213357` (22 GB `golden-readonly` Borg corpus) into `runs/tactical-data-v1/worker-*.btr.zst`.

#### 2.1 Exact Tactical Frame Predicate (Aligned with `NavExecutor` + Helper Ownership)
A record in a Borg life is labeled **tactical (`actionMask = 1`)** if and only if:
1. It is **not** inside a store (`!StoreScreen.isRealStore && !ItemActions.inStore && !BcPlay.isHome`),
2. It is **not** a helper-owned or `NavExecutor`-owned command (masking these to `actionMask = 0` so `BcPolicyV2` never fights helpers):
   - Exclude `BcPlay.isGearMgmtCommand(keys)` (`w`, `t`), `BcPlay.isBorgHousekeeping(keys)` (`k`, `{`, `}`), auto-study `G`, and deterministic Word of Recall `y/n` prompts (`NavExecutor.java:287-302`),
3. And it satisfies **at least one** of:
   - **Guard 1 (Prompt/Menu):** `!ItemActions.waitsForCommand(s)`,
   - **Guard 2 (Damage / Unseen Threat):** `chp < prevChp` or `NavExecutor.hasUnseenThreatMessage(s)` (+ 3-step cooldown, excluding pure starvation drain without food),
   - **Guard 3 (Visible Dungeon Monster):** `depth > 0 && BcPlay.hasVisibleMonsters(s)`,
   - **Guard 4 (Town Threat):** `depth == 0 && (chp * 2 < mhp || anyBadStatus || adjacentAggressiveTownEnemy)`,
   - **Guard 5 (Acute Self-Care):** `depth > 0 && NavExecutor.needsAcuteSelfCareHandoff(s, pack)`,
   - **Breeder Disengagement Tail:** `2–3` immediate steps after `Guard 3` clears on a breeder floor (`floorMaxBreeders >= 3`) when Borg closes a door (`c<dir>`) or steps away toward stairs, so `BcPolicyV2` learns clean break-LOS / door-close handoffs rather than only in-LOS melee frames!

#### 2.2 Encounter Clips, Pre-Filtering, and Safe `BcTrain` Integration
- **Apply `BorgLoopFilter` and `DeathTailFilter(50)` ONCE inside `TacticalTraceExtractor` on the raw un-clipped Borg lives** (before stripping non-tactical frames!), so both filters operate on full-resolution lives without compressing unrelated clips into `BorgLoopFilter`'s 64-record window or deleting 50 compressed tactical steps per life.
- **When training `BcTrain` on `runs/tactical-data-v1`, pass `--death-tail 0 --no-loop-filter --early-frac 0.0`!**
  - This prevents double `DeathTailFilter(50)` from wiping out short L1–4 lives or upsampled clips, prevents `BorgLoopFilter` from leaking across `seq` clip boundaries, and prevents `BatchLoader`'s `EARLY` lane from double-upsampling early clips or choking on non-monotonic `life` IDs.
- **Clip assembly:**
  - Merge tactical runs separated by `<= 3` non-tactical frames (up to `<= 12` frames when `floorMaxBreeders >= 2` on the same floor so "Phase Door → re-encounter → flee" arcs stay connected).
  - Prepend up to **`K = 10` leading non-tactical frames** with `keys = {}`, `queuedDirection = 0` (`actionMask = 0` LSTM & `StepState` warm-up, matching live `BcPlay`). If `floorMaxBreeders > 0` before a later clip on the same floor, prepend the initial breeder-sighting frame (if not already in the 10-frame window) or keep breeder-floor clips bridged so `StepState.floorMaxBreeders` matches live play.
  - Separate clips with `OUT_SEQ_GAP = 100` so `BatchLoader` resets LSTM state cleanly between encounters.
- **Safe Shuffled Clip-Level Rebalancing (train split only; val split 100% natural/unweighted; `--non-move-weight 1.0`):**
  - Keep upsampling modest and **never** duplicate identical clips back-to-back inside the same 64-step lane window—instead, emit extra copies shuffled across output worker shards (using clean monotonically assigned synthetic `life` IDs per shard):
    - **Breeder outbreak clips** (`maxLosBreeders >= 2 || floorMaxBreeders >= 3`): `3×` (train only),
    - **Acute survival recovery clips** (poisoned / hungry-with-food / low-HP `<55%` survived): `2×` (train only),
    - **L1–4 early encounters** (balanced across classes—**no** `2×` Caster-only skew, respecting `r2d-caster2x`'s Warrior collapse in `experiments-log.md:148, 157`!): `1.25×` (train only),
    - **General non-store fallback anchor:** retain `~5%` of random non-tactical dungeon clips (`1×`) so rare `NavExecutor` fallback frames never regress.

---

### Component 3: On-Policy Tactical-Only DAgger (`DaggerCollect --nav-mode learned`)

1. **C `-borgoracle` Hygiene (`angband/src/borg/borg-oracle.c:166-197`):**
   - Reset `borg.near.breeder = false` whenever `level_changed || long_gap`.
   - Clear `borg_kills` on `reset_burst` whenever `turn != last_oracle_turn` so stale off-screen kills do not leak across closely spaced bursts.
   - *(Acknowledge architectural limit: because `NavExecutor` walks without invoking `-borgoracle`, cold `-borgoracle` calls lack off-panel `track_less` history. Therefore offline `TacticalTraceExtractor` + `SkillPolicy` v3 carry floor-wide breeder abandonment, while Tactical DAgger focuses on active in-LOS combat, breeder door-closing, OOD `Starving`/`Poisoned` recovery, and combat-prompt freezes.)*
2. **Wire `--nav-mode`, `--skill-model`, `--skill-readiness-scale` into `DaggerCollect` & `BcPlay.runDagger`:**
   - **Precedence in `BcPlay.step`:**
     - If `s.burstRemaining == 0 && s.pendingNav != null`: execute `s.pendingNav` and push `preScreen` into `s.contextRing` (`contextSteps = 8`, keeping labeled density `>= 40%` on shorter tactical bursts). Never trigger DAgger during safe navigation.
     - If `s.burstRemaining == 0 && s.pendingNav == null` (`TACTICAL` handoff): evaluate triggers:
       - `STUCK`: `g.frozen >= unstickAfter` (cures the remaining ~4.5% tactical combat-prompt stuck loops),
       - `BREEDER`: `breederStats.losAwake() >= 3` (matching C Borg's `borg.mon.breeders >= 3` threshold at `borg-think-dungeon.c:1189`, strictly on `SECTION_LOS` so detected monsters behind walls never trigger),
       - `DANGER`: `s.inDanger` (low HP, poisoned, hungry/starving, bad status),
       - `OSCILLATE`: combat oscillation in `TACTICAL`,
       - `PROBE`: tactical probe (`~0.03` on `TACTICAL` frames).
   - **Mid-burst `FloorMemory` sync without `NavExecutor` tile-blocking corruption:**
     - On intermediate Borg burst steps (`!ended`): call **only** `s.floorMemory.update(s.screen, s.env.queryPanel())`, `s.navExecutor.cancelForInterrupt(false)` (exposed `public` on `NavExecutor`), and `s.pendingNav = null` — **never** call `updateNavState(s)` mid-burst (which would set `lastEmittedAdjCell` and make `reconcilePreviousStep()` falsely blacklist valid tiles!).
     - Call full `updateNavState(s)` **only** when the burst ends (`ended == true`) — and also fix the existing missing `updateNavState(s)` after `oracle-town-unstick` at `BcPlay.java:861`.
   - **Early burst termination:** End a burst cleanly once `!hasVisibleMonsters && !isInDanger && waitsForCommand && !inStore` after at least `minBurstSteps = 6`, preventing Borg bursts from drifting into corridor walking while maintaining ~`45–50%` labeled density with `contextSteps = 8`.
3. **Post-Collection Filtering (Respecting `experiments-log.md` §1 Hard Rule #7):**
   - Do **NOT** use `DaggerFilter --drop-death-bursts` or `--caster-mult 2` (both regressed in `matrix-m03` Round 2, and `DaggerFilter.isDoomedFinalBurst()` misclassifies clean `<8`-step tactical bursts as doomed). Use raw Tactical DAgger traces directly (with `contextSteps = 8`, `BorgLoopFilter` off or burst-aware).

---

## 4. Phased Roadmap & Unconfounded Paired-Sweep Gates

Every phase is evaluated independently with a paired **`n=200, seed=1, t=0.8`** `angband-sweep` (2 configs: `learned-pure-t0.8` + `learned-ready-t0.8`, dropping `learned-dive-t0.8`, ~1h55m wall time), holding helper models fixed across each A/B comparison.

### Phase 4.1 — Breeder Perception, Closed-Door Memory, `SkillPolicy` v3 & Alchemy Poison-Cure Fix *(~2.5 hours incl. sweep)*
1. Implement `BreederCatalog` + `BreederCatalogTest` (100% gamedata coverage check).
2. Add `floorMaxBreeders` (persistent across `chartReset`, parsed before overlay return) and `playerClosedDoor` to `FloorMemory` / `FloorSummary`.
3. Unmask `GOTO_UP_STAIRS` during breeder outbreaks in `LearnedNavPlanner.needsDungeonRetreat()`, widen `SkillFeatureEncoder` (`118 → 120`), add `CAP_CURE_POISON` to `StoreController.mandatorySurvivalBuyOverride()` (`STORE_ALCHEMY`), and add a Breeder Outbreak Sanity Probe (tested through `effectiveLegalMask`) to `SkillTrain`.
4. Re-extract `runs/skill-data-v3` (~15 min CPU), train `skill-v3` (~15 min), verify `9/9` probes.
5. **Standalone Gate 4.1:** Paired `n=200, seed=1` sweep (`skill-v3` + Alchemy poison-cure fix, existing `bc-random`) vs `runs/sweep-nav-recall-200`. Isolates strategic breeder abandonment + poison-cure stocking gains cleanly before touching `BcPolicyV2`.

### Phase 4.2 — Offline Tactical Specialist `BcPolicyV2` (`tactical-v1`) *(~4–6 hours MPS + 2h sweep)*
1. Widen `ObservationEncoder.STATS` (`38 → 41`, lag-free `effFloorMax` & `effFloorPoison`) and generalize `BcPolicyV2.widenLegacyStatsNetIfNeeded()` (`35 → 41` and `38 → 41`, `widenedFromStats()`) + unit tests.
2. Implement `TacticalTraceExtractor` + `TacticalTraceExtractorTest`, extract `runs/tactical-data-v1` (~15 min CPU), verify clip stats & zero helper-command leakage.
3. Fine-tune `BcPolicyV2` on `runs/tactical-data-v1` with **`--death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0`**, conservative cosine LR **`2e-5 → 2e-6`**, EMA `0.9995`, `32` lanes, `10–15M` decisions (~2–3h MPS).
   - **Anchor A/B (recommended):** Compare `--init-from runs/champions/bc-random` vs `--init-from runs/champions/anchor-bc-v2.1` (since `anchor-bc-v2.1` beat `bc-random` `3.33` vs `2.90` at `t=0.8` under the Dec 28 v2.2 helper stack).
   - Monitor both unweighted `val_tactical` and held-out `val_offline` (via a small `--extra-val-dir` option in `BcTrain` or standalone eval pass) to confirm zero catastrophic forgetting on fallback frames.
4. **Standalone Gate 4.2:** Paired `n=200, seed=1` `angband-sweep compare` (`tactical-v1` + promoted `skill-v3`) vs Gate 4.1 baseline.
   - Targets: cut breeder-linked deaths (`15.5% → <7%`), reduce `max_depth <= 1` deaths (`51% → <42%`), lift Caster depth (`2.0 → >2.6`) and mean depth (`3.10 → >3.7`), keep `stuck% <= 4.5%`.

### Phase 4.3 — On-Policy Tactical-Only DAgger (`tactical-dagger-r1`) *(~4–6 hours total + 2h sweep)*
1. Apply `borg-oracle.c` state-reset hygiene (rebuild `./angband` cleanly when idle, verify `BorgOracleTest` zero-RNG contract).
2. Wire `--nav-mode learned --skill-model` into `DaggerCollect` + `BcPlay.runDagger` (`TACTICAL`-only triggers `STUCK`/`BREEDER`/`DANGER`/`OSCILLATE`/`PROBE`, `contextSteps = 8`, `minBurstSteps = 6`, safe mid-burst `FloorMemory`-only updates).
3. Collect `500k–750k` pure tactical Borg decisions (exit via `--decisions`, never `Ctrl-C`).
4. Fine-tune from the Phase 4.2 winner mixing `runs/tactical-data-v1` (75%) + `tactical-dagger-r1` (25%) at conservative LR `1.5e-5 → 1.5e-6`, `--death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0`, EMA checkpoint.
5. **Standalone Gate 4.3:** Paired `n=200, seed=1` `angband-sweep compare` against Phase 4.2 winner (specifically checking OOD `HAD_FOOD`/`HAD_POISON_CURE` execution and `stuck%` reduction from `STUCK` combat bursts).

### Phase 4.4 — Short-Horizon Tactical PPO with KL-to-BC *(Phase 4B True RL — Beyond Borg)*
Once `BcPolicyV2` is specialized for `TACTICAL` frames and perceives breeders:
- Attach the scalar value head $V(s)$ on top of `BcPolicyV2.core()` (`docs/phase-4b-rl-guide.md`),
- Optimize **5–30 step tactical encounter windows** via online PPO with KL-to-BC anchored to the Phase 4.2/4.3 Tactical Specialist,
- Directly reward encounter survival + XP/level progress and penalize deaths (breaking past C Borg's own ceiling on L1–3 casters, breeder swarms, `HAD_FOOD`, and `HAD_POISON_CURE` without deterministic combat overrides).
- *(Optional parallel track: Strategic PPO on the lightweight CPU `SkillPolicy` MLP, including promoting Word of Recall to a 16th learned skill.)*

---

## 5. Non-Negotiable Invariants & Checklist (`experiments-log.md` §1)

- **Build & MPS Mutex:** Check `./scripts/workspace-status.sh` before any `mvn compile`/`mvn test`, `./angband` rebuild, training job, or sweep.
- **No Causal-Confusion Features:** Never feed `prevAction`, `turn_frozen`, or `frozen_streak` into `BcPolicyV2`.
- **Training Hygiene:** Keep `--non-move-weight 1.0`, 32 lanes, EMA evaluation (`bc-ema-*.params`), never `Ctrl-C` `DaggerCollect`, and never use `DaggerFilter --drop-death-bursts` or `--caster-mult 2`.
- **Clean Filter Boundaries:** When training on `runs/tactical-data-v1` (pre-filtered on raw lives), always pass `--death-tail 0 --no-loop-filter --early-frac 0.0` to `BcTrain`.
- **Unconfounded A/B Sweeps:** Evaluate Phase 4.1 (`skill-v3` + Alchemy cure-poison), Phase 4.2 (`tactical-v1`), and Phase 4.3 (`tactical-dagger-r1`) on separate paired `n=200, seed=1` sweeps (`learned-pure-t0.8` + `learned-ready-t0.8`).
