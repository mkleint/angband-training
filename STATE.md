# Current Project State (`STATE.md`)

Last updated: 2026-12-30 (keep under 50 lines; overwrite as focus shifts — permanent history goes in `docs/experiments-log.md`).

## Active Phase: Floor Memory & Learned Skill Navigation (Phase 3.2 Complete → Phase 3.3 Word of Recall → Phase 4 RL)

- **Behavior Cloning / DAgger Anchor (Phase 4A Complete — Do NOT run `iter-05`):**
  - Offline BC anchor: `runs/bc-20261212-111551` (`3.79` @ `full-t1.0`, `d>=5% = 25.0%` on `n=200` with Dec 28 helpers).
  - Random-class DAgger champions: `runs/dagger-m03-r1a` (`bc-random`), `runs/dagger-m04-m04d` (`bc-random-t1`), `runs/dagger-m03-r1c` (`bc-warrior`).
  - Auxiliary v2.2 stack (`gear-20261228-081029` + `inven-20261227-232349` + `store-20261228-083724`): cured repeated single-visit store `BUY` loops (`0/30` recorded games).

- **Global Floor Memory & `SkillPolicy` v2 Status (`docs/floor-memory-and-skill-plan.md`):**
  - **Phases 1–3.1 (`2cb5162c9` C / `87406f9` Java — Champion `runs/champions/skill -> ../skill-v2-rw3.5`):** `198×66` `FloorMemory`, `NavExecutor`, non-linear `DiveReadiness`, `skill-v2-rw3.5` (`SAFE_REST` val recall `93.74%`, `8/8` probes).
  - **Phase 3.2 (Uncommitted — `runs/sweep-nav-minclvl-200`, `n=200, seed=1, t=0.8`):**
    - Added `level-transitions.txt` logging in `BcPlay`, navigation-only `eval-sweep.sh` presets, and smooth `DiveReadiness.minDescentLevel(d, cls) = floor(requiredLevel(d, cls))` across `LearnedNavPlanner`/`NavExecutor`/`RuleNavPlanner`/`BcPlay`.
    - **`learned-ready-t0.8`** hit new `t=0.8` high-water mark: **`3.13` depth** (`+0.25` vs Phase 3.1 `2.88`, `p=0.081`), **`d>=5% = 23.0%`** (`+5.0pp`, `p=0.076`), **`d>=10% = 8.0%`**, **`clvl 4.53`** (`+0.37`, `p_holm=0.034`), Hybrid `3.98`, `Fang 3.0%`, `Limit% 0.0%`.
    - Forensics uncovered two actionable deep-game/starvation gaps: (1) deep games (`40–46` at `d>=5`) rarely return to Town (`6–8`) and never Recall back to `maxDepth`, and (2) `NavExecutor` Guard 2 (`hpDropped`) paralyzes navigation on every starvation HP-drain tick (`food < 100`).

## Immediate Next Milestones

1. **Phase 3.3 — Bidirectional Word of Recall & Starvation-Tick Fix (Zero Retraining, `docs/floor-memory-and-skill-plan.md`):**
   - Stock 2 `Scroll of Word of Recall` starting at `maxDepth >= 4` (`StoreController` + `TownMemory`), wire Dungeon→Town & Town→`maxDepth` Recall + safe `isRecalling()` wait in `NavExecutor`, and ignore pure starvation HP-drain ticks in Guard 2.
2. **Phase 4 Short-Horizon Skill & Tactical RL (`docs/floor-memory-and-skill-plan.md`):**
   - **Strategic RL over `SkillPolicy`** (`~30–80` decisions/floor) to directly optimize depth/survival returns across Warrior vs Hybrid/Caster archetypes.
   - **Short-Horizon Tactical RL over `BcPolicyV2`** bounded to `5–25`-turn combat windows targeting L1–3 fragile Casters (`1.59–1.72` depth) and `HAD_FOOD`/`HAD_POISON_CURE` execution.
