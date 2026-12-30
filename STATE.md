# Current Project State (`STATE.md`)

Last updated: 2026-12-30 (keep under 50 lines; overwrite as focus shifts — permanent history goes in `docs/experiments-log.md`).

## Active Phase: Floor Memory & Learned Skill Navigation (Phase 3.1 Complete → Phase 4 Short-Horizon RL)

- **Behavior Cloning / DAgger Anchor (Phase 4A Complete — Do NOT run `iter-05`):**
  - Offline BC anchor: `runs/bc-20261212-111551` (`3.79` @ `full-t1.0`, `d>=5% = 25.0%` on `n=200` with Dec 28 helpers).
  - Random-class DAgger champions: `runs/dagger-m03-r1a` (`bc-random`), `runs/dagger-m04-m04d` (`bc-random-t1`), `runs/dagger-m03-r1c` (`bc-warrior`).
  - Auxiliary v2.2 stack (`gear-20261228-081029` + `inven-20261227-232349` + `store-20261228-083724`): cured repeated single-visit store `BUY` loops (`0/30` recorded games).

- **Global Floor Memory & `SkillPolicy` v2 Status (`docs/floor-memory-and-skill-plan.md`):**
  - **Phases 1–3 (`2cb5162c9` C / `e007d64`, `242b033`, `0fb068a` Java):** `198×66` `FloorMemory`, `NavExecutor` + 1-tick interrupts, and v1 hindsight `SkillPolicy`.
  - **Phase 3.1 (Complete — Champion `runs/champions/skill -> ../skill-v2-rw3.5`):**
    - Implemented non-linear `DiveReadiness` (class-fragility `clvl` curve decaying via $1/(1+(d/18)^2)$ + deep compression above `d=25` + `MHP` vs $14+8.5d^{0.85}$ + `SpellPanel` attack/detect/escape/heal unlocks + `CombatCalc`/AC/resist milestones + cached live `GearEvaluator.evaluateKitSurplus` + `lfDanger`; unique-kill tracking deferred to deeper `20–30+` play).
    - Extracted `runs/skill-data-v2` (`19.92M` train / `1.56M` val, `118` features, backward-compatible with 98-dim v1 checkpoints) and trained `runs/skill-v2-rw3.5` (`--rest-weight 3.5`, `SAFE_REST` val recall `81.0% → 93.74%`, **`8/8` CPU sanity probes PASS**).
    - Paired `n=200, seed=1, t=0.8` sweep (`runs/sweep-nav-phase31-200`) vs `full-t0.8` (`2.90`, `1:28:22`) & Phase 3 `learned-dive-t0.8` (`2.77`, `clvl 3.52`, `Fang 9.3%`):
      - **`v2-ready1.0-dive-t0.8`** (`r=1.0, +0.5/-0.25`): **`2.94` depth** (`p90 = 8.0`, `d>=5% = 18.5%`, Hybrid `3.78`), **`clvl 3.94`** (`+0.42` vs Phase 3, `p=0.030`), **`Fang` deaths `9.3% → 2.0%`** (`Fang+Grip` halved `16.3% → 8.0%`), **`SAFE_REST/g +58%`** (`12.28`), **`Stuck% 6.0% → 1.0%`** (`p_holm=0.0063`), **`Limit% 4.5% → 0.0%`** (`p_holm=0.0039`), **`Starv% 0.5%`**, **`39m39s` (`2.53×` faster)**.
      - **`v2-pure-t0.8`** (`r=0.0`): **`3.04` depth**, **`d>=10% = 8.0%`** (`+5.0pp` vs Phase 3, `p=0.041`), Warrior `7.09`, `clvl 4.05` (`Stuck% 6.5%`).

## Immediate Next Milestones

1. **Pivot to Phase 4 Short-Horizon Skill & Tactical RL (`docs/floor-memory-and-skill-plan.md`):**
   - **Strategic RL over `SkillPolicy`** (`runs/champions/skill`, `~30–80` decisions/floor at `2.5×` rollout speed) to directly optimize floor-progression/survival returns (and learn optimal Warrior vs Hybrid/Caster dive pacing without manual `readinessScale` tuning).
   - **Short-Horizon Tactical RL over `BcPolicyV2`** bounded to `5–25`-turn combat encounter windows targeting L1–3 fragile Casters (`1.62–1.86` depth) and `HAD_FOOD`/`HAD_POISON_CURE` execution.
