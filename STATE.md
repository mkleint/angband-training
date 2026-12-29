# Current Project State (`STATE.md`)

Last updated: 2026-12-30 (keep under 50 lines; overwrite as focus shifts — permanent history goes in `docs/experiments-log.md`).

## Active Phase: Floor Memory & Learned Skill Navigation (Phase 3 Complete → Phase 3.1 Guardrails → Phase 4 RL)

- **Behavior Cloning / DAgger Anchor (Phase 4A Complete — Do NOT run `iter-05`):**
  - Offline BC anchor: `runs/bc-20261212-111551` (`3.79` @ `full-t1.0`, `d>=5% = 25.0%` on `n=200` with Dec 28 helpers).
  - Random-class DAgger champions: `runs/dagger-m03-r1a` (`bc-random`), `runs/dagger-m04-m04d` (`bc-random-t1`), `runs/dagger-m03-r1c` (`bc-warrior`).
  - Auxiliary v2.2 stack (`gear-20261228-081029` + `inven-20261227-232349` + `store-20261228-083724`): cured repeated single-visit store `BUY` loops (`0/30` recorded games); depth neutral vs Dec 19 helpers.

- **Global Floor Memory & `SkillPolicy` Status (`docs/floor-memory-and-skill-plan.md`):**
  - **Phase 1 (`2cb5162c9` C / `e007d64` Java):** Backward-compatible `panel` offset + `198×66` `FloorMemory` + multi-source BFS.
  - **Phase 2 (`242b033`):** `NavExecutor` + `RuleNavPlanner` (`--nav-mode {off,unstick,rule-hybrid}`); `sweep-nav-phase2-100` (`n=100`): `nav-off 2.90`, `nav-unstick 3.15`, `nav-hybrid 2.46` (`3.35×` faster).
  - **Phase 3 (Complete):** Extracted `runs/skill-data-v1` (`14.06M` train / `1.09M` val hindsight examples), trained `runs/skill-20261229-201308` (`val_acc = 83.10%`, `val_loss = 0.4174`), wired `LearnedNavPlanner` (`--nav-mode learned`), and completed `runs/sweep-nav-phase3-100` (`n=300, seed=1, t=0.8`):
    - `learned-dive-t0.8` (`+1.0 / -0.5` stair bias): **`2.74` depth** (`d>=5% = 15.3%`, `+5.7pp` vs `learned-base`, Holm `p=0.0322`; Warrior `6.94`).
    - Paired `n=200` vs `sweep-20261228-212708/full-t0.8` (`2.90`): **`2.82×` faster wall-clock** (`471s → 167s/g`), **`4.6×` depth/1k actions**, **`50k` action-limit `4.5% → 0.0%`** (`p=0.0039`), **`stuck% 6.0% → 2.0%`**, depth statistically tied (`2.90 → 2.77`, `70W/73L`, `p=0.89`), `clvl -0.56` (`p=0.021`, from cutting `110k → 27k` wandering turns).

## Immediate Next Milestones

1. **Phase 3.1 Non-Linear `DiveReadiness` & `SAFE_REST` Retraining (Option 1A — Agreed 2026-12-30):**
   - *Forensic correction:* All 49 `Fang`/`Grip` deaths in `learned-dive-t0.8` were on Dungeon Depth 1–2 (`depth:2` uniques) at `clvl 1–2`, confirming premature diving rather than a Town interrupt issue (`town% = 0.7%`). Unique-kill tracking deferred (only informative at `d >= 20–30`).
   - Implement `DiveReadiness` (non-linear class-aware early `clvl` curve decaying via $1/(1+(d/18)^2)$ + deep compression above `d=25` + MHP vs $14+8.5d^{0.85}$ + `SpellPanel` attack/escape/detect/heal unlocks + `CombatCalc`/AC/resist milestones + cached live `GearEvaluator` kit-surplus + `lfDanger`, with anti-stall escape valve when `frontierTiles == 0 && reachableLoot == 0`).
   - Add smooth HP/MP deficit & `DiveReadiness` features to `SkillFeatureEncoder` (keeping 98-dim v1 checkpoint compatibility), add stride-balanced `SAFE_REST` weighting in `SkillTrain`, re-extract `runs/skill-data-v2`, train `SkillPolicy` v2, and validate via paired `n=200, seed=1` sweep vs `full-t0.8` & `learned-dive-t0.8`.
2. **Phase 4 Short-Horizon Skill & Tactical RL:** Use the `~3×` faster rollout speed and compressed `~30–80` decisions/floor horizon to train strategic RL over `SkillPolicy` and bounded `5–25`-turn tactical combat RL over `BcPolicyV2`.
