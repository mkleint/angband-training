# Current Project State (`STATE.md`)

Last updated: 2027-01-01 (keep under 50 lines; overwrite as focus shifts — permanent history goes in `docs/experiments-log.md`).

## Active Phase: Tactical Specialist `BcPolicyV2` — Phase 4.1 Implemented, Gate Failed (see `docs/tactical-specialist-plan.md`)

- **Behavior Cloning / DAgger Anchor (Phase 4A Complete — Do NOT run `iter-05`):**
  - Offline BC anchor: `runs/bc-20261212-111551` (`3.79` @ `full-t1.0`).
  - Random-class DAgger champions: `runs/dagger-m03-r1a` (`bc-random`), `runs/dagger-m04-m04d` (`bc-random-t1`), `runs/dagger-m03-r1c` (`bc-warrior`).
  - Auxiliary v2.2 stack (`gear-20261228-081029` + `inven-20261227-232349` + `store-20261228-083724`) fixed.

- **Phase 3.3 Bidirectional Word of Recall:** Done — Town→Deep and Deep→Town Recall active in `sweep-nav-recall-200` (`d>=10%` `6.5% → 10.5%` pure). `learned-dive-t0.8` regressed and is dropped from sweeps.

- **Phase 4.1 (Implemented 2026-12-31, GATE FAILED — `skill-v3` NOT promoted; champion stays `skill-v2-rw3.5`):**
  - `BreederCatalog` (23 `MULTIPLY` species, 6 poison), `FloorMemory.floorMaxBreeders` + `playerClosedDoor` quarantine, `LearnedNavPlanner.isBreederOutbreak` unmasking, `SkillFeatureEncoder` 118→120, alchemy `CAP_CURE_POISON` override. `runs/skill-data-v3` + `runs/skill-v3` (9/9 probes, val 0.4277/82.47%).
  - Paired `n=200, seed=1` gate (`runs/sweep-phase41-200` vs `sweep-nav-recall-200`): depth `3.06 → 2.64` pure (p=0.061) and `3.10 → 2.60` ready (p=0.075), ready `clvl` `4.45 → 3.87` (`p_holm=0.0146`), poison deaths unchanged (`14→18`, `17→18`), `Fang` deaths `1% → 6–7%`. Likely retraining variance of an equal-val checkpoint; perception/plumbing kept as Phase 4.2 prerequisites.

## Immediate Next Milestones

1. **Phase 4.2 fine-tune (`tactical-v1`) — extractor done:** `ObservationEncoder` 38→41 + `BcPolicyV2` widening (35/38→41), `BcTrain` `--val-dir` / `--extra-val-dir`, and `TacticalTraceExtractor` implemented; `runs/tactical-data-v1` cleanly extracted into 12 `train/` + 12 `val/` shards (4,308,579 unique / 4,773,287 written clips, 61.6% labeled; see `docs/experiments-log.md` §9.7). Next: fine-tune from `bc-random` vs `anchor-bc-v2.1` at `2e-5 → 2e-6` with `--val-dir runs/tactical-data-v1/val --extra-val-dir data/20261119-213357 --death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0 runs/tactical-data-v1/train`, then Gate 4.2 paired sweep with `skill-v2-rw3.5` as navigation champion.
2. **Phase 4.3 — On-Policy Tactical-Only DAgger** (`borg-oracle.c` hygiene + `DaggerCollect --nav-mode learned`, `contextSteps=8`).
3. **Phase 4.4 — Short-Horizon Tactical PPO** with KL-to-BC once the tactical specialist perceives breeders.
