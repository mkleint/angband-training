# Current Project State (`STATE.md`)

Last updated: 2026-12-28 (keep under 50 lines; overwrite as focus shifts — permanent history goes in `docs/experiments-log.md`).

## Active Phase: Auxiliary Pack/Store Hardening (`InvenScorer` + Gear/Store v2.2) → Phase 4B RL Prep

- **Where Behavior Cloning / DAgger stands (Phase 4A Complete):**
  - Offline BC anchor: `runs/bc-20261212-111551` (`BcPolicyV2.1`, 250M Borg decisions, `avg_d = 3.02` on 100 random games with Dec 19 helpers; `5.99` @ `t=0.8` on 100 `--fixed` Warriors).
  - Phase 4A Borg-Oracle DAgger saturated at Iteration 2 (`40.66% → 40.65%` burst-entry Borg agreement):
    - **Random-class overall & `t=0.8` champion:** `runs/dagger-m03-r1a` (`avg_d = 3.26`, `full-t0.8 = 3.50`, Wilcoxon `p = 0.016`, `starv = 1%`).
    - **Random-class `t=1.0` champion:** `runs/dagger-m04-m04d` (`full-t1.0 = 3.46`, `d>=5% = 27%`, chained from `r1a` on `iter-04-100p` only).
    - **`--fixed` Warrior champion:** `runs/dagger-m03-r1c` (`warrior-t0.8 = 6.80`, `d>=5% = 63%`, `clvl = 8.51`).
  - Decision: **Do NOT run Iteration-3 Borg-Oracle DAgger (`iter-05`).**

- **What is happening right now (2026-12-28):**
  - Built **Module C (`InvenScorer` / `--auto-inven`, commit `196b39a`)** in `angband.training.inven` (`runs/inven-20261227-232349`) alongside refreshed `runs/gear-20261228-081029` and `runs/store-20261228-083724`, plus local `BcPlay` integration (`BcPlay.java` dirty).
  - **Live sweep running on MPS:** `runs/sweep-20261228-212708` (`n=200`, `seed=1`, `--parallel 24`, model `runs/dagger-m03-r1a`, evaluating `full-t1.0`, `full-t0.8`, `full-t0.6` with `@GEAR@ + @INVEN@ + @STORE@`).

## Immediate Next Milestones

1. **Analyze `runs/sweep-20261228-212708` once complete** using `sweep-analyzer` (`/sweep compare` & `/sweep diagnose` against `runs/sweep-v22-r1a-random` / `matrix-m03/confirm-r1a`), specifically checking:
   - Whether `--auto-inven` + Dec 28 Gear/Store lifts `d_mean` / `d>=5%` without introducing drop/pack oscillation.
   - Whether single-visit repeated store `BUY` loops (`5×–15×` identical buys flagged in `matrix-m04` forensics) and deep starvation (`g54`) are resolved.
2. **If validated:** Commit dirty `BcPlay.java` + test updates in `angband-traning` (and `RF_SEASONAL` headless guard in `angband/`), log results in `docs/experiments-log.md`, and repoint `runs/champions/{gear,store,inven}`.
3. **Pivot to Phase 4B Outcome-Weighted Self-Play (`--rl-mode rest`):** Follow `docs/phase-4b-rl-guide.md`, initializing from `runs/champions/bc-random` (`dagger-m03-r1a`) with `t=0.8..0.9` self-play rollouts anchored by `data/20261119-213357` + `data-dagger/iter-04-100p`.
