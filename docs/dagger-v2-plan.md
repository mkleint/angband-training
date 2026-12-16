# Phase 4A: Borg-Oracle DAgger Plan (`BcPolicyV2`)

Created: 2026-12-14  
Base checkpoint: `runs/baselines/bc-v2.1-250m-20261212/` (frozen snapshot of `bc-20261212-111551` + `gear-20261212-111551` + `store-20261212-111551`)  
Offline pre-training corpus (read-only): `data/20261119-213357/` (22 GB, 244.5M decisions)  
DAgger rollout corpus (separate): `data-dagger/iter-01/`, `iter-02/`, ...

---

## 1. Motivation

Clean 250M BC v2.1 (`runs/bc-20261212-111551`, 49h50m, fixed `DeathTailFilter`, quality-gated early lanes, hunger status `stats=35`) reached `val loss 0.178` / `81.8%` exact action accuracy and `bc-only` `d_mean = 3.06` (`stuck 2.0%`, `starv 4.0%`, `caster 2.19`) in `runs/sweep-20261212-111551/comparison.txt`.

Pure offline BC is near the Borg trace accuracy ceiling while still suffering covariate shift:
- Out-of-distribution low-HP / poisoned / starving / early-caster recovery states.
- Low-temperature collapse (`t <= 0.8` attractor loops).

**Borg-Oracle DAgger** fixes this directly by rolling out `BcPolicyV2`, querying the built-in Borg in read-only oracle mode on the exact student-visited states, and fine-tuning on a 50/50 mix of aggregated DAgger traces and offline Borg replay traces.

---

## 2. Data & Checkpoint Safety Policy

- **`data/20261119-213357/` (22 GB)** is never modified. All DAgger rollouts live under `data-dagger/iter-NN/`.
- **`runs/baselines/bc-v2.1-250m-20261212/` (~100 MB, `chmod -R a-w`)** freezes the final `bc-122075.params`, `bc-ema-122075.params`, `gear-0016.params`, `store-0020.params`, `run.txt`, and `metrics.csv`.
- Every DAgger fine-tune writes to a fresh `--out runs/dagger-<timestamp>` using `--init-from` (initializing live weights and EMA from `bc-ema-*.params` with a fresh batch counter and cosine LR schedule), so the 50h base never needs retraining and each iteration takes ~2–4h.

---

## 3. Component Breakdown

### Step 1: C-Side Borg Oracle (`angband/src/`)
- New files: `src/borg/borg-oracle.h`, `src/borg/borg-oracle.c`.
- `src/main-headless.c`:
  - Add `-borgoracle` sub-option in agent mode.
  - Add `oracle` stdin command handled in `drive_agent()` without advancing game time.
  - Reply line: `ORCL <status> <nkeys> <qdir> <k0> <k1> ...\n`, where `<status>` is:
    - `OK`: clean command boundary (`borg_think()` produced keys).
    - `PROMPT`: mid-prompt screen (returns `ESCAPE` as safe recovery label).
    - `SKIP`: dead, resting/repeating, or Borg produced no keys / hit loop cap.
- Safeguards in `borg-oracle.c` & `borg-io.c`:
  - Lazily call `borg_init()` once `character_dungeon` is true without installing `inkey_hack`.
  - Save/restore `Rand_quick` and `Rand_value` around `borg_think()` (zero game RNG perturbation).
  - Suppress `borg_warning()` screen `msg()` writes (`borg_oracle_active` flag in `borg-io.c`) and clear `borg.status.save` so the oracle never mutates Row 0 or emits `^S`.
  - Feed Row 0 into `borg_parse()`, call `borg_notice_player()`, flush Borg key queue before and after, cap `while (!borg_think())` at 50 iterations.
- Verification:
  - JUnit 5 test asserting byte-identical snapshots across two same-seed games (with vs. without per-step `oracle` queries), plus `ItemActions.symbolize()` / `ActionCodec.encode()` validity checks.

### Step 2: Java-Side Rollout Collector (`DaggerCollect` + `TraceWriter`)
- `AngbandEnv.queryOracle()` + `AngbandEnv.OracleResult` (enabled via `-borgoracle` option).
- `TraceWriter`: writes standard v3 `.btr.zst` files (same `"BTRC"` header and record format as `borg-trace.c`, piped through `zstd -3`, plus `.progress` sidecar).
- `DaggerCollect`:
  - Runs parallel games on MPS using `BcPolicyV2` (optional `--gear-model` / `--store-model`).
  - Queries Borg oracle on every decision boundary.
  - Supports expert mixing `--beta` (execute Borg action with probability `beta`, student otherwise), multi-temperature workers (e.g., `1.0 / 0.7 / 0.5`), and stuck-loop unsticking (after `N = 15` turnless steps, execute 1 Borg action to unstick instead of recording 300 identical frames).
  - Writes `dagger-stats.txt` (student-vs-oracle agreement overall and under danger, prompt/skip rates, depth/class breakdown).

### Step 3: Training Pipeline Upgrades (`BcTrain` + `BatchLoader`)
- `BcTrain --init-from <dir|params>`: loads weights (preferring `bc-ema-*.params` for dirs) into both live weights and CPU EMA shadow weights, resetting `firstBatch = 0` so fine-tune warmup + cosine LR (`5e-5 -> 5e-6`, `--ema-decay 0.999`) runs cleanly.
- `BatchLoader` DAgger mixing lanes (`--dagger-dir DIR --dagger-frac 0.50`):
  - Dedicated lanes stream aggregated `data-dagger/` traces with **`DeathTailFilter` disabled** (the last 50 steps before a student death contain the Borg's emergency recovery labels).
  - Remaining lanes stream frozen offline Borg traces (`data/20261119-213357/`) with `DeathTailFilter(50)` + `BorgLoopFilter` + quality-gated early lanes as a replay anchor against catastrophic forgetting.
- Dual validation logging:
  - `val`: unchanged 10 held-out offline Borg files (monitors catastrophic forgetting).
  - `val_dagger`: 5–10% held-out DAgger files (monitors on-policy recovery accuracy).

---

## 4. Iterative Execution Schedule & Gates

| Iteration | Rollout Data | Expert Mix (`beta`) | Fine-Tune Budget | LR Schedule | Eval Sweep |
|---|---|---:|---:|---|---|
| Smoke | 100k | 0.20 | 1M | `5e-5 -> 5e-6` | Verify loss, no NaNs, `BcPlay` |
| Iter 1 | 2M (`iter-01`) | 0.20 | 15M (50/50 mix) | `5e-5 -> 5e-6` | 50 games (`bc-only`, `full-t1.0`, `t0.8`, `t0.5`) |
| Iter 2 | +2M (`iter-02`, 4M total) | 0.10 | 20M (50/50 mix) | `5e-5 -> 5e-6` | Paired 50 games |
| Iter 3 | +3M (`iter-03`, 7M total) | 0.00 | 25M (50/50 mix) | `5e-5 -> 5e-6` | Full 9-config sweep (60–100 games) |

### Target Success Criteria (before Phase 4B RL/AWR)
1. `bc-only` mean depth improves clearly over `3.06` (target: `4.5–6.0+` random classes), with caster depth breaking well past `2.2` toward `3.5–5.0+`.
2. Temperature collapse cured: `t=0.8` and `t=0.5` match or beat `t=1.0` without spiking `stuck%` or `starv%`.
3. Offline Borg `val` loss stays within `+0.01–0.02` of `0.178` (no catastrophic forgetting of deeper dungeon play).
