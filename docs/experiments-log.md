# Angband Training Experiments Ledger

Last updated: 2026-12-30  
Related docs: [`floor-memory-and-skill-plan.md`](floor-memory-and-skill-plan.md) · [`bc-policy-v2-plan.md`](bc-policy-v2-plan.md) · [`dagger-v2-plan.md`](dagger-v2-plan.md) · [`gear-scorer-improvements.md`](gear-scorer-improvements.md) · [`phase-4b-rl-guide.md`](phase-4b-rl-guide.md)

This file is the single consolidated ledger of every major architecture, data-pipeline, auxiliary-module, DAgger, and RL experiment run in `angband-traning/`, including exact run directories, hyperparameters, paired sweep numbers, failure post-mortems, and rules to carry forward.

---

## 1. Reference Benchmarks & Current Best Checkpoints

| Role | Checkpoint / Corpus | Benchmark Scope | Best Config | `d_mean` | `d_p90` | `d_max` | `d>=5%` | `stuck%` | `starv%` | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Borg Oracle Ceiling** | `data/20261119-213357` (244.5M dec, 1,904 lives) | Offline C Borg (random classes) | Built-in Borg | **17.65** | **43.0** | **99** | — | — | — | Median depth `13.0` |
| **Legacy BC v1** | `runs/bc-20261120-150204` (1.88B dec, 7.7 ep) | 60 random (`sweep-20261204-102309`) | `full-leave+0.5` | 4.05 | 10.0 | 15 | — | 5.0% | 1.7% | 52.6% params in positional Flatten layers |
| **Frozen BC v2.1 Base** | `runs/bc-20261212-111551` (`baselines/bc-v2.1-250m-20261212/bc`) | 100 `--fixed` Warrior (`sweep-20261219-155353`) | `t0.8` / `t1.0` (+ Dec 19 helpers) | **5.99** / **5.78** | **12.2** / **13.0** | **26** / **20** | **48%** / **52%** | 6.0% / 2.0% | 6.0% / 8.0% | `val loss 0.178`, `81.8%` exact action acc |
| **Frozen BC v2.1 Base** | `runs/bc-20261212-111551` + Dec 19 helpers | 100 random (`runs/matrix-m03/eval-base-bc`, `seed=1`) | `full-t1.0` / `full-t0.8` | **3.30** / **2.75** | 8.0 / 7.0 | 18 / 20 | 22% / 14% | 5.0% / 5.0% | 4.0% / 5.0% | Suffers `-0.55` depth drop at `t=0.8` |
| **Current Best Gear** | `runs/gear-20261219-091824` | Held-out Borg swaps + live sweeps | `--auto-wield` (`margin 0.75`) | — | — | — | — | — | — | `val_acc 96.74%`, `val_wield_swap 86.58%`, `CombatCalc` blows/DPS |
| **Current Best Store** | `runs/store-20261219-091824` | Held-out Borg store sessions | `--leave-bias 0.0` | — | — | — | — | — | — | `val_acc 86.93%` (`buy 84.8%`, `sell 91.9%`, `leave 83.8%`) |
| **Best DAgger (Random Classes)** | `runs/dagger-m03-r1a` (fine-tuned on raw `iter-03-100p`) | 100 random (`runs/matrix-m03/confirm-r1a`, `seed=1`) | **`full-t0.8`** (`avg_d 3.26`) | **3.50** *(+0.75 vs `t0.8`, p=0.016)* | **9.1** | 15 *(23 @ t1.0)* | **23.0%** | 6.0% *(0% @ t1.0)* | **1.0%** | Still #1 overall (`avg_d 3.26` vs `m04d 3.24`) & #1 single-config random (`3.50`); Warriors `6.18` @ `t0.8` |
| **Best DAgger (Random `t=1.0`)** | `runs/dagger-m04-m04d` (chained from `r1a` on `iter-04-100p` only) | 100 random (`runs/matrix-m04/eval-m04d`, `seed=1`) | **`full-t1.0`** (`avg_d 3.24`) | **3.46** *(+0.16 vs base, +0.44 vs `r1a`)* | **9.0** | 15 | **27.0%** | **2.0%** | 5.0% *(7% @ t0.8)* | Highest `t=1.0` depth & `d>=5%` (`+12pp` vs `r1a`, `p=0.036`), lowest `val` drift (`+0.0023`); `t=0.8` dips to `3.02` |
| **Best DAgger (`--fixed` Warrior)** | `runs/dagger-m03-r1c` (raw `iter-03-100p` + `--danger-mult 1.4`) | 100 `--fixed` Warrior (`runs/matrix-m03/confirm-fixed-r1c`, `seed=1`) | **`warrior-t0.8`** / `warrior-t1.0` | **6.80** / **6.18** *(+0.87 / +0.53 vs base)* | **13.0** / 12.1 | **26** / 24 | **63%** / 54% | **5.0%** / 2.0% | 6.0% / 8.0% | All-time best Warrior checkpoint (`clvl 8.51`); also #3 random-class (`3.36` @ `t0.8`, `stuck 2%`) |

### Hard Rules & Lessons Learned ("Do Not Repeat")
1. **Never feed `prevAction`, `turn_frozen`, or `frozen_streak` into `BcPolicyV2`:** Causes severe causal-confusion copy loops (`stuck%` 30–78%) because `a_t == a_{t-1}` on ~80% of Borg steps.
2. **Never set `--non-move-weight > 1.0`:** Upweighting multi-key/non-move tokens (`2.5`) distorts sampling calibration (`R*` 40×, `T*` >100×, `<Esc>` spam). Keep `--non-move-weight 1.0`.
3. **Always train with `BorgLoopFilter`, `DeathTailFilter` (on offline lanes), 32 lanes, and CPU EMA (`bc-ema-*.params`):** Eliminates last-batch recency spikes and rest/tunnel/inscribe spam loops.
4. **Account for `nkeys=0` masked `contextSteps` when setting `--dagger-frac`—and keep `contextSteps=12`:** With `context=12` and `burst=12..24`, ~45% of records in DAgger files have `actionMask=0`. Stripping `contextSteps` (`ctx0`, `r2b`) costs `-0.40` depth across both `t=1.0` and `t=0.8` because live play runs on student-warmed LSTM hidden states. Sweet spot is **`0.20–0.28` raw (`~11–16%` effective)** at **`lr 1e-5 .. 2e-5`**.
5. **Always match `GearScorer` + `StorePolicy` versions across collection and paired evaluation:** Evaluating a model collected with Dec 19 helpers against older Dec 12 helpers (or vice versa) confounds BC policy gains with heavy-weapon/store bugs.
6. **Never stop `DaggerCollect` with `Ctrl-C` expecting usable traces:** `TraceWriter` buffers `1 MB` in RAM per worker without a JVM shutdown hook, leaving truncated `.zst` frames and `0B` files that crash `TraceReader.readHeader()`. Always stop cleanly via `--decisions`.
7. **Do not post-prune DAgger death-tails, step-0 180° reversals, or 2× upsample Casters (`r2a/c/d`):** `DaggerCollect`'s online filters (dropping Borg oscillations/granite tunneling and skipping `w/t` + housekeeping) are already sufficient. Post-hoc `--drop-death-bursts` deletes ~20% (`10.8k`) of valid Borg low-HP defenses (`t=0.8: 3.50 → 2.78`), `--drop-cold-uturns` removes genuine dead-end/oscillation turnaround corrections (`2.67`), and 2× Caster upsampling collapses Warrior melee depth (`7.09 → 4.27`).
8. **Keep wall-clock `RF_SEASONAL` monsters disabled in `-mheadless` (`angband/src/mon-make.c`):** Fixed via `headless_mode` (`game-world.c` / `main-headless.c` / `mon-make.c`); vanilla Angband otherwise spawns 100-HP `red-hatted elf` packs and 1,000-HP `Father Christmas` in Town on Dec 24–26 via `localtime()`.
9. **Do not pool stale off-policy Iteration-1 DAgger bursts when chaining Iteration-2 fine-tunes (`m04a/b/c` vs `m04d`), and do not run a 3rd Borg-Oracle DAgger iteration:** Because `contextSteps=12` couples bursts to the rollout policy's LSTM hidden states (and `iter-03` included `t=0.5` rollouts from `base-bc`), pooling `iter-03 + iter-04` degraded all three aggregated models (`avg_d 2.69–2.91`) despite higher `val_dagger` accuracy (`73.5–75.0%`), whereas chaining `r1a` on **fresh `iter-04` only** (`m04d`) reached `avg_d 3.24` (`t=1.0 = 3.46`, `d>=5% = 27%`). Meanwhile, flat student-vs-Borg entry agreement (`40.66% → 40.65%`) confirms Phase 4A oracle DAgger has saturated at `avg_d ~ 3.26`.

---

## 2. Phase 1–3: Offline Behavior Cloning (`BcPolicy` v1 → `BcPolicyV2.1`)

All offline BC models train on the read-only `data/20261119-213357/` v3 Borg corpus (22 GB, 173 `.btr.zst` files, 244.5M decisions, 2,069 lives).

| Date | Run / Checkpoint | Architecture & Key Settings | Eval Sweep | Outcome & What We Learned |
|---|---|---|---|---|
| 2026-11-20 | `bc-20261120-150204` | **BC v1 (`BcPolicy`, 7.10M params):** 2D CNN + 512 LSTM + 256 GRU decoder, 1.88B decisions (~7.7 epochs), constant `lr 3e-4`, `T=32` | `sweep-20261204-102309` (60 random) | **`d_mean 4.05`** (`bc-only 2.42`, Warriors `8.86`, Hybrids `4.48`, Casters `2.12`). Plateaued at `val loss ~0.16` (`82.9%` acc); 52.6% of weights sat in positional `Flatten → Linear` layers, smearing Row 0/23 into map tiles and bottlenecking multi-key spatial targeting. |
| 2026-12-04 | `bc-20261204-153126` | **BC v2 Exp 1 (`BcPolicyV2`):** Split Row-0 `msgNet`, CoordConv IMPALA ResNet `mapNet` + `cropNet`, order-invariant attention `panelNet` + 48-slot `spellNet`, 768 LSTM, 512 cross-attending decoder; `50M` dec, **`prevAction` enabled**, **`nonMoveWeight=2.5, dangerMult=1.5`** | `sweep-20261205-070215` | **Failed live play (`d_mean 1.58`, `stuck 30–78%`, `starv 10–17%`)** despite `0.207` val loss and accurate `*p` targeting. Diagnosed **causal confusion** (`prevAction` copy shortcut) and **probability miscalibration** (`R*` 40×, `T*` >100×). Removed `prevAction`/`frozen_streak` and reset weights to `1.0 / 1.0`. |
| 2026-12-05 | `bc-20261205-132338` + `swa-40-48829` | **BC v2 Exp 2:** `50M` dec (250M cosine horizon, `lr 3e-4`, `16×64` lanes, no EMA, no `BorgLoopFilter`). Post-hoc **SWA average** of `bc-40000..48829` tested in `scratch/diag-v2/` | `sweep-20261206-065414` & `sweep-swa-quick` (60 random) | Raw `bc-48829` collapsed (`d_mean 1.23–1.32`, `T3` spam 12–35%) due to **last-800-batch recency variance** across 16 correlated lanes at `lr 2.74e-4` + time-advancing Borg rest/tunnel loops. **SWA (`swa-40-48829`) immediately jumped to `d_mean 3.08` (`bc-only 2.40`, `stuck 0%`)**, proving weight averaging + loop filtering were the missing pieces. |
| 2026-12-06 | `bc-20261206-164452` | **BC v2 Exp 3 (250M):** Added **`BorgLoopFilter`**, **CPU EMA (`0.9995`)**, **`32×64` lanes**, and `--early-frac 0.25` (`clvl<=8`) | `sweep-20261209-064141` (200 random) & `sweep-20261210-190731` (50 `--fixed`) | Reached `val loss 0.173` (`82.7%` acc) and **`6.00` `--fixed` Warrior depth** (`d_max 24`), but random-class `d_mean` dipped to **`2.76`** (`starv 8.0%`). Audit revealed two silent data bugs: (1) **`DeathTailFilter` dropped `0` deaths** across 250M steps (`isDead()` never appears in Borg traces—must trigger on mid-file `life` change), and (2) `early-lanes` sampled doomed L1–3 Borg splats and file-start lives. |
| 2026-12-11 | `bc-20261211-112511` | Intermediate check after `BcPlay` anti-oscillation hardening (`b37f563`, `ae37503`) | `sweep-20261211-220648` (50 `--fixed`, `seed=20`) | `--fixed` Warrior `full-t0.8` hit `4.52` (`d>=5% = 42%`), confirming live gear/store loop guards worked, while still motivating clean 250M retrain with fixed `DeathTailFilter` + `LifeIndex`. |
| 2026-12-12 | **`bc-20261212-111551`** *(Frozen v2.1 Baseline)* | **Clean 250M BC v2.1 (49h50m):** Fixed `DeathTailFilter(50)` on `life` transitions, **`LifeIndex` quality-gated early lanes** (`--early-frac 0.20 --early-max-lev 8 --early-min-depth 5`, keeping 59.1% qualifying lives), hunger feature (`stats=35`), `CHUNK=50M` | `sweep-20261212-111551` (50 random), `sweep-20261219-091824` (50 random), `sweep-20261219-155353` (100 `--fixed`) | **Production offline BC anchor.** `val loss 0.178` (`81.8%` acc). With Dec 12 helpers: `bc-only 3.06` (`stuck 2%`, `starv 4%`, Caster `2.19`). Once paired with upgraded Dec 19 helpers (`gear-20261219` + `store-20261219`), lifted to **`full-t1.0 = 3.64`** (50 random) / **`3.30`** (100 random) and **`5.99` @ `t=0.8` / `5.78` @ `t=1.0`** on 100 `--fixed` Warriors. Remaining weakness: **random-class temperature collapse at `t <= 0.8` (`3.30 → 2.75`)** and fragile L1–2 Casters (`~2.0`). |

---

## 3. Auxiliary Modules (`GearScorer` & `StorePolicy`) & `BcPlay` Runtime Fixes

Because rare multi-step equipment comparisons and store shopping transitions account for <1% of raw dungeon frames, `BcPlay` pairs `BcPolicyV2` with two dedicated supervised models plus deterministic runtime loop guards:

### 3.1 `GearScorer` (`angband.training.gear`)
- **`gear-20261212-111551` (Baseline v2.1):** `96.39%` overall pairwise acc, but only **`85.70%` on `val_wield_swap`** (1 in 7 slot-for-slot swaps disagreed with Borg). Caused **heavy-weapon blow collapse** in live games and DAgger (`autoWield` equipped a `30.0 lb Lance (2d8)` over a `1.2 lb Dagger (1d4)` 25× on an L1 Dwarf Warrior, collapsing melee blows/round to `1.0`).
- **`gear-20261219-091824` (`CombatCalc` + Mechanics Upgrade, [`gear-scorer-improvements.md`](gear-scorer-improvements.md)):**
  - Ported Angband 4.2's exact `calc_blows()` table, heavy-weapon penalty, marginal melee DPS features, bow/ammo matching, caster armor/glove/unblessed-edged mana encumbrance, burden speed-loss guards, and racial/class intrinsic resistance masks (`High-Elf SEE_INVIS`, `Gnome FREE_ACT`, `Kobold rPois`, etc.).
  - Result: `val_acc 96.74%`, **`val_wield_swap 86.58%`**, passed all sanity probes (`1.2 lb Dagger > 30 lb Lance` at `clvl 1`), and helped lift base BC random-class `full-t1.0` from **`2.66 → 3.64`** (`sweep-20261212-111551` vs `sweep-20261219-091824`, identical 50 seeds).

### 3.2 `StorePolicy` / `StoreController` (`angband.training.store`)
- Progressed through `store-20261203-101519` → `store-20261210-140759` (audited for selling CLW potions / over-buying torches) → `store-20261212-111551` → **`store-20261219-091824`** (`val_loss 0.398`, `val_acc 86.93%`, `val_buy 84.8%`, `val_sell 91.9%`, `val_leave_post 83.8%`).

### 3.3 `BcPlay` & `ObservationEncoder` Upgrades (Dec 11 – Dec 20)
- **Anti-thrashing guards (`BcPlay.java`):** Per-slot auto-wield cooldown (20 actions), `recentlyRemovedKey` anti-ping-pong memory (250 actions), Necromancer darkness guard (never auto-wield lights on `CLASS_NECROMANCER`), low-fuel torch swap guard, turnless gear-block breaker (`MAX_CONSECUTIVE_GEAR_BLOCKS = 4`), and 120-action `recentStoreDoors` re-entry cooldown.
- **Level-feeling features (`stats 35 → 38`):** Added `LF_KNOWN`, `LF_DANGER`, and `LF_STUFF` in `StatusParser` / `ObservationEncoder`. `BcPolicyV2` transparently widens legacy 35-stat checkpoints (`wasWidenedFromLegacy35()`) with zeroed columns so fine-tunes learn floor-feeling cues without breaking base weights.

---

## 4. Phase 4A (Early Rounds): Pre-Matrix Borg-Oracle DAgger Experiments

Built C-side zero-RNG-perturbation `-borgoracle` (`angband/src/borg/borg-oracle.c`) + Java `DaggerCollect` / `TraceWriter`. Before the systematic `matrix-m03` design, four exploratory DAgger iterations were run (all evaluated on 50 random games, `seed=1`, with **older Dec 12 helpers**):

| Run ID | Collection Setup (`data-dagger/`) | Training Setup (`runs/dagger-*`) | Eval (`full-t1.0` / `t0.7` / `t0.5`, `bc-only`) | Diagnosis & Post-Mortem |
|---|---|---|---|---|
| **`dagger-iter-01`** | Per-step oracle queries (`iter-01`) | `--dagger-frac 0.50`, `--lr 5e-5 → 5e-6`, `15M` dec | `1.32` / `1.54` *(t0.8)* / `1.36`, `bc-only 1.46` (`starv 22–38%`, `t0.0 stuck 52%` in `sweep-20261215-125805`) | **Catastrophic collapse.** `50%` DAgger mix at `lr 5e-5` overwrote offline Borg priors; single-step mid-prompt/town oracle labels caused severe distribution clash with `StoreController` / `autoWield`. Led to **Dungeon-Only Contiguous Burst DAgger** with mandatory helpers. |
| **`dagger-iter-01-burst`** | `1.5M` rec, `burst 32..48`, **`ctx=0`**, `probe=0.025` (76% probe / 24% danger+stuck+osc), `49k` bursts (mean `30.6` steps) | `--dagger-frac 0.20` *(20% eff.)*, `--lr 2e-5 → 2e-6`, `10M` dec | **`3.24`** / `2.82` / `2.80`, `bc-only 2.32` (`Warrior 7.17`, `Hybrid 4.00`, `stuck 0%` @ `t1.0`) | **First positive `full-t1.0` lift over Dec 12 baseline (`3.24` vs `2.66`)!** High probe share (76%) + full 20% effective gradient dose worked at `t=1.0`, though `t=0.7/0.5` didn't beat baseline `t=0.7` (`3.04`). |
| **`dagger-iter-02-burst`** | `+1.5M` rec (`3.0M` total with `iter-01-burst`), `burst 32..48`, `ctx=0`, skipped `12.5k` gear `w/t` | `--dagger-frac 0.25` *(25% eff.)*, `--lr 2e-5 → 2e-6`, `15M` dec | `2.42` / `2.56` / `2.24`, `bc-only 2.64` | **Regressed.** `val_dagger` hit `0.181` (easy long Borg bursts dominated by Borg's own trajectory rather than student states), while `25%` mix × `15M` steps shifted `t=1.0` priors too far. |
| **`dagger-iter-01-ctx`** | `1.0M` labeled + `809k` context (`1.81M` raw), `burst 12..24` (mean `10.4`), **`context=12`**, `probe=0.004` (42% probe / 58% danger+stuck+osc), collection `d_mean = 4.5` | `--dagger-frac 0.12` *(only ~6.8% eff.!)*, `--lr 1e-5 → 1e-6`, `10M` dec | `2.44` / `2.86` / `2.52`, `bc-only 2.64` (`Caster 2.50` @ `t0.5`) | **Severely under-dosed + noisy.** Because 44.7% of records in `ctx=12` files have `actionMask=0`, `--dagger-frac 0.12` delivered only **~6.8% effective labeled updates** (`~680k` steps total), while 9.2% of bursts were cold-handoff 180° U-turns and 4.9% were doomed death tails. |

---

## 5. Phase 4B (Exploratory): Early Self-Play RL Trials (AWR & ReST)

Tested outcome-weighted fine-tuning from `baselines/bc-v2.1-250m-20261212/bc` (`stats=38`) using `data-rl/iter-01` self-play rollouts mixed with offline Borg replay (`10M` decisions, `lr 1e-5 → 1e-6`, evaluated on 50 random games with Dec 19 helpers):

| Run ID | RL Mode & Key Hyperparameters | `bc-only` | `full-t1.0` | `full-t0.7` | `full-t0.5` | Takeaway |
|---|---|---:|---:|---:|---:|---|
| **`rl-iter-01-awr`** | `--rl-mode awr --selfplay-frac 0.25 --awr-beta 1.5 --awr-max-weight 5.0 --value-lr 3e-4` | 2.38 | 2.38 | 2.32 | 2.28 | Regressed vs. Dec 19 base BC (`3.64` @ `t1.0`). High `0.25` self-play fraction reinforced noisy L1–3 student trajectories before DAgger cured basic OOD recovery. |
| **`rl-iter-01-rest`** | `--rl-mode rest --selfplay-frac 0.15` (filtered top-outcome self-play + 85% Borg anchor) | 2.74 | 2.34 | **3.32** (`d>=5% 28%`, **Caster `2.58`**, Hybrid `4.22`) | 2.18 | Interesting **`t=0.7` Caster/Hybrid signal** (`3.32` vs base `3.12`, Casters `2.58` vs `1.73`), but hurt Warrior `full-t1.0` (`3.33` vs `9.00`). Confirms [`phase-4b-rl-guide.md`](phase-4b-rl-guide.md): lock in a solid Phase 4A DAgger checkpoint first before RL/ReST. |

---

## 6. Systematic DAgger Campaign: `iter-03-100p` & Orthogonal Matrix (`matrix-m03`)

### 6.1 Collection Corpus: `data-dagger/iter-03-100p`
Collected with 100 parallel games (`scripts/collect-dagger-100.sh`) using **`bc-20261212-111551` + `gear-20261219-091824` + `store-20261219-091824`** (`burst=12..24, context=12, probe=0.004, cooldown=30, unstick=12, cap=4000/game, temps=[1.0,0.8,0.7,0.6,0.5]`):
- **Scale:** `3,488` games (`44h 47m`, `41.6M` game actions) → **`2,000,025` labeled Borg records + `1,647,131` student context records = `3,647,156` raw records** (`54.8%` labeled) across **`190,704` flushed bursts** (mean `10.5` steps).
- **Collection gameplay:** `d_mean = 4.3` (`best 29`), `clvl mean 5.6` (`best 24`), outcomes `{died=3070, stuck=143, limit=140, target=100, cap=30, crashed=5}`.
- **Triggers & Oracle Agreement:** `probe 86,463 (45.3%)`, `danger 59,233 (31.1%)`, `oscillate 28,933 (15.2%)`, `stuck 27,110 (14.2%)`; student-vs-Borg entry agreement **`40.66%` overall / `50.09%` in danger**.

### 6.2 Selection Funnel (`scripts/run-dagger-matrix.sh`)
- **Gate 1 (`metrics.csv`):** Offline Borg `val` loss drift must stay `<= +0.012` (prevents catastrophic forgetting).
- **Gate 2 (Fast Paired Screen):** **100 paired random-class games** (`--seed 1`, `--parallel 24`: 11 Warriors, 37 Hybrids, 52 Casters) at **`full-t1.0`** and **`full-t0.8`** using matching **`gear-20261219-091824` + `store-20261219-091824`**, ranked by composite `avg_d = mean(t1.0_d, t0.8_d)` and paired Wilcoxon signed-rank test against `base-bc`.
- **Gate 3 (`--round confirm`):** Multi-temperature random-class + 100-game `--fixed` Human Warrior confirmation on top winners.

### 6.3 Round 1 Results: Training Hyperparameters on Raw `iter-03-100p` (Completed)

| Candidate | Recipe (`--dagger-frac` *eff.*, `lr`, `decisions`, `danger`, `early`) | Gate 1: `val` *(drift)* / `dag_acc` | `t=1.0` `d_mean` *(Δbase, p)* | `t=1.0` W / H / C (`d>=5%`, `stk%`) | **`t=0.8` `d_mean` *(Δbase, p)*** | `t=0.8` W / H / C (`d>=5%`, `stk%`, `strv%`) | **`avg_d`** |
|---|---|---|---:|---|---:|---|---:|
| **`base-bc`** | `bc-20261212-111551` (anchor) | `0.1780 (+0.0000)` / — | **3.30** *(—)* | 7.91 / 3.65 / 2.08 (`22%`, `5%`) | 2.75 *(—)* | 7.09 / 2.65 / 1.90 (`14%`, `5%`, `5%`) | 3.02 |
| **`r1a`** *(R1 Winner)* | `0.20` *(~11%)*, `1e-5→1e-6`, `12M`, `d=1.0`, `e=0.20` | **PASS** `0.1853 (+0.0041)` / `72.8%` | 3.02 *(-0.28, p=0.58)* | 6.55 / 3.41 / 2.00 (`15%`, **`0%`**) | **3.50 *(+0.75, p=0.016)*** | **7.09 / 4.30 / 2.17 (`23%`, `6%`, `1%`)** | **3.26** |
| **`r1c`** | `0.24` *(~13%)*, `1.5e-5→1.5e-6`, `12M`, **`d=1.4`**, `e=0.20` | **PASS** `0.1863 (+0.0051)` / `73.2%` | 3.02 *(-0.28, p=0.64)* | 6.09 / 3.38 / 2.12 (`17%`, `2%`) | **3.36** *(+0.61, p=0.090)* | 4.36 / **4.41** / 2.40 (`18%`, **`2%`**, `5%`) | **3.19** |
| **`r1b`** | `0.28` *(~15%)*, `2e-5→2e-6`, `15M`, `d=1.0`, `e=0.20` | **PASS** `0.1869 (+0.0057)` / `74.0%` | **3.24** *(-0.06, p=0.80)* | 7.36 / 3.41 / **2.25** (`23%`, `1%`) | 3.04 *(+0.29, p=0.13)* | 6.91 / 3.78 / 1.69 (`17%`, `6%`, `2%`) | 3.14 |
| **`r1d`** | `0.24` *(~13%)*, `1.5e-5→1.5e-6`, `12M`, `d=1.0`, **`e=0.35`** | **PASS** `0.1870 (+0.0058)` / `73.4%` | 2.75 *(-0.55, p=0.13)* | 5.36 / 3.27 / 1.83 (`13%`, `1%`) | 3.04 *(+0.29, p=0.38)* | 5.18 / 3.05 / **2.58** (`16%`, `5%`, `4%`) | 2.90 |

#### Key Findings from Round 1
1. **`t=0.8` temperature collapse is solved by gentle-LR DAgger (`r1a`):** Base BC loses `-0.55` depth going from `t=1.0 → t=0.8` (`3.30 → 2.75`). **`r1a` reverses the curve (`3.02 → 3.50`)**, achieving a **statistically significant `+0.75` paired gain at `t=0.8` (`Wilcoxon p = 0.0158`)**, cutting starvation **`5.0% → 1.0%`**, raising `d>=5%` **`14% → 23%`**, raising `clvl` **`3.77 → 4.77`**, lifting Hybrids **`2.65 → 4.30` (`+1.65`)** and Casters **`1.90 → 2.17`** with **zero Warrior loss (`7.09 → 7.09`)**, and beating `base-bc @ t=1.0` (`3.50 > 3.30`).
2. **Clear mechanistic trade-offs on the other axes:**
   - **`--danger-mult 1.4` (`r1c`)** slashed `t=0.8` `stuck%` to **`2.0%`** and lifted Hybrids (`4.41`) + Casters (`2.40`). *(The apparent `4.36` Warrior dip in Gate 2 was pure `n=11` subsample variance—in Gate 3's 100-game `--fixed` Warrior sweep, `r1c` actually hit **`6.80` @ `t=0.8` and `6.18` @ `t=1.0`**, setting the all-time Warrior record!)*
   - **`--early-frac 0.35` (`r1d`)** produced the highest Caster depth in any run (**`2.58` at `t=0.8`**, `+0.68` over base!), but starved offline lanes of `clvl > 8` Borg examples, capping Warrior depth (`5.18`).
   - **Higher dose/LR (`r1b`)** best preserved `t=1.0` (`3.24`, `d>=5% 23%`, Caster `2.25`, `stuck 1%`), with smaller `t=0.8` gain (`3.04`).

---

### 6.4 Round 2: Offline Data Filtering & Massaging (`DaggerFilter`)

Built `angband.training.bc.DaggerFilter` (`scripts/filter-dagger.sh`) to post-process `data-dagger/iter-03-100p` (`190,704` bursts, `3,404` dungeon lives: `32` survived-cap, `2,856` ended-doomed) into four derived datasets in ~15–29s each, inheriting **`r1a`** (`--dagger-frac 0.20`, `lr 1e-5 → 1e-6`, `12M` decisions, `danger 1.0`, `early 0.20`):

| Derived Dataset | Filter Rules Applied | Bursts Out *(Unique + Upsampled)* | Labeled / Context Out *(Labeled %)* | Class Share Out (W / H / C) | What It Removes / Tests |
|---|---|---|---|---|---|
| *(raw `iter-03-100p`)* | None | `190,704` | `2.00M` / `1.65M` (`54.8%`) | `16.6% / 49.7% / 33.7%` | Baseline Round-1 corpus (`r1a`) |
| **`iter-03-100p-survived`** | `--drop-death-bursts --min-burst-len 4` *(preserves tactical 1–3 step `q/r/E/m/p/u/z/a/</>` rescues)* | `171,246` (`89.8%`) | `1.95M` / `1.57M` (`55.4%`) | `17.3% / 52.0% / 30.7%` | Dropped **`9,848 (5.2%)` doomed death-tail bursts** + **`9,610 (5.0%)` trivial walk micro-bursts** |
| **`iter-03-100p-ctx0`** | `--max-context 0` *(strips `nkeys=0` frames; `--dagger-frac` scaled `0.20 → 0.11` via `×0.548`)* | `190,704` (`100%`) | `2.00M` / `0` (`100.0%`) | `16.6% / 49.7% / 33.7%` | Clean A/B test of off-policy student LSTM warm-up vs. hard LSTM reset at burst entry |
| **`iter-03-100p-denoised`** | `survived` + `--drop-cold-uturns --max-rest-frac 0.50` | `152,172` (`79.8%`) | `1.73M` / `1.35M` (`56.2%`) | `16.9% / 51.7% / 31.4%` | Also dropped **`18,089 (9.5%)` non-danger cold-handoff 180° U-turns** + `985 (0.5%)` idle rest bursts |
| **`iter-03-100p-caster2x`** | `denoised` + `--caster-mult 2` *(train files only; `val_dagger` left `1×` unweighted)* | `194,154` (`152k + 42k`) | `2.20M` / `1.74M` (`55.8%`) | `13.3% / 40.5% /` **`46.2%`** | Lifts Caster burst share `31.4% → 46.2%` to match random-class evaluation share (`52%` Casters) |

#### Round 2 Clean Paired Results (Completed 2026-12-24, `0` seasonal spawns, `n=100, seed=1`)

*(Note: An initial overnight Gate-2 pass on Dec 24 hit vanilla Angband's Dec 24–26 `RF_SEASONAL` Town spawns—45–57% deaths to 100-HP `red-hatted elves`. After gating `RF_SEASONAL` behind `!headless_mode` in `angband/src/mon-make.c` + `main-headless.c`, `r2b`, `r2c`, and `r2d` were cleanly re-evaluated with `--eval-only --force`, verified `0` seasonal spawns and `0.0%` town deaths across all 800 games.)*

| Candidate | Dataset & `--dagger-frac` | Gate 1: `val` *(drift)* / `dag_acc` | `t=1.0` `d_mean` *(Δbase, p)* | `t=1.0` W / H / C (`d>=5%`, `stk%`) | **`t=0.8` `d_mean` *(Δbase, Δr1a)*** | `t=0.8` W / H / C (`d>=5%`, `stk%`, `strv%`) | **`avg_d`** |
|---|---|---|---|---:|---|---:|---:|
| **`base-bc`** | *(anchor)* | `0.1780 (+0.0000)` / — | **3.30** *(—)* | 7.91 / 3.65 / 2.08 (`22%`, `5%`) | 2.75 *(—, -0.75)* | 7.09 / 2.65 / 1.90 (`14%`, `5%`, `5%`) | 3.02 |
| **`r1a`** *(R1 & Overall Winner)* | raw `iter-03-100p`, `0.20` | **PASS** `0.1853 (+0.0041)` / `72.8%` | **3.02** *(-0.28, p=0.58)* | 6.55 / 3.41 / **2.00** (`15%`, **`0%`**) | **3.50 *(+0.75, —)*** | **7.09 / 4.30 / 2.17 (`23%`, `6%`, `1%`)** | **3.26** |
| **`r2b-ctx0`** | `iter-03-100p-ctx0`, `0.11` | **PASS** **`0.1840 (+0.0028)`** / **`75.6%`** | 2.62 *(-0.68, p=0.26)* | 6.18 / 2.89 / 1.67 (`14%`, `6%`) | 3.10 *(+0.35, -0.40)* | 6.36 / 3.68 / 2.00 (`18%`, **`1%`**, `5%`) | 2.86 |
| **`r2d-caster2x`** | `iter-03-100p-caster2x`, `0.20` | **PASS** `0.1849 (+0.0037)` / `74.5%` | 2.62 *(-0.68, p=0.08)* | 4.18 / 3.38 / 1.75 (`11%`, `1%`) | 3.10 *(+0.35, -0.40)* | 4.27 / **4.46** / 1.88 (`17%`, `4%`, `2%`) | 2.86 |
| **`r2a-survived`** | `iter-03-100p-survived`, `0.20` | **PASS** `0.1860 (+0.0048)` / `72.7%` | 2.92 *(-0.38, p=0.22)* | 6.18 / 3.51 / 1.81 (`17%`, **`0%`**) | 2.78 *(+0.03, -0.72)* | 6.55 / 2.92 / 1.88 (`13%`, `2%`, `3%`) | 2.85 |
| **`r2c-denoised`** | `iter-03-100p-denoised`, `0.20` | **PASS** `0.1851 (+0.0039)` / `69.5%` | 2.89 *(-0.41, p=0.38)* | 6.55 / 3.57 / 1.63 (`18%`, `4%`) | 2.67 *(-0.08, -0.83)* | 5.73 / 2.68 / 2.02 (`13%`, `3%`, `6%`) | 2.78 |

#### Conclusions from the Complete 8-Run Matrix (`Round 1 + Round 2`)
1. **Unfiltered `iter-03-100p` (`r1a`, followed by `r1c` and `r1b`) wins cleanly over all four Round-2 data-massaging variants:** `DaggerCollect`'s built-in online burst filters (dropping Borg oscillations & granite-tunnel spam, skipping `w/t` gear clashes & Borg housekeeping) already capture the clean signal; additional offline pruning or reweighting removes real corrective demonstrations.
2. **`contextSteps=12` is proven essential (`r1a` vs `r2b-ctx0`: `+0.40` depth at both `t=1.0` and `t=0.8`):** Although `ctx0` achieved the highest offline `val_dagger` accuracy (`75.6%`) on freshly zeroed LSTM states, live inference runs on student-warmed LSTM states `(h, c)`. Prepending 12 masked student context frames (`actionMask=0`) lifted `t=1.0` from `2.62 → 3.02` and `t=0.8` from `3.10 → 3.50` *(note: `ctx0` did achieve `1.0%` `stuck%` at `t=0.8`)*.
3. **Near-death emergency bursts must NOT be pruned (`r1a` vs `r2a-survived`: `3.50 → 2.78` at `t=0.8`):** Dropping final bursts of dead lives deleted `10,786` (`20%`) of danger bursts—including valid 24-step Borg low-HP defenses where *the student* died afterward during the 15-step solo `dangerCooldown`.
4. **Step-0 180° reversals contain real turnaround corrections (`r2c-denoised`: `2.67` at `t=0.8`, Wilcoxon `p=0.035` worse than `r1a`):** When the student walks into a dead-end, bad room, or oscillation trap (`56k` stuck+oscillation triggers in `iter-03-100p`), turning around 180° is often the exact corrective action the student needs to learn.
5. **2× Caster upsampling (`r2d-caster2x`) boosted Hybrids (`4.46`) but collapsed Warriors (`7.09 → 4.27`) without lifting Casters (`1.88`):** Fragile L1–2 Caster survival needs genuine tactical Iteration-2 data rather than duplicating existing L1 Caster bursts at the expense of Warrior melee priors.

---

### 6.5 Gate 3 Full Confirmation Sweep: `base-bc` vs `r1a` vs `r1c` (Completed 2026-12-26)

Ran `scripts/run-dagger-matrix.sh --round confirm --only r1a,r1c` (`runs/matrix-m03/confirm-summary/comparison.txt`: **1,800 games total**, `n=100` paired games per spec at `--seed 1`, `0` seasonal spawns):

| Spec (`n=100`, `seed=1`) | `base-bc` `d_mean` (`d>=5%`, `stk%`, `strv%`) | **`r1a` `d_mean` *(Δbase, W/L/T, p)*** (`d>=5%`, `stk%`, `strv%`) | **`r1c` `d_mean` *(Δbase, W/L/T, p)*** (`d>=5%`, `stk%`, `strv%`) | Class / Tail Notes |
|---|---|---|---|---|
| **Random `bc-only` (`t=1.0`)** | **2.79** (`12%`, `0%`, `2%`) | 2.44 *(-0.35, 30/35/35, p=0.35)* (`9%`, `2%`, `4%`) | 2.04 *(-0.75, 28/42/30, p=0.04)* (`5%`, `1%`, `8%`) | Expected: `iter-03` was collected *with* mandatory Gear & Store helpers |
| **Random `full-t1.0`** | **3.30** (`22%`, `5%`, `4%`) | 3.02 *(-0.28, 37/34/29, p=0.58)* (`15%`, **`0%`**, `5%`) | 3.02 *(-0.28, 34/37/29, p=0.64)* (`17%`, `2%`, `3%`) | Both eliminate/halve `t=1.0` stuck loops; statistically tied on Wilcoxon |
| **Random `full-t0.8`** | 2.75 (`14%`, `5%`, `5%`) | **3.50 *(+0.75, 41/26/33, p=0.016)*** (**`23%`**, `6%`, **`1%`**) | **3.36** *(+0.61, 39/28/33, p=0.090)* (`18%`, **`2%`**, `5%`) | **`r1a`**: `d_p90 9.1`, `clvl 4.77`; **`r1c`**: Hybrids `4.41`, Casters **`2.40`**, `stuck 2%` |
| **Random `full-t0.6`** | **3.05** (`19%`, `8%`, `2%`) | 2.89 *(-0.16, 42/31/27, p=0.71)* (`16%`, `12%`, **`1%`**) | 2.80 *(-0.25, 32/30/38, p=0.79)* (`17%`, **`8%`**, `2%`) | `r1a` wins more paired seeds (`42W/31L`, Caster `2.19`), but `t=0.6` raises `r1a` stuck% (`12%`) |
| **`--fixed` `warrior-t1.0`** | 5.65 (`52%`, `2%`, `9%`) | **5.77** *(+0.12, 44/45/11, p=0.85)* (`52%`, `2%`, **`4%`**) | **6.18 *(+0.53, 49/44/7, p=0.39)*** (**`54%`**, `2%`, `8%`) | **`r1a`** cuts Warrior starvation `9% → 4%`; **`r1c`** hits `d_max 24` |
| **`--fixed` `warrior-t0.8`** | 5.93 (`47%`, `6%`, `6%`) | **6.18** *(+0.25, 50/38/12, p=0.45)* (`52%`, `14%`, `5%`) | **6.80 *(+0.87, 57/37/6, p=0.135)*** (**`63%`**, **`5%`**, `6%`) | **`r1c` sets all-time Warrior record** (`d_med 5.0`, `d_p90 13.0`, `d_max 26`, `clvl 8.51`, `d>=5% +16 pts`) |

#### Gate 3 Conclusions
1. **Zero deep-Warrior regression — both `r1a` and `r1c` beat `base-bc` on 100-game `--fixed` Warriors at both `t=1.0` and `t=0.8`!**
2. **Finishing `r1c` overturned an `n=11` illusion:** `r1c` (`--danger-mult 1.4`) did *not* make Warriors timid—on `n=100` Warriors at `t=0.8`, `r1c` jumped **`5.93 → 6.80` (`+0.87`, `57W/37L/6T`, `d>=5%` `47% → 63%`)** while keeping `stuck%` at **`5.0%`** (vs `r1a`'s `14.0%`) and keeping random-class `full-t0.8` `stuck%` at **`2.0%`** with **Casters at `2.40` and Hybrids at `4.41`**.
3. **Complementary strengths of `r1a` and `r1c`:**
   - **`r1a`** is the strongest all-class random checkpoint (`full-t0.8 = 3.50, p=0.016, d>=5% = 23%, starv = 1%`, lowest offline `val` drift `+0.0041`), making it the cleanest primary rollout policy for **DAgger Iteration 2 (`iter-04-100p`)**.
   - **`r1c`** proves `--danger-mult 1.3–1.4` + `--dagger-frac 0.24` (`lr 1.5e-5`) dramatically improves deep Warrior survival (`6.80`) and low-temperature loop resistance (`2%` stuck), so both `r1a` and `r1c` training recipes should be run on aggregated `iter-03 + iter-04`.

---

## 7. DAgger Iteration 2: `iter-04-100p` & Matrix `matrix-m04` (Completed 2026-12-27)

### 7.1 Collection Corpus: `data-dagger/iter-04-100p`
Collected with 100 parallel games (`14h 44m`, `38.7M` game actions) rolling out **`runs/dagger-m03-r1a` + `gear-20261219-091824` + `store-20261219-091824`** on disjoint **`--seed 2002`** and centered temperatures **`temps=[1.0,0.9,0.8,0.7,0.6]`** (`burst=12..24, context=12, probe=0.004`):
- **Scale:** `3,462` games → **`2,000,031` labeled Borg records + `1,618,344` student context records = `3,618,375` raw records** (`55.3%` labeled, `38 rec/s`) across **`188,113` flushed bursts** (mean `10.6` steps; `8,892` osc & `1,611` tunnel dropped; `41,149` gear `w/t` & `29,640` housekeeping skipped).
- **Collection gameplay (`iter-04` vs `iter-03`):** `d_mean = 4.49` vs `4.32` (`p90 12` vs `11`, `best 29`), `clvl mean 5.7` vs `5.6` (`best 25`), `d>=5% = 31.2%` vs `30.9%`, `d>=10% = 14.4%` vs `13.2%`, `stuck = 3.61%` vs `4.10%`, outcomes `{died=3107, stuck=125, limit=110, target=100, cap=17, crashed=3}`.
- **Triggers & Oracle Agreement:** `probe 87,689 (41.8%)`, `danger 61,109 (29.2%)`, `stuck 40,591 (19.4%)`, `oscillate 20,189 (9.6%)`; oracle status `OK 97.6% / PROMPT 1.0% / SKIP 1.4%`. Crucially, **student-vs-Borg burst-entry agreement stayed flat** vs Iteration 1: **`40.65%` overall** (vs `40.66%`) and **`50.47%` in danger** (vs `50.09%`).

### 7.2 Iteration-2 Matrix Design & Paired Gate-2 Results (`runs/matrix-m04`)
`scripts/run-dagger-matrix.sh --round m04` tested a 4-candidate matrix crossing **initialization** (fresh `bc-20261212-111551` vs chained `dagger-m03-r1a`), **DAgger corpus** (aggregated `iter-03 + iter-04` vs on-policy `iter-04` only), and **`--danger-mult`** (`1.0` vs `1.25` / `1.4`), evaluated on the exact same `n=100, seed=1` paired random-class benchmark (`0` seasonal spawns across all 1,400 games, reusing clean `matrix-m03` anchors for `base-bc`, `r1a`, and `r1c`):

| Candidate | Init & DAgger Corpus (`--dagger-frac`, `lr`, `dec`, `danger`) | Gate 1: `val` *(drift)* / `dag_acc` | **`t=1.0` `d_mean` *(Δbase, Δr1a)*** | `t=1.0` W / H / C (`d>=5%`, `stk%`) | **`t=0.8` `d_mean` *(Δbase, Δr1a)*** | `t=0.8` W / H / C (`d>=5%`, `stk%`, `strv%`) | **`avg_d`** |
|---|---|---|---:|---|---:|---|---:|
| **`base-bc`** | `bc-20261212-111551` (anchor) | `0.1780 (+0.0000)` / — | 3.30 *(—, +0.28)* | 7.91 / 3.65 / 2.08 (`22%`, `5%`) | 2.75 *(—, -0.75)* | 7.09 / 2.65 / 1.90 (`14%`, `5%`, `5%`) | 3.02 |
| **`r1a`** *(Iter-1 & Overall Winner)* | `base-bc` + `iter-03` (`0.20`, `1e-5`, `12M`, `d=1.0`) | **PASS** `0.1853 (+0.0041)` / `72.8%` | 3.02 *(-0.28, —)* | 6.55 / 3.41 / 2.00 (`15%`, **`0%`**) | **3.50 *(+0.75, —)*** | 7.09 / **4.30** / 2.17 (**`23%`**, `6%`, **`1%`**) | **3.26** |
| **`m04d`** *(Best Iter-2 & Best `t=1.0`)* | **`r1a` + `iter-04` only** (`0.20`, `7e-6`, `10M`, `d=1.25`) | **PASS** **`0.1835 (+0.0023)`** / `71.7%` | **3.46 *(+0.16, +0.44)*** | 6.82 / **4.16** / **2.25** (**`27%`**, `2%`) | 3.02 *(+0.27, -0.48)* | 8.00 / 3.35 / 1.73 (`17%`, `6%`, `7%`) | **3.24** |
| **`r1c`** *(Iter-1 #2 & Warrior Champ)* | `base-bc` + `iter-03` (`0.24`, `1.5e-5`, `12M`, `d=1.4`) | **PASS** `0.1863 (+0.0051)` / `73.2%` | 3.02 *(-0.28, +0.00)* | 6.09 / 3.38 / 2.12 (`17%`, `2%`) | **3.36** *(+0.61, -0.14)* | 4.36 / **4.41** / **2.40** (`18%`, `2%`, `5%`) | **3.19** |
| **`m04b`** | `base-bc` + `iter-03+04` (`0.25`, `1.5e-5`, `16M`, `d=1.4`) | **PASS** `0.1850 (+0.0038)` / **`75.0%`** | 2.78 *(-0.52, -0.24)* | 6.82 / 3.19 / 1.63 (`15%`, **`0%`**) | 3.04 *(+0.29, -0.46)* | **8.09** / 3.14 / 1.90 (`17%`, **`1%`**, **`1%`**) | 2.91 |
| **`m04c`** | `r1a` + `iter-03+04` (`0.22`, `7e-6`, `12M`, `d=1.0`) | **PASS** `0.1849 (+0.0037)` / `74.7%` | 2.63 *(-0.67, -0.39)* | 5.73 / 3.14 / 1.62 (`14%`, `1%`) | 2.96 *(+0.21, -0.54)* | 5.82 / 3.16 / 2.21 (`15%`, `2%`, `2%`) | 2.79 |
| **`m04a`** | `base-bc` + `iter-03+04` (`0.24`, `1e-5`, `16M`, `d=1.0`) | **PASS** `0.1839 (+0.0027)` / `73.4%` | 2.61 *(-0.69, -0.41)* | 5.45 / 2.54 / 2.06 (`14%`, **`0%`**) | 2.78 *(+0.03, -0.72)* | 4.09 / 3.27 / 2.15 (`12%`, `10%`, `5%`) | 2.69 |

### 7.3 Post-Mortem & Saturation Diagnosis
1. **Did `matrix-m04` beat Round 1 (`matrix-m03`)? Not on composite `avg_d` or peak `t=0.8`, though `m04d` set a new `full-t1.0` high:**
   - **`r1a` remains #1 overall (`avg_d = 3.26` vs `m04d = 3.24`) and #1 single-config random-class checkpoint (`full-t0.8 = 3.50`, Wilcoxon `p=0.0158` vs `base-bc`, `starv = 1.0%`, `clvl = 4.77`).**
   - **`m04d` is the first DAgger model to exceed `base-bc` at `full-t1.0` (`3.46` vs `3.30`, and `+0.44` vs `r1a`'s `3.02`)**, achieving the campaign-best **`t=1.0` `d>=5%` (`27.0%`**, `+12.0 pp` over `r1a` at paired McNemar `p=0.0357`, `p_holm=0.0714`), `d_p90 = 9.0`, `clvl = 4.20`, lowest offline `val` drift (`0.1835, +0.0023`), and strongest `t=1.0` Hybrids (`4.16`) + Casters (`2.25`, tied with `r1b`). However, its overall paired depth gain at `t=1.0` is within noise (`38W/38L/24T` vs `r1a`, Wilcoxon `p=0.349`, `MDE80 = ±1.32`), and its `t=0.8` depth gave back `-0.48` vs `r1a` (`3.02` vs `3.50`, `29W/40L/31T`, `p=0.261`), with `t=0.8` Casters dipping (`2.17 → 1.73`), starvation rising (`1.0% → 7.0%`, `p=0.070`), and `ItemMiss/1k` increasing vs `base-bc` (`0.05 → 0.51`, `p<0.0001` Holm).
2. **Why `m04a/b/c` regressed (`avg_d 2.69–2.91`) while `m04d` (`3.24`) held up — off-policy `contextSteps` staleness:**
   - Look at the controlled pair **`m04c` vs `m04d`**: both initialized from `r1a`, both trained at `lr 7e-6 → 1e-6` for `10M–12M` decisions at `~19–22%` DAgger lane share. Adding `iter-03-100p` in `m04c` cost **`-0.45 avg_d`** (`2.79` vs `3.24`, and `-0.83` at `t=1.0`).
   - All three pooled `iter-03 + iter-04` runs (`m04a/b/c`) fit offline `val_dagger` *more* tightly (`73.5–75.0%` vs `r1a` `72.8%` and `m04d` `71.7%`), yet played worse live (`m04a` `t=0.8` `d>=5%` fell `23% → 12%`, `p=0.043`, `stuck 10%`; `m04c` exhibited 4 torch-swap oscillations; `m04b` raised `frozen%` `+0.65–0.87 pp`, Holm `p<0.041`, though its `--danger-mult 1.4` again delivered `1%` `stuck%` / `1%` `starv%` and `8.09` `n=11` Warrior depth at `t=0.8`). Re-training on `iter-03` (collected under `base-bc` including `t=0.5`) pulls `BcPolicyV2` back toward stale `base-bc` hidden-state trajectories and overfits frequent L1–2 failure states.
3. **Why Borg-Oracle DAgger has saturated at Iteration 2:**
   - Between `iter-03-100p` (rolled out from `base-bc`) and `iter-04-100p` (rolled out from `r1a`), collection `d_mean` moved only `4.32 → 4.49` and **oracle burst-entry agreement remained unchanged (`40.66% → 40.65%` overall, `50.09% → 50.47%` in danger)**. Because the C Borg plans deterministically over internal flow/danger grids while `BcPolicyV2` acts under partial screen/snapshot observability + stochastic sampling + external `GearScorer`/`StoreController` interventions, ~50–60% entry disagreement is an irreducible multi-modal / partial-observability floor rather than covariate shift.
4. **Subsystem red flag surfaced by `angband-sweep diagnose`:**
   - Every recorded shopping game across `eval-m04a/b/c/d` triggered **repeated identical store buys within a single store visit** (`max 5×–15×` identical `BUY` commands per visit), and several deep starvation deaths (e.g. `m04d` `t=0.8` `g54` at `d=10` with `229` store visits and `115` buys) show `StoreController` still burning gold/inventory slots on redundant items while failing to stock food.

---

## 8. Auxiliary Pack/Store v2.2 (`InvenScorer` Module C + `GearScorer` / `StorePolicy` v2.2) & Starvation/Poison Forensics (Completed 2026-12-29)

### 8.1 Auxiliary Checkpoints & Runtime Integration (Commits `196b39a`, `8b15cd0`)
Motivated by `matrix-m04`'s single-visit duplicate store-buy red flags (`5×–15×` identical `BUY`s per session) and pack clutter, we built **Module C (`InvenScorer` / `InvenEvaluator`, `--inven-model` + `--auto-inven`)** to score whole-pack composition and marginal item utility alongside refreshed Module A & B v2.2 checkpoints and `TownMemory` / `StoreController` equilibrium guards:
- **Module C (`runs/inven-20261227-232349`):** 20 epochs (`batch 1024, lr 1.5e-3`), `val_loss = 0.1869`, **`val_acc = 92.31%`** (`val_macro = 92.04%`: `drop 91.66%`, `swap 94.41%`, `pickup 81.33%`, `buy 96.53%`, `sat 91.69%`, `sell 90.73%`). Wired into `BcPlay` for passive essential-drop blocking (`adjustInvenAction`), active pack pruning/consumption (`autoPrunePack`), floor pickup (`autoPickup`), and Town dive gating (`blockTownDive` / `needsTownSuppliesBeforeDive`).
- **Module A v2.2 (`runs/gear-20261228-081029`, `gear-0019.params`):** `val_loss = 0.0866`, **`val_acc = 96.97%`**, **`val_wield_swap = 87.60%`** (up from `86.58%` in `gear-20261219-091824`), `val_buy_gear = 94.59%`, `val_same_kind = 95.25%` (adds two-slot gloves/ring coordination).
- **Module B v2.2 (`runs/store-20261228-083724`, `store-0015.params`):** Conditioned directly on `gear-20261228-081029` + `inven-20261227-232349` marginal scores; `val_loss = 0.2864` (down from `0.398`), **`val_acc = 90.93%`** (up from `86.93%`: `buy 88.45%`, `sell 94.37%`, `leave_post 88.84%`), paired with `StoreController` + `TownMemory` per-trip buy ceilings (`<= 4` per item, `< 6` food, `< 5` torches/oil), gold reserves, and mandatory survival buy overrides.
- **Starvation & Poison Death Forensics (`BcPlay.java`, `8b15cd0`):** Records final alive `EQUIP`/`INVEN`/`SPELLS` panels, recent 40 supply/store/prune events, recent 60 actions, and `DeathInventoryDiag` (`HAD_FOOD` / `HAD_FOOD_SPELL` / `NO_FOOD` / `HAD_POISON_CURE` / `NO_POISON_CURE` + `heal_items`) to `starvation-poison-deaths.txt` and `summary.txt`.

### 8.2 `n=200` Evaluation Sweeps & Paired Comparisons vs. Dec 19 Helpers (`seed=1`)
Evaluated both **`dagger-m03-r1a`** (`runs/sweep-20261228-212708`, `n=200, seed=1, fixed=0`; plus `runs/sweep-v22-r1a-warrior`, `n=100, fixed=1`) and offline **`base-bc`** (`runs/sweep-20261229-073922`, `baselines/bc-v2.1-250m-20261212/bc`, `n=200, seed=1, fixed=0`) with `@GEAR@ + @INVEN@ + @STORE@`:

| Sweep (`n=200, seed=1`) | BC Policy | Config | `d_mean ± sd` | `p90` / `Max` | `d>=5%` / `d>=10%` | W / H / C (`23/82/95`) | `clvl` | `Stuck%` | `Starv%` | `Poison%` | `Buys/1k` (`Buys/vis`) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`sweep-20261228-212708`** | `dagger-m03-r1a` | `full-t1.0` | `3.19 ± 3.58` | `8.0` / `19` | `17.5%` / `8.5%` | `7.00 / 3.38 / 2.11` | `4.21` | `4.0%` | `3.0%` | `4.5%` | `2.89 (0.51)` |
| | `dagger-m03-r1a` | `full-t0.8` | `2.90 ± 3.17` | `7.0` / `21` | `15.5%` / `4.0%` | `7.09 / 2.94 / 1.86` | `4.08` | `6.0%` | `2.0%` | `6.0%` | `2.68 (0.41)` |
| | `dagger-m03-r1a` | `full-t0.6` | `3.25 ± 2.96` | `8.0` / `16` | `20.0%` / `6.5%` | `7.09 / 3.27 / 2.29` | `4.70` | `12.5%` | `5.0%` | `9.0%` | `2.28 (0.44)` |
| **`sweep-20261229-073922`** | `base-bc` (`v2.1`) | **`full-t1.0`** | **`3.79 ± 4.19`** | **`11.0` / `26`** | **`25.0%` / `12.5%`** | **`8.13 / 3.88 / 2.65`** | **`4.59`** | **`2.0%`** | **`2.0%`** | `4.5%` | `2.39 (0.48)` |
| | `base-bc` (`v2.1`) | `full-t0.8` | `3.33 ± 3.81` | `9.0` / `27` | `20.5%` / `8.0%` | `6.57 / 3.62 / 2.31` | `4.36` | `4.5%` | `4.0%` | `5.0%` | `2.43 (0.48)` |
| | `base-bc` (`v2.1`) | `full-t0.6` | `3.23 ± 3.68` | `6.1` / `26` | `20.0%` / `6.0%` | `6.87 / 3.50 / 2.11` | `4.72` | `13.5%` | `4.0%` | `8.5%` | `2.08 (0.49)` |

#### Paired Statistical Comparisons (`angband-sweep compare`)

| Paired Comparison (`seed=1`) | Config (`n`) | Depth `A → B` | `ΔMean [95% CI]` | W/L/T | `MDE80` | Wilcoxon `p` (`p_holm`) | `Δd>=5% (p)` | `ΔStuck% (p)` | `ΔStarv% (p)` | Key Significant Shifts (`p < 0.05`) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **Dec 19 → Dec 28 Helpers on `r1a`** (`confirm-r1a` → `sweep-20261228`) | `full-t1.0` (`100`) | `3.02 → 3.26` | `+0.24 [-0.74,+1.22]` | `32/37/31` | `±1.40` | `0.813 (0.903)` | `+3.0pp (0.68)` | `+5.0pp (0.06)` | `-1.0pp (1.00)` | `Frozen% +1.14pp` (**HOLM** `0.0024`), `ItemMiss +0.36/1k` (**HOLM** `0.009`), `sec/g -133s` (**HOLM** `0.035`) |
| | `full-t0.8` (`100`) | `3.50 → 2.90` | `-0.60 [-1.43,+0.20]` | `34/38/28` | `±1.16` | `0.245 (0.736)` | `-8.0pp (0.17)` | `+0.0pp (1.00)` | `+1.0pp (1.00)` | `sec/g -548s` (**HOLM** `0.0003`), `Awld/1k +0.97` (`0.0012`) |
| | `full-t0.6` (`100`) | `2.89 → 3.16` | `+0.27 [-0.37,+0.92]` | `35/33/32` | `±0.93` | `0.452 (0.903)` | `+4.0pp (0.48)` | `-5.0pp (0.27)` | `+6.0pp (0.07)` | `sec/g -608s` (**HOLM** `0.0003`), `Buys/1k -2.17` (`0.0076`), `Buys/vis -0.22` (`0.0125`) |
| **Dec 19 → Dec 28 Helpers on `--fixed` Warrior `r1a`** (`confirm-fixed-r1a` → `sweep-v22-r1a-warrior`) | `warrior-t0.8` (`100`) | `6.18 → 6.72` | `+0.54 [-0.70,+1.78]` | `43/43/14` | `±1.74` | `0.417 (0.417)` | `+8.0pp (0.29)` | `-6.0pp (0.29)` | `+4.0pp (0.42)` | `Buys/vis -0.40` (`<0.0001`), `Buys/1k -1.81` (`0.0014`) |
| **Dec 19 → Dec 28 Helpers on `base-bc`** (`confirm-base-bc` → `sweep-20261229`) | `full-t1.0` (`100`) | `3.30 → 3.45` | `+0.15 [-0.76,+0.99]` | `39/32/29` | `±1.25` | `0.555 (1.000)` | `+3.0pp (0.68)` | `-2.0pp (0.73)` | `-3.0pp (0.38)` | `Buys/1k -1.75` (`0.0449`) |
| | `full-t0.8` (`100`) | `2.75 → 2.95` | `+0.20 [-0.54,+1.05]` | `33/31/36` | `±1.15` | `0.750 (1.000)` | `-1.0pp (1.00)` | `-2.0pp (0.73)` | `-3.0pp (0.45)` | `sec/g -209s` (`0.0279`), `Awld/1k +0.54` (`0.0187`) |
| | `full-t0.6` (`100`) | `3.05 → 3.34` | `+0.29 [-0.46,+1.03]` | `45/35/20` | `±1.06` | `0.729 (1.000)` | `+2.0pp (0.85)` | `+5.0pp (0.38)` | `+5.0pp (0.18)` | `clvl +0.86` (`0.0305`), `turns +29.6k` (`0.0268`), `Buys/1k -3.98` (`0.0002`), `Depth/1k -0.34` (**HOLM** `0.0394`) |
| **Head-to-Head Under Dec 28 Helpers: `r1a` → `base-bc`** (`sweep-20261228` → `sweep-20261229`) | `full-t1.0` (`200`) | `3.19 → 3.79` | `+0.59 [-0.12,+1.30]` | `83/63/54` | `±0.99` | `0.080 (0.239)` | `+7.5pp (0.06)` | `-2.0pp (0.39)` | `-1.0pp (0.75)` | `ItemMiss -0.39/1k` (**HOLM** `0.0002`), `Buys/vis -0.12` (`0.0466`) |
| | `full-t0.8` (`200`) | `2.90 → 3.33` | `+0.43 [-0.12,+1.01]` | `69/67/64` | `±0.83` | `0.596 (0.698)` | `+5.0pp (0.17)` | `-1.5pp (0.66)` | `+2.0pp (0.34)` | `Limit% -4.50pp` (**HOLM** `0.0117`), `DirDrop% -3.99pp` (`0.0261`) |
| | `full-t0.6` (`200`) | `3.25 → 3.23` | `-0.02 [-0.57,+0.57]` | `69/78/53` | `±0.81` | `0.349 (0.698)` | `+0.0pp (1.00)` | `+1.0pp (0.87)` | `-1.0pp (0.80)` | `ItemMiss -0.28/1k` (**HOLM** `0.0120`), `Frozen% -1.13pp` (**HOLM** `0.0199`) |

### 8.3 Starvation & Poison Death Forensics (`1,200` Games Across Both Sweeps)

| Sweep / Config (`n=200`) | Starvation Total | **`HAD_FOOD` / `HAD_FOOD_SPELL`** | **`NO_FOOD`** | Poison Total | **`HAD_POISON_CURE`** | **`NO_POISON_CURE`** *(Had Heal Potions)* | `InvenScorer` (`blocked / pruned / consumed / pickup`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`r1a`** `full-t1.0` | 6 (`3.0%`) | **1** *(pack: 1, spell: 0)* | **5** | 9 (`4.5%`) | **0** | **9** *(had heal: 5)* | `234 / 690 / 25 / 0` |
| **`r1a`** `full-t0.8` | 4 (`2.0%`) | **1** *(pack: 0, spell: 1)* | **3** | 12 (`6.0%`) | **2** *(pack: 2)* | **10** *(had heal: 8)* | `319 / 1,035 / 48 / 2` |
| **`r1a`** `full-t0.6` | 10 (`5.0%`) | **5** *(pack: 5, spell: 1)* | **5** | 18 (`9.0%`) | **2** *(pack: 2)* | **16** *(had heal: 12)* | `487 / 1,337 / 48 / 0` |
| **`base-bc`** `full-t1.0` | 4 (`2.0%`) | **0** | **4** | 9 (`4.5%`) | **2** *(pack: 2)* | **7** *(had heal: 6)* | `464 / 852 / 28 / 0` |
| **`base-bc`** `full-t0.8` | 8 (`4.0%`) | **4** *(pack: 2, spell: 2)* | **4** | 10 (`5.0%`) | **0** | **10** *(had heal: 7)* | `489 / 844 / 28 / 0` |
| **`base-bc`** `full-t0.6` | 8 (`4.0%`) | **5** *(pack: 5, spell: 1)* | **3** | 17 (`8.5%`) | **6** *(pack: 6)* | **11** *(had heal: 7)* | `691 / 1,742 / 79 / 4` |
| **Combined (`1,200g`)** | **40 (`3.3%`)** | **16 (`40.0%`)** | **24 (`60.0%`)** | **75 (`6.25%`)** | **12 (`16.0%`)** | **63 (`84.0%`)** *(45 = `71%` had heal)* | `2,684 / 6,500 / 256 / 6` |

### 8.4 Conclusions & Root-Cause Post-Mortem
1. **Overall survival impact is neutral (`p >= 0.245`), while store shopping loops are completely cured:**
   - Single-visit repeated store `BUY` red flags fell from **`100%` of recorded games (`5×–15×` identical buys)** in `confirm-r1a` / `confirm-base-bc` / `matrix-m04` to **`0 / 30` recorded games (`max 4×`)**, cutting `Buys/1k` by `1.75–3.98/1k` and halving `r1a` wall-clock game duration at `t <= 0.8`.
   - Confirming §1 Rule #5 (**on-policy helper matching**), changing all three auxiliary helpers after DAgger collection favored offline **`base-bc`** (`full-t1.0 = 3.79, d>=5% = 25.0%, d>=10% = 12.5%` on `n=200`) over **`dagger-m03-r1a`** (`3.19 / 2.90 / 3.25`), whose `contextSteps=12` DAgger bursts were collected under Dec 19 Gear/Store without `InvenScorer`.
2. **Why `InvenScorer` + `StoreController` v2.2 did not reduce starvation (`3.3%`) or poison (`6.25%`) deaths — 4 concrete mechanisms from `starvation-poison-deaths.txt`:**
   - **Consumption failure on carried supplies (`40%` of starvations `HAD_FOOD` / `HAD_FOOD_SPELL`; `16%` of poison deaths `HAD_POISON_CURE`):** Lowering temperature (`t=1.0 → 0.8 → 0.6`) causes `HAD_FOOD` starvations to surge from **`10%` (`1/10`) → `42%` (`5/12`) → `56%` (`10/18`)** and `HAD_POISON_CURE` deaths to hit **`23%` (`8/35`) at `t=0.6`**. Even when `food < 100` (`"You are starving!!"`, e.g. `r1a t1.0 g105` with 6 Rations, `base-bc t0.8 g178` at `d=12` with 8 Rations) or when lethally poisoned (`r1a t0.6 g100` at `d=10` with 8 `Neutralize Poison`), `BcPolicyV2` keeps emitting movement/melee keys (`4/6/8/2/+3`) and never samples `E` / `q`, while `BcPlay.safeConsumeCommand` only eats food when pruning an overfull pack (`usedSlots >= 20`).
   - **Alchemy Shop override gap for `Neutralize Poison` (`84%` of poison deaths had `NO_POISON_CURE`, `0` were `spell oom`, and `71%` died holding `1–25` CLW/CSW heal potions):** `TownMemory.isMandatorySurvivalWare` classifies `CAP_CURE_POISON` (`st.curePoisonCnt == 0`) as mandatory, **but `StoreController.mandatorySurvivalBuyOverride` omits `CAP_CURE_POISON` in `STORE_ALCHEMY`** (only overriding `LEAVE` for Recall, Phase/Teleport, and basic Heal). Rich characters (`g13` with `1,511 AU` & `25 CLW`, `g61` with `1,008 AU` & `5 CLW`) therefore leave the Alchemy Shop with `0` `Neutralize Poison`; additionally, selling an unidentified flavor potion (`base-bc t1.0 g23` selling a Grey Potion -> `Neutralize Poison`) triggers `townMem.wasSoldInTown` buy-back blocking.
   - **Dungeon stranding at `Light 0` / `Wielding (nothing)` (`60%` of starvations had `NO_FOOD` despite `60–196` store visits and `600–4,764 AU`):** Nearly every `NO_FOOD` victim (`g46`, `g48` at `d=7` with `3,181 AU`, `g124`, `g23`, `g62` with `2,066 AU` & `49 CLW`) died at **`Light 0` (`Light source: (nothing)`)**, and several (`g46, g48, g100`) also had **`Wielding (nothing)`** (punching bare-handed). Once `blockTownDive` expires after `townActions >= 80` (and only requires `>= 1` food item) or a torch burns out to `0` underground without re-lighting, the agent wanders blind in dark rooms for `100k–450k` turns until food runs out.
   - **Minor `auto-prune` / `auto-pickup` observations:** `autoPickup` fired only `6` times across `1,200` games (Angband's built-in auto-pickup already collects stackables, while `parseFloorItems` only triggers on single-turn Row-0 `"You see ..."` prompts). In `autoPrunePack`, single-unit stack drops (`dropAll=false` on large unknown scroll stacks or extra class books, e.g. `r1a t0.6 g62` `21 Scrolls titled "si ex video"`) do not mark `{ignore}`, allowing native auto-pickup to re-grab the dropped unit (`21 → 20 → 21`).

---

## 9. Global Floor Memory & Learned `SkillPolicy` Navigation (Phases 1–3, Completed 2026-12-30)

Following [`floor-memory-and-skill-plan.md`](floor-memory-and-skill-plan.md), we pivoted from flat primitive-keystroke RL to **Option 1B + 2A + 3B**: backward-compatible `198×66` `FloorMemory` + multi-source BFS navigation skills with 1-tick threat interrupts, supervised via Borg-agnostic hindsight trajectory relabeling.

### 9.1 Implementation & Training Milestones
- **Phase 1 (C `2cb5162c9`, Java `e007d64`):** Packed `(Term->offset_x, Term->offset_y)` into `borg-trace.c`'s `uint16_t reserved` (keeping `Snapshot.BYTES = 28,868`), added non-mutating `panel` query in `main-headless.c`, and built `FloorMemory` (panel-overlap stitcher + multi-source BFS to frontier, `<`, `>`, loot, dead-end search, and Town shops).
- **Phase 2 (Java `242b033`):** Wired `NavExecutor` + `RuleNavPlanner` behind `--nav-mode {off,unstick,rule-hybrid}` in `BcPlay` with 1-tick dungeon/town/self-care interrupts and anti-stall guards.
- **Phase 3 (`angband.training.skill`, `runs/skill-data-v1`, `runs/skill-20261229-201308`):**
  - `SkillExampleExtractor` streamed `data/20261119-213357` (`minLifeDepth=5, deathTail=50, horizon=200, stride=8`) into **`14,064,727` train + `1,094,115` val** causally legal 98-dim examples (`458 MB` total in `runs/skill-data-v1/`).
  - `SkillTrain` trained a 299k-param CPU-portable ResMLP (`12` epochs, `batch 4096, lr 2e-3`, `512.4s` on MPS): best epoch 12 hit **`val_loss = 0.4174`**, **`val_acc = 83.10%`**, **`macro_acc = 50.62%`** (`EXPLORE 86.7%`, `FETCH_LOOT 88.4%`, `GOTO_DOWN_STAIRS 81.5%`, `SAFE_REST 81.0%`, `GOTO_UP_STAIRS 70.6%`, `TOWN_SHOP_4 79.8%`).
  - Qualitative CPU sanity probes passed **3/5** (passed Warrior vs Mage dive discrimination, depth-4 out-of-food `<`, and Town 0-food shop; **failed** wounded safe-tile `SAFE_REST` where `GOTO_UP_STAIRS` scored `75.7%` vs `SAFE_REST 8.5%`, and stocked-town exit without visited-store masking).
  - Wired `LearnedNavPlanner` (`--nav-mode learned --skill-model PATH --skill-temp T --skill-down-bias B --skill-up-bias U`) with hard town-shop deduplication, `townActions >= 100` exit cap, and fresh-floor anti-munchkin `<` suppression (`turns < 600 && explored < 350`).

### 9.2 Phase 2 & Phase 3 Evaluation Sweeps (`r1a` + Dec 28 Helpers, `seed=1, t=0.8`)

| Sweep & Config | `n` | `d_mean ± sd` | `p90` / `Max` | `d>=5%` / `d>=10%` | W / H / C | `clvl` | `Stuck%` | `Froz%` | `Starv%` | `Visits/g` | `Wall` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`sweep-20261228` `full-t0.8`** (`nav-off` anchor) | 200 | `2.90 ± 3.17` | `7.0` / `21` | `15.5%` / `4.0%` | `7.09 / 2.94 / 1.86` | `4.08` | `6.0%` | `4.9%` | `2.0%` | `51.10` | `1:28:22` |
| **`sweep-nav-phase2-100` `nav-off-t0.8`** | 100 | `2.90 ± 3.23` | `5.2` / `21` | `15.0%` / `4.0%` | `7.00 / 3.03 / 1.94` | `4.09` | `6.0%` | `5.3%` | `2.0%` | `51.72` | `0:52:39` |
| **`sweep-nav-phase2-100` `nav-unstick-t0.8`** | 100 | `3.15 ± 3.98` | `7.1` / `30` | `14.0%` / `7.0%` | `6.27 / 2.73 / 2.79` | `4.13` | `6.0%` | `5.9%` | `6.0%` | `14.79` | `0:45:30` |
| **`sweep-nav-phase2-100` `nav-hybrid-t0.8`** | 100 | `2.46 ± 2.55` | `5.0` / `13` | `12.0%` / `5.0%` | `6.36 / 2.35 / 1.71` | `3.12` | `5.0%` | `8.0%` | `1.0%` | `6.70` | `0:15:42` |
| **`sweep-nav-phase3-100` `learned-base-t0.8`** (`bias 0/0`) | 300 | `2.50 ± 2.54` | `4.0` / `21` | `9.7%` / `4.0%` | `5.85 / 2.51 / 1.69` | `3.69` | `2.3%` | `6.8%` | `2.0%` | `13.78` | `1:22:40` |
| **`sweep-nav-phase3-100` `learned-mid-t0.8`** (`+0.5 / -0.25`) | 300 | `2.70 ± 2.70` | `6.0` / `16` | `14.3%` / `3.7%` | `6.00 / 2.76 / 1.86` | `3.62` | `4.0%` | `7.1%` | `2.3%` | `10.07` | `1:04:35` |
| **`sweep-nav-phase3-100` `learned-dive-t0.8`** (`+1.0 / -0.5`) | 300 | **`2.74 ± 2.58`** | `6.0` / `15` | **`15.3%`** / `3.7%` | **`6.94 / 2.74 / 1.74`** | `3.47` | `3.3%` | `7.1%` | `2.3%` | `7.61` | **`0:54:18`** |

#### Paired Statistical Comparisons (`angband-sweep compare`, `seed=1`)

| Paired Comparison | `n` | Depth `A → B` | `ΔMean [95% CI]` | W/L/T | `MDE80` | Wilcoxon `p` (`p_holm`) | `Δd>=5% (p)` | `ΔStuck% (p)` | Key Significant Shifts (`p < 0.05`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `nav-off-t0.8` → `nav-unstick-t0.8` (Phase 2) | 100 | `2.90 → 3.15` | `+0.25 [-0.64,+1.23]` | — | — | `0.853 (0.853)` | `-1.0pp (1.00)` | `+0.0pp (1.00)` | `Starv% +4.0pp (0.219)` |
| `nav-off-t0.8` → `nav-hybrid-t0.8` (Phase 2) | 100 | `2.90 → 2.46` | `-0.44 [-1.09,+0.18]` | — | — | `0.140 (0.280)` | `-3.0pp (0.63)` | `-1.0pp (1.00)` | `clvl -0.97` (**HOLM** `0.0035`), `Frozen% -0.19pp` (**HOLM** `<0.0001`) |
| `learned-base` → `learned-mid` (within Phase 3) | 300 | `2.50 → 2.70` | `+0.20 [-0.12,+0.53]` | — | — | `0.186 (0.186)` | **`+4.7pp (0.0488)`** | `+1.7pp (0.23)` | `d>=5%` **HOLM** `0.0488` |
| `learned-base` → `learned-dive` (within Phase 3) | 300 | `2.50 → 2.74` | **`+0.24 [-0.03,+0.52]`** | — | — | **`0.0473 (0.095)`** | **`+5.7pp (0.0161)`** | `+1.0pp (0.51)` | `d>=5%` **HOLM** `0.0322` |
| `full-t0.8` (`nav-off`) → `learned-base-t0.8` | 200 | `2.90 → 2.48` | `-0.42 [-0.91,+0.06]` | `59/74/67` | `±0.69` | `0.126 (0.126)` | `-5.5pp (0.09)` | **`-5.5pp (0.0034)`** | `Stuck%`, `Limit% 4.5%→0.0%` (`0.0039`), `Frozen% -0.97pp`, `sec/g -240s`, `Depth/1k +2.75` (**all HOLM**) |
| `full-t0.8` (`nav-off`) → `learned-mid-t0.8` | 200 | `2.90 → 2.71` | `-0.20 [-0.71,+0.33]` | `74/75/51` | `±0.76` | `0.597 (0.597)` | `-1.5pp (0.76)` | `-3.5pp (0.12)` | `Limit% 4.5%→0.0%`, `Frozen% -1.42pp`, `ItemMiss -0.08/1k`, `sec/g -281s`, `Depth/1k +3.02`, `Studied +0.34/g` (**all HOLM**) |
| `full-t0.8` (`nav-off`) → `learned-dive-t0.8` | 200 | `2.90 → 2.77` | `-0.14 [-0.59,+0.31]` | `70/73/57` | `±0.66` | `0.888 (0.888)` | `+0.5pp (1.00)` | `-4.0pp (0.08)` | **`sec/g 471→167s (2.82×)`**, **`Depth/1k 0.93→4.32 (4.6×)`**, `Limit% 4.5%→0.0%`, `Frozen% -1.14pp`, **`clvl -0.56 (0.0208)`** (**all HOLM**) |
| `nav-hybrid-t0.8` (Phase 2) → `learned-dive-t0.8` | 100 | `2.46 → 2.76` | `+0.30 [-0.21,+0.82]` | `34/24/42` | `±0.75` | `0.251 (0.251)` | `+2.0pp (0.80)` | `-3.0pp (0.45)` | `Depth/1k +1.89` (**HOLM** `0.0238`), `0` regressions |

### 9.3 Forensics & Root-Cause Analysis
1. **Huge efficiency & reliability win (`~2.82×` wall speedup, `4.6×` depth/1k actions, `0%` action-limit timeouts):**
   - `NavExecutor` executed **`63.3%–63.7%` of all frames on CPU** (bypassing `BcPolicyV2`'s autoregressive MPS decode loop), cutting mean actions/game `3.6×` (`7,875 → 2,160`), median game turns `5.5×` (`54,594 → 9,985`), town store visits `6.7×` (`51.1 → 7.6/g`), and eliminating `50k`-action timeouts (`4.5% → 0.0%`, `p=0.0039`).
   - Because `nav-off` accidentally XP-farmed ambient respawns across `~110k` mean turns of corridor wandering, eliminating that wandering explains the **`-0.47..-0.56 clvl`** shift at identical dungeon depths.
2. **Two surgical leaks keeping `d_mean` flat (`~2.74` vs `2.90`, W/L `70/73`) despite major single-game gains (`g89: 1→15`, `g109: 2→16`, `g200: 1→15`, `g100: 5→15`):**
   - **Premature L1→L2/L3 diving into Depth-2 uniques (`Fang` deaths `2% → 9%`, #1 killer; `Fang + Grip` `16%` of all deaths):** Cross-checking `angband/lib/gamedata/monster.txt` (`Fang` and `Grip` are `depth:2` dungeon uniques, **not** Town monsters; `town% = 0.7%`) against `learned-dive-t0.8/games.csv` confirmed all 49 `Fang`/`Grip` deaths occurred in the dungeon (overwhelmingly at `max_depth = 2` while still `clvl 1–2` with `10–22` MHP). Applying flat `--skill-down-bias 1.0` unconditionally pushed fragile `clvl 1–2` Casters/Hybrids down L1–L3 stairs before gaining their early HP and spell-tier levels.
   - **`SAFE_REST` under-firing (`0.5%–0.6%` of nav actions):** Due to 6:1 chain-stride sampling dilution against 1-record `R&<Enter>` rests and coarse binary rest features (`chp < mhp`), `SkillPolicy` under-predicted `SAFE_REST` (`8.5%` on Sanity Probe #3); once `--skill-up-bias -0.5` suppressed `<`, wounded/low-MP characters (`55%–85%` HP) pushed into fresh rooms/stairs without resting.

### 9.4 Phase 3.1: Non-Linear `DiveReadiness` & Stride-Balanced `SAFE_REST` (`skill-v2-rw3.5`, Completed 2026-12-30)

Implemented **Option 1A** (`DiveReadiness.java`, `SpellPanel` attack/detect classifiers, cached live `GearEvaluator.evaluateKitSurplus`, backward-compatible `118`-dim `SkillFeatureEncoder` v2 / `SkillPolicy(featDim)` / `SkillEvaluator`, `--rest-weight 3.5` stride compensation in `SkillTrain`, and `--skill-readiness-scale` modulation with anti-stall escape valve in `LearnedNavPlanner`; unique-monster kill tracking deferred to deeper play):
- **Dataset (`runs/skill-data-v2`, `673 MB`, `featDim=118`):** `19,918,813` train examples (`SAFE_REST: 942,455` / `4.73%`), `1,557,425` val examples (`SAFE_REST: 81,361` / `5.22%`).
- **Checkpoint (`runs/skill-v2-rw3.5`, `304k` params, 12 ep, `batch 4096, lr 2e-3, --rest-weight 3.5`, `724.6s` on MPS):** Best epoch 12 hit `val_loss = 0.4265`, `val_acc = 82.52%`, `macro_acc = 50.35%`, lifting held-out **`SAFE_REST` recall from `81.0% → 93.74%`**. Passed **`8/8` CPU sanity probes** (including Probe 3a wounded & stocked `SAFE_REST = 82.0%` vs `12.8%` in v1, Probe 4b `GOTO_DOWN_STAIRS = 98.4%`, and Probe 5a/5b early-floor readiness).

#### Paired `n=200, seed=1` Evaluation (`runs/sweep-nav-phase31-200`, `r1a` + Dec 28 Helpers, `t=0.8`)

| Config (`n=200, seed=1`) | `d_mean ± sd` | `p90` / `Max` | `d>=5%` / `d>=10%` | W / H / C (`23/82/95`) | `clvl` | `Stuck%` | `Limit%` | `Starv%` | `Fang` (`Fang+Grip`) | `SAFE_REST/g` | `Wall` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `full-t0.8` (`nav-off` anchor) | `2.90 ± 3.17` | `7.0` / `21` | `15.5%` / `4.0%` | `7.09 / 2.94 / 1.86` | `4.08` | `6.0%` | `4.5%` | `2.0%` | `2.0%` (`9.5%`) | — | `1:28:22` |
| `learned-dive-t0.8` (Phase 3, 200p/300g) | `2.77` *(2.74)* | `6.0` / `15` | `16.0%` / `3.0%` | `6.94 / 2.74 / 1.74` | `3.52` | `2.0%` | `0.0%` | `3.5%` | `9.3%` (`16.3%`) | `7.75` | `0:54:18` *(300g)* |
| **`v2-pure-t0.8`** (`r=0.0`) | **`3.04 ± 3.48`** | `7.0` / **`23`** | `16.5%` / **`8.0%`** | **`7.09`** / `3.49` / **`1.68`** | `4.05` | `6.5%` | `0.5%` | `0.5%` | `8.5%` (`14.0%`) | `12.22` (`+58%`) | `0:57:58` |
| **`v2-ready1.0-t0.8`** (`r=1.0`) | `2.88 ± 3.20` | `6.0` / `20` | `18.0%` / `5.5%` | `6.35 / 3.50 / 1.51` | **`4.16`** | `5.5%` | `0.0%` | **`0.0%`** | `4.5%` (`9.0%`) | `11.21` (`+45%`) | `1:10:49` |
| **`v2-ready1.0-dive-t0.8`** (`r=1.0, +0.5/-0.25`) | **`2.94 ± 3.07`** | **`8.0`** / `18` | **`18.5%`** / `5.5%` | `5.39` / **`3.78`** / `1.62` | **`3.94`** | **`1.0%`** | **`0.0%`** | **`0.5%`** | **`2.0%` (`8.0%`)** | **`12.28` (`+58%`)** | **`0:39:39`** |

#### Key Paired Statistical Verdicts (`angband-sweep compare`, `n=200, seed=1`)
- **`v2-ready1.0-dive-t0.8` vs `full-t0.8` (`nav-off`):** Depth `2.90 → 2.94` (`p=0.873`, `d>=5% +3.0pp`), **`Stuck% 6.0% → 1.0%`** (`p_holm=0.0063`), **`Limit% 4.5% → 0.0%`** (`p_holm=0.0039`), **`Frozen% -1.61pp`** (`p_holm<0.0001`), **`sec/g 471 → 186s` (`2.53×` faster, `p_holm<0.0001`)**, **`Studied +0.41/g`** (`p_holm=0.0002`), `clvl` recovered (`4.08 → 3.94`, n.s.), `Town% = 0.0%`, `0` auto-wield oscillations.
- **`v2-ready1.0-dive-t0.8` vs `learned-dive-t0.8` (Phase 3):** **`clvl +0.42`** (`3.52 → 3.94`, `p=0.0304`), **`Fang` deaths slashed `9.3% → 2.0%`** (`Fang + Grip` halved `16.3% → 8.0%`), `Starv% 3.5% → 0.5%` (`p=0.070`), `SAFE_REST/g +58%` (`7.75 → 12.28`), and `Stuck%` cut `-5.50pp` vs `v2-pure-t0.8` (`p_holm=0.0068`).
- **`v2-pure-t0.8` vs `learned-dive-t0.8`:** Highest `d_mean = 3.04` and **`d>=10% = 8.0%`** (`+5.0pp`, `p=0.0414`), **`clvl +0.53`** (`p=0.0217`), `Warrior = 7.09`, proving `SkillPolicy` v2 absorbed the readiness & rest cues directly, while runtime `DiveReadiness` + mild stair bias in `v2-ready1.0-dive-t0.8` adds the `Stuck%` (`6.5% → 1.0%`), `Fang` (`8.5% → 2.0%`), and speed (`58m → 39m39s`) wins (at a mild conservatism trade-off for Warriors `7.09 → 5.39`).

### 9.5 Phase 3.2: Smooth `minDescentLevel` Guardrail & Level-Transition Forensics (`runs/sweep-nav-minclvl-200`, 2026-12-30)

Added per-run `level-transitions.txt` logging in `BcPlay`, updated `scripts/eval-sweep.sh` presets to always enable the full auxiliary stack (`Gear + Inven + Store`) with navigation-only ablations, and enforced a smooth depth-generalized minimum character level derived from `DiveReadiness.requiredLevel(targetDepth, cls)` (`minDescentLevel(d, cls) = floor(requiredLevel(d, cls))`, e.g. Mage/Necro `5@d2, 7@d5, 10@d9, 12@d12, 28@d30`; Warrior `2@d2, 5@d5, 9@d9`) across `LearnedNavPlanner`, `NavExecutor`, `RuleNavPlanner`, and `BcPlay` (`TACTICAL` `>` guard when `navMode != OFF`, with per-level action cap `min(35_000, clvl * 4_000)` and anti-stall escape valve).

#### Paired `n=200, seed=1` Evaluation (`runs/sweep-nav-minclvl-200`, `r1a` + Dec 28 Helpers + `skill-v2-rw3.5`, `t=0.8`)

| Config (`n=200, seed=1`) | `d_mean ± sd` | `p90` / `Max` | `d>=5%` / `d>=10%` | W / H / C (`23/82/95`) | `clvl` | `Stuck%` | `Limit%` | `Starv%` | `Fang` (`Fang+Grip`) | `Wall` |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `learned-pure-t0.8` (`r=0.0`) | `2.83 ± 3.01` | `7.0` / `15` | `17.5%` / `6.5%` | `5.74 / 3.32 / 1.72` | `4.33` | `7.5%` | `0.5%` | `1.5%` | `3.0%` (`7.5%`) | `1:03:22` |
| **`learned-ready-t0.8`** (`r=1.0`) | **`3.13 ± 3.52`** | **`8.0`** / `19` | **`23.0%`** / **`8.0%`** | **`6.48 / 3.98`** / `1.59` | **`4.53`** | `5.5%` | **`0.0%`** | `1.5%` | `3.0%` (`7.5%`) | `1:14:43` |
| `learned-dive-t0.8` (`r=1.0, +0.5/-0.25`) | `2.98 ± 3.34` | `7.0` / **`25`** | `20.0%` / `4.5%` | `5.39 / 3.80 / 1.68` | `4.36` | **`2.5%`** | `1.5%` | `2.5%` | **`1.5%`** (`8.0%`) | `1:13:34` |

#### Paired Statistical Verdicts vs `runs/sweep-nav-phase31-200` (`angband-sweep compare`, `n=200, seed=1`)
- **`learned-ready-t0.8` vs `v2-ready1.0-t0.8`:** New `t=0.8` high-water mark at **`3.13` mean depth** (`+0.25`, `p=0.081`), **`d>=5%` `18.0% → 23.0%`** (`+5.0pp`, `p=0.076`), **`d>=10%` `5.5% → 8.0%`**, **`clvl` `4.16 → 4.53`** (`+0.37`, `p_holm=0.0336`), **`Max XP` `153 → 213`** (`p_holm=0.0289`), Hybrid **`3.50 → 3.98`**, `0` primary regressions (`sec/g` `+47s` due to longer L1–L4 leveling).
- **`learned-dive-t0.8` vs `v2-ready1.0-dive-t0.8`:** Depth flat (`2.94 → 2.98`, `p=0.928`, `Max = 25`), **`clvl` `3.94 → 4.36`** (`+0.41`, `p_holm=0.0195`), **`Spells studied +0.15/g`** (`p_holm=0.0111`), but `Frozen% +0.76pp` (`p_holm=0.0032`), `DirDrop% +1.72pp` (`p_holm=0.0184`), `sec/g 186→326s` (`p_holm<0.0001`), `Starv% 0.5% → 2.5%` (`p=0.219`).
- **`learned-pure-t0.8` vs `v2-pure-t0.8`:** Depth `3.04 → 2.83` (`p=0.242`), **`Fang` deaths cut `8.5% → 3.0%`** (`-5.5pp`), `Fang+Grip` `14.0% → 7.5%`.
- **Recall & Starvation Forensics (`level-transitions.txt` + `starvation-poison-deaths.txt`):**
  1. **Deep runs rarely reach Town and never Recall back down:** Across `40–46` games reaching `d >= 5`, only `6–8` ever returned to Town from `d >= 3` and **0** recalled from Town to `maxDepth` (all multi-depth downward jumps like `2→7`, `4→9`, `5→10` were random `Scroll of Deep Descent` / `Teleport Level`). `StoreController` only mandates 1 Recall scroll starting at `maxDepth >= 6`, and `NavExecutor` has no Recall execution or safe `pack.isRecalling()` wait.
  2. **Starvation-tick paralysis in `NavExecutor` Guard 2:** Once `food < 100`, Angband drains HP every turn (`57→55→53...`), triggering `hpDropped` on every step and locking `NavExecutor` out permanently so `BcPolicyV2` oscillates `4 <-> 6` until death (`g40` d=5 w/ 1,731 AU, `g95` d=6 w/ 2,657 AU, `g169` d=4 w/ 6,031 AU, `g186` d=2 w/ 895 AU). Other starvation causes: `white worm mass` breeding loops (`g51`, `g60`) and `HAD_FOOD` (`g195`, 1 ration in pack).

### 9.6 Phase 4.1: Shared Breeder Perception, Closed-Door Memory & `SkillPolicy` v3 (`runs/sweep-phase41-200`, 2026-12-31 — GATE FAILED, NOT PROMOTED)

Implemented `docs/tactical-specialist-plan.md` Phase 4.1 only (no `BcPolicyV2` / `ObservationEncoder` changes):
- **`BreederCatalog`** (`angband.training.bc`, 23 `MULTIPLY` species: 16 explicit + 7 `base:insect`; 6 poison breeders) parsing legal `MONLIST` `SECTION_LOS`/`SECTION_ESP` rows (`%3d` counts, asleep tags, `[U]`/overflow/hallucination skips), with a gamedata-dynamic coverage test.
- **`FloorMemory`**: persistent `floorMaxBreeders` (parsed before the overlay return, reset only on new floor/`reset()`, never on `chartReset`) and `playerClosedDoor` quarantine (frontier exclusion + `COST_QUARANTINED_DOOR=500` BFS edge when `floorMaxBreeders >= 2`, recorded via `BcPlay` `c<dir>` and `SkillExampleExtractor` Borg `{'c'}` + queued dir).
- **`LearnedNavPlanner`**: `isBreederOutbreak` (`>=3 && clvl<15` or `>=5`) unmasks `GOTO_UP_STAIRS` on fresh floors and keeps `GOTO_DOWN_STAIRS` as the anti-stall escape valve; **`SkillFeatureEncoder` 118→120** (breeder memory + outbreak flag at 118/119, v2 checkpoints still load via dynamic `featDim`); **`StoreController`** alchemy `mandatorySurvivalBuyOverride` now buys `CAP_CURE_POISON` at `curePoisonCnt == 0` (no `rPois`/spell).
- **Dataset/model:** `runs/skill-data-v3` (19,918,025 train / 1,557,341 val, featDim=120), `runs/skill-v3` (12 ep, batch 4096, lr 2e-3, `--rest-weight 3.5`; best epoch 11: `val_loss=0.4277`, `val_acc=82.47%`, macro `50.61%`, `SAFE_REST` recall `93.96%`, **9/9 sanity probes incl. new breeder-outbreak probe**). Full `mvn test`: 150/150.

#### Paired Gate 4.1 (`runs/sweep-phase41-200` vs `runs/sweep-nav-recall-200`, `n=200, seed=1`, `bc-random` + Dec 28 helpers, `learned-pure`/`learned-ready-t0.8`)

| Config | `d_mean` (baseline → v3) | `Δ [95% CI]`, p / p_holm | `d>=5%` | `clvl` | `stuck%` | `starv%` |
|---|---:|---|---:|---:|---:|---:|
| `learned-pure-t0.8` | `3.06 → 2.64` | `-0.42 [-1.02, +0.16]`, p=0.061 / 0.122 | `19.0% → 15.0%` | `4.35 → 4.00` | `4.5% → 5.0%` | `2.5% → 3.0%` |
| `learned-ready-t0.8` | `3.10 → 2.60` | `-0.49 [-1.03, +0.03]`, p=0.075 / 0.122 | `21.0% → 17.5%` | `4.45 → 3.87` (`p_holm=0.0146`) | `4.5% → 4.5%` | `2.0% → 1.0%` |

- **Verdict: do not promote `skill-v3`** — `runs/champions/skill` stays `skill-v2-rw3.5`. Depth is a negative trend in both configs (W/L 44/64 and 44/61), `d>=10%` pure `10.5% → 5.0%` (p=0.052), `Spells studied` regressed Holm-significantly in both (`-0.31/g`), and `Fang` deaths surged `1% → 6–7%`. Poison deaths did **not** improve (`14 → 18` pure, `17 → 18` ready; `NO_POISON_CURE` still present). The perception/plumbing code and tests are retained as Phase 4.2 prerequisites; the loss is consistent with retraining variance of an equal-val checkpoint (live closed-loop behaviour is not captured by val accuracy), not with a code bug (`diagnose`: 0 red flags; town features are identical for v2/v3 since `maxBreedersOnFloor == 0` in Town).
- **Implication:** Phase 4.1 alone cannot fix breeder deaths — the tactical actor (`BcPolicyV2`) is unchanged, so unmasking `<` only helps if the policy already retreats. Proceed to **Phase 4.2** (41-stat `BcPolicyV2` + `TacticalTraceExtractor` fine-tune), keeping `skill-v2-rw3.5` as the navigation champion.

### 9.7 Phase 4.2 Component 2: 41-Stat `BcPolicyV2` + `TacticalTraceExtractor` (Implemented 2027-01-01 — corpus extracted, fine-tune pending)

Component 1.4 (deferred from Phase 4.1) and Component 2 of `docs/tactical-specialist-plan.md` implemented; no training/sweep run yet.

- **`ObservationEncoder` 38→41**: `StepState.floorMaxBreeders` / `floorPoisonBreederSeen` (reset on floor change / town), lag-free `effFloorMax` / `effFloorPoison` computed in `encode()` before `stepState.update()`. New stats at 38 (`log1p(losTotal)/log1p(12)`), 39 (floor-persistent max), 40 (floor poison-breeder flag). `BcDataCheck.STAT_NAMES` / `BcExamples.FEATURE_NAMES` extended.
- **`BcPolicyV2` widening generalized**: `widenedFromStats()` (0/35/38) replaces `wasWidenedFromLegacy35()` (kept as deprecated shim); `widenStatsWeight()` handles 35→41 (insert LF at 31 + breeder at 38) and 38→41 (append breeder zeros), preserving bit-identical step-0 logits. Callers `BcTrain` / `BcPlay` updated. Unit tests cover both mappings, gradient flow, and native 41 reload.
- **`TacticalTraceExtractor` & `BcTrain` pre-split support** (`angband.training.bc`, `scripts/extract-tactical.sh`): applies `FrozenTurnFilter(200)` + `BorgLoopFilter` + `DeathTailFilter(50)` once on raw lives, splits source files via `BatchLoader.split(val=10%)` (strict superset of `BcTrain`'s 5% `val_offline` split for zero train/val leakage), then keeps only `NavExecutor` Guards 1–5 frames (store/home, gear `w`/`t`, housekeeping `k`/`{`/`}`, auto-study `G`, recall `y/n` prompts excluded as `actionMask=0` context) plus a 3-step breeder disengagement tail (`floorMaxBreeders >= 3`, door-close / stairs / directional step-away actions, reset on re-entering LOS). Clips bridge gaps ≤3 (≤12 on breeder floors), prepend ≤10 context frames plus peak & poison breeder sightings, separated by `OUT_SEQ_GAP=100` + monotonic synthetic life ids per shard. Single-pass fan-out across 12 `train/` + 12 `val/` shards (train-only upsampling: breeder-outbreak 3×, acute-survival recovery 2×, L1–4 1.25×, ~5% fallback anchors; val 100% natural, no fallback). `BcTrain` adds `--val-dir` (disables re-splitting + rejects canonical overlap) and `--extra-val-dir` / `--extra-val-percent` (`val_extra`). Full `mvn test`: 192/192.
- **Corpus `runs/tactical-data-v1`** (17.8 min, 8 threads, 12 shards): 173 input files, 1,912 lives, 237,235,402 filtered records in → **4,308,579 unique clips** (breeder 100,244, survival 277,548, early 112,644, fallback 80,401) + 464,708 upsampled extras = **4,773,287 clips written** (train 4,453,168 / val 320,119), **70,859,665 labeled + 44,264,704 context = 115,124,369 records (61.6% labeled; train 108,457,173 / val 6,667,196)**, 13 GB (`train/` 12 GB + `val/` 792 MB). Three input traces (`run1/trace-1795092632`, `run2/trace-1795085463`, `run3/trace-1795093503`) are pre-existing truncated files (`zstd -t` fails independently); readable prefixes were extracted.
- **Next:** fine-tune `tactical-v1` from `bc-random` vs `anchor-bc-v2.1` at `2e-5 → 2e-6`, EMA 0.9995, 32 lanes, `--val-dir runs/tactical-data-v1/val --extra-val-dir data/20261119-213357 --death-tail 0 --no-loop-filter --early-frac 0.0 --non-move-weight 1.0 runs/tactical-data-v1/train`, then the paired Gate 4.2 sweep with `skill-v2-rw3.5` held as navigation champion.

---

## 10. Next Planned Steps

1. **Phase 3.3 — Bidirectional Word of Recall Navigation & Starvation-Tick Fix (Zero Retraining, `docs/floor-memory-and-skill-plan.md`):**
   - Stock up to 2 `Scroll of Word of Recall` starting at `maxDepth >= 4` (`StoreController` + `TownMemory` reserve + Town Alchemy visit), execute Recall in `NavExecutor` for deep Town return (`depth >= 4`) and Town → `maxDepth` return (when holding `>= 2` scrolls / ready Rod / Recall spell), wait 1 turn at a time (`'5'`) while `pack.isRecalling()`, and ignore pure starvation HP-drain ticks in `NavExecutor` Guard 2.
2. **Phase 4 Short-Horizon Self-Play RL (Replaces Flat Primitive-Action RL):**
   - With `FloorMemory + SkillPolicy v2` running **`2.5×–3×` faster**, low stuck/limit rates, and a compressed `~30–80` decisions/floor horizon:
     - **Strategic RL over `SkillPolicy` (`runs/champions/skill`):** Optimize floor-progression / survival returns directly over macro-skill choices (PPO / ReST / AWR), learning optimal Warrior vs Hybrid/Caster dive pacing without manual `readinessScale` tuning.
     - **Short-Horizon Tactical RL over `BcPolicyV2`:** Bounded `5–25`-turn combat encounter windows targeting L1–3 fragile Casters (`1.59–1.72` depth) and `HAD_FOOD`/`HAD_POISON_CURE` execution without 10,000-step corridor variance.
