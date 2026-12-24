# Angband Training Experiments Ledger

Last updated: 2026-12-24  
Related docs: [`bc-policy-v2-plan.md`](bc-policy-v2-plan.md) · [`dagger-v2-plan.md`](dagger-v2-plan.md) · [`gear-scorer-improvements.md`](gear-scorer-improvements.md) · [`phase-4b-rl-guide.md`](phase-4b-rl-guide.md)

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
| **Best DAgger (Round 1)** | `runs/dagger-m03-r1a` (fine-tuned on `iter-03-100p`) | 100 random (`runs/matrix-m03/eval-r1a`, `seed=1`) | **`full-t0.8`** (`avg_d 3.26`) | **3.50** *(+0.75 vs `t0.8`, p=0.016)* | **9.1** | 15 *(23 @ t1.0)* | **23.0%** | 6.0% *(0% @ t1.0)* | **1.0%** | First checkpoint where `t=0.8` beats base `t=1.0` (`3.50 > 3.30`) |

### Hard Rules & Lessons Learned ("Do Not Repeat")
1. **Never feed `prevAction`, `turn_frozen`, or `frozen_streak` into `BcPolicyV2`:** Causes severe causal-confusion copy loops (`stuck%` 30–78%) because `a_t == a_{t-1}` on ~80% of Borg steps.
2. **Never set `--non-move-weight > 1.0`:** Upweighting multi-key/non-move tokens (`2.5`) distorts sampling calibration (`R*` 40×, `T*` >100×, `<Esc>` spam). Keep `--non-move-weight 1.0`.
3. **Always train with `BorgLoopFilter`, `DeathTailFilter` (on offline lanes), 32 lanes, and CPU EMA (`bc-ema-*.params`):** Eliminates last-batch recency spikes and rest/tunnel/inscribe spam loops.
4. **Account for `nkeys=0` masked `contextSteps` when setting `--dagger-frac`:** With `context=12` and `burst=12..24`, ~45% of records in DAgger files have `actionMask=0`. A raw `--dagger-frac 0.12` is only ~6.8% effective gradient share (under-dosed), whereas `--dagger-frac 0.50` + `lr 5e-5` causes catastrophic forgetting. Sweet spot is **`0.20–0.28` raw (`~11–16%` effective)** at **`lr 1e-5 .. 2e-5`**.
5. **Always match `GearScorer` + `StorePolicy` versions across collection and paired evaluation:** Evaluating a model collected with Dec 19 helpers against older Dec 12 helpers (or vice versa) confounds BC policy gains with heavy-weapon/store bugs.
6. **Never stop `DaggerCollect` with `Ctrl-C` expecting usable traces:** `TraceWriter` buffers `1 MB` in RAM per worker without a JVM shutdown hook, leaving truncated `.zst` frames and `0B` files that crash `TraceReader.readHeader()`. Always stop cleanly via `--decisions`.
7. **Do not drop death-tail danger bursts on DAgger lanes (`--drop-death-bursts`):** Validated by `r2a-survived` (`t=0.8` dropped `3.50 → 2.78`): when a 24-step Borg danger defense hands control back at `<50%` HP for the 15-step student `dangerCooldown` and *the student* dies, dropping the final burst deletes ~20% (`10.8k`) of valid Borg low-HP survival demonstrations.
8. **Keep wall-clock `RF_SEASONAL` monsters disabled in `-mheadless` (`angband/src/mon-make.c`):** Vanilla Angband spawns 100-HP `red-hatted elf` packs and 1,000-HP `Father Christmas` in Town on Dec 24–26 via `localtime()`, invalidating 45–57% of L1 games and breaking cross-date seed determinism.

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
   - **`--danger-mult 1.4` (`r1c`)** slashed `t=0.8` `stuck%` to **`2.0%`** and lifted Hybrids (`4.41`) + Casters (`2.40`), at the cost of making Warriors overly cautious (`7.09 → 4.36`).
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

#### Round 2 Initial Pass & Dec 24 `RF_SEASONAL` Post-Mortem (2026-12-24)

All four Round-2 checkpoints trained cleanly offline (`Gate 1 PASS` across the board with even lower offline `val` drift `+0.0028..+0.0048` than Round 1). However, during Gate-2 live evaluation, **the system clock crossed midnight into Dec 24 (`00:00`) right between `eval-r2a-survived` and `eval-r2b-ctx0`**, triggering vanilla Angband's Dec 24–26 Christmas Easter egg (`angband/src/mon-make.c:252-253` → `RF_SEASONAL` Town spawns: packs of `1d5` **`red-hatted elves`** at `100 HP, speed 110, AC 12` + `1,000 HP` **`Father Christmas`**):

| Candidate | `--dagger-frac` | Gate 1: `val` *(drift)* / `dag_acc` *(100% clean)* | Seasonal Elf Deaths (`t1.0` / `t0.8`) | Raw `t1.0` / `t0.8` `d_mean` | **Non-Elf Subset `t1.0` / `t0.8` `d_mean`** | Eval Validity & Takeaway |
|---|---:|---|---:|---:|---:|---|
| `r1a` *(R1 ref)* | `0.20` | `PASS` `0.1853 (+0.0041)` / `72.8%` | `0` / `0` | `3.02` / **`3.50`** | `3.02` (100) / **`3.50`** (100) | **Clean reference winner (`avg_d 3.26`)** |
| **`r2a-survived`** | `0.20` | `PASS` `0.1860 (+0.0048)` / `72.7%` | **`0` / `0`** | **`2.92` / `2.78`** | **`2.92` (100) / `2.78` (100)** | **Clean (Dec 23 22:19–00:34).** Cut `t=0.8 stuck%` `6% → 2%`, **but lost `r1a`'s `+0.75` `t=0.8` lift (`3.50 → 2.78`)** because `--drop-death-bursts` discarded `10,786` (`20%`) of danger bursts. |
| **`r2b-ctx0`** | `0.11` | `PASS` **`0.1840 (+0.0028)`** / **`75.6%`** | `55` / `55` | *(1.99 / 1.81)* | **`3.31`** (45) / `2.89` (45) | **Eval invalidated by Dec 24 elves** (`town% = 10%`); checkpoint clean — re-eval pending after headless patch. |
| **`r2c-denoised`** | `0.20` | `PASS` `0.1851 (+0.0039)` / `69.5%` | `52` / `45` | *(1.79 / 2.51)* | `2.62` (48) / **`3.56`** (55, **`d_max 27`**) | **Eval invalidated by Dec 24 elves**; strong `3.56` non-elf `t=0.8` signal (`d_max 27`) despite inheriting `survived`'s death-burst drop — re-eval pending. |
| **`r2d-caster2x`** | `0.20` | `PASS` `0.1849 (+0.0037)` / `74.5%` | `53` / `57` | *(1.57 / 1.82)* | `2.15` (47) / `2.88` (43) | **Eval invalidated by Dec 24 elves**; checkpoint clean — re-eval pending after headless patch. |

#### Key Takeaways from Round 2 So Far
1. **Clean negative result on `--drop-death-bursts` (`r2a-survived`):** `r2a-survived` completed before Dec 24 spawns (`0` elf deaths) and cleanly answered the `survived` hypothesis: dropping final bursts of dead lives removed **10,786 danger bursts (`54,605 → 43,819`)**, many of which were valid 24-step Borg low-HP defenses where *the student* died afterward during the 15-step solo `dangerCooldown`. Removing them collapsed `t=0.8` depth back from `3.50 → 2.78`.
2. **Headless determinism fix (`RF_SEASONAL`):** All four `runs/dagger-m03-r2*` `.params` checkpoints are 100% uncontaminated (trained offline on Dec 20–22 `.btr.zst` traces). Disabling `RF_SEASONAL` in `-mheadless` (`angband/src/mon-make.c`) restores 365-day seed parity so `r2b-ctx0`, `r2c-denoised`, and `r2d-caster2x` only need `--eval-only --force` (~2–2.5h, zero retraining).

---

## 7. Next Planned Steps

1. **Re-run clean Gate-2 evaluations on `r2b`, `r2c`, `r2d` (with `RF_SEASONAL` disabled in headless Angband):**
   ```sh
   scripts/run-dagger-matrix.sh --round r2 --winner r1a \
     --only r2b-ctx0,r2c-denoised,r2d-caster2x --eval-only --force
   ```
   Then update Section 6.4 with the clean 100-game paired numbers from `runs/matrix-m03/leaderboard.txt`.
2. *(If `r2c-denoised` improves `t=0.8`)* **Test pure cold-U-turn denoising without `--drop-death-bursts`:**
   - Filter with `--no-drop-death-bursts --drop-cold-uturns --max-rest-frac 0.50` so all `54,605` danger bursts are retained while still removing the `18,089 (9.5%)` cold exploration U-turns.
3. **Gate 3 Confirmation (`scripts/run-dagger-matrix.sh --round confirm --only <top1>,<top2>`):**
   - Test `bc-only`, `full-t1.0`, `full-t0.8`, `full-t0.6` (100 random games) + 100 `--fixed` Human Warrior games (`t=1.0` & `t=0.8`) against `bc-20261212-111551` (`5.99` Warrior benchmark) to verify `t=0.6` stability and confirm zero deep-Warrior regression.
4. **DAgger Iteration 2 (True On-Policy Progression):**
   - Roll out the **confirmed winner** at its optimal temperature range (e.g. `temps=0.9,0.8,0.7,0.6`) via `scripts/collect-dagger-100.sh --model runs/dagger-m03-<winner> --decisions 2000000` so collection samples **Depth 4–10 mistakes** rather than `bc-20261212`'s Depth 1–3 mistakes.
5. **Revisit Phase 4B ReST (`rl-mode rest`)** *only after* the multi-iteration DAgger checkpoint locks in stable `t=0.7–0.8` play and higher Caster survival.
