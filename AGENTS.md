# Angband Training & Agents (`angband-traning/`)

Java 17 + Maven + DJL 0.40.0 (PyTorch 2.7.1 / Apple MPS) training, auxiliary modules, DAgger/RL pipelines, and `BcPlay` evaluation harness. *(Note: directory name on disk is spelled `angband-traning`.)*

## Build, Test & Scratch Rules

- **Compile & unit tests:** `mvn test` (JUnit 5 suite under `java/test/angband/training/`). If `mvn` isn't on `PATH`, scripts fall back to `/Applications/Apache NetBeans.app/Contents/Resources/netbeans/java/maven/bin/mvn`.
- **Live-process guard:** **Never run `mvn clean`, `mvn compile`, or `mvn test` while a live `BcPlay`, `BcTrain`, or `DaggerCollect` JVM is running** — active processes load classes from `target/classes` and saturate the single MPS GPU. Check `../scripts/workspace-status.sh` first.
- **Scratch policy:** Permanent tests go in `java/test/`. Ad-hoc experiments, one-off diagnostics, and micro-benchmarks go in `scratch/<topic>/` (git-ignored), **never** `/tmp` or `/private/var/folders/...`.

## Code & Artifact Map

- `STATE.md` — Living 45-line summary of active phase, live runs, and immediate next step.
- `REGISTRY.toml` & `runs/champions/` — Canonical dataset catalog and symlinks to current best checkpoints.
- `docs/experiments-log.md` — Full scientific ledger, paired sweep tables, and §1 *"Do Not Repeat"* rules.
- `java/src/angband/training/`
  - Root: `Snapshot`, `Keys`, `TraceReader`, `TraceWriter`, `TraceStats`, `AngbandEnv`, `MpsAutoreleasePool`.
  - `bc/`: `BcPolicyV2` (38 stats, IMPALA ResNet + attention panels + 768 LSTM + 512 decoder), `BcTrain`, `BcPlay`, `ObservationEncoder`, `ActionCodec` (`VOCAB=509`), `BatchLoader`, `DaggerCollect`, `DaggerFilter`, `BorgLoopFilter`, `DeathTailFilter`, `LifeIndex`, `StatusParser`.
  - `gear/`: `GearScorer`, `CombatCalc` (exact Angband 4.2 blows/DPS/encumbrance), `GearFeatureEncoder`, `GearPairExtractor`, `GearTrain`.
  - `inven/`: `InvenScorer` (`--inven-model` / `--auto-inven` pack composition scorer), `InvenFeatureEncoder`, `InvenPairExtractor`, `InvenTrain`.
  - `store/`: `StorePolicy`, `StoreController`, `StoreScreen`, `TownMemory`, `StoreExampleExtractor`, `StoreTrain`.
  - `items/` & `spells/`: `ItemCatalog[Gen]`, `ItemActions` (letter ↔ item-kind token symbolization & substitutes), `ItemGroups`, `SpellPanel`.
- `scripts/` — `build-angband.sh`, `collect.sh`, `collect-dagger-100.sh`, `train-{bc,dagger,gear,inven,store}.sh`, `play-bc.sh`, `eval-sweep.sh`, `run-dagger-matrix.sh`, `pipeline.sh` (see `scripts/README.md`).

## DJL / Apple MPS Landmines

1. **Device handle:** Always use `Device.of("mps", 0)`. `Device.fromName("mps")` returns `mps(-1)` while tensors report `mps(0)`, crashing DJL's `ParameterStore` with an NPE.
2. **Metal memory:** Wrap native tensor step/batch loops in `MpsAutoreleasePool` to prevent Metal autorelease pool leaks across long runs.
3. **Contiguous NCHW:** Never pass channels-last transposed views directly into `Conv2d` on MPS (~6× backward slowdown); reshape to force contiguous NCHW (`BcPolicyV2.glyphs()`).
4. **CPU inference portability:** Auxiliary models (`GearScorer`, `InvenScorer`, `StorePolicy`) must load cleanly on CPU as well as MPS (`GearAndStoreCpuLoadTest`, `InvenCpuLoadTest`).

## Non-Negotiable Modeling & Eval Rules (Full detail in `docs/experiments-log.md` §1)

- **No causal-confusion shortcuts:** Never feed `prevAction`, `turn_frozen`, or `frozen_streak` into `BcPolicyV2`, and keep `--non-move-weight 1.0`.
- **Training defaults:** Keep `BorgLoopFilter`, `DeathTailFilter` (keyed on mid-file `life` transitions, not `isDead`), 32 lanes, and evaluate **EMA checkpoints (`bc-ema-*.params`)**.
- **DAgger math & shutdown:** Keep `contextSteps=12` (~45% `actionMask=0`, so raw `--dagger-frac 0.20..0.28` ≈ `11..16%` effective). **Never stop `DaggerCollect` with `Ctrl-C`** (`TraceWriter` buffers 1 MB in RAM without a shutdown hook and leaves truncated `.zst` files; exit via `--decisions`). Do not pool stale off-policy DAgger iterations (`iter-03` + `iter-04` regressed vs `iter-04` alone).
- **Paired helper hygiene:** Always hold `GearScorer`, `InvenScorer`, and `StorePolicy` versions fixed across A/B policy comparisons (and check `bc-only` negative control via `sweep-analyzer`).
