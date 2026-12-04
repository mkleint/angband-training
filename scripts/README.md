# Training & Evaluation Scripts

Run all scripts from `angband-traning/` (each script `cd`s to `angband-traning/` automatically, so calling `./scripts/<name>.sh` or `scripts/<name>.sh` both work). Every script accepts `-h` / `--help`.

## Script Overview

| Script | Purpose |
|---|---|
| `build-angband.sh` | Builds `../angband` with Borg + curses + headless frontends (`Makefile.std`). |
| `collect.sh` | Runs `N` headless Borg supervisors recording `.btr.zst` traces into `data/<timestamp>/`. |
| `status.sh` | Shows live decision count, throughput, disk usage, deaths, and ETA for a `collect.sh` dir. |
| `train-bc.sh` | Trains or resumes `BcPolicy` (key-sequence behavior cloning) in chunked JVM runs; outputs `runs/bc-<ts>/`. |
| `train-gear.sh` | Extracts `.gpair.gz` pairs (if missing or `--reextract`) and trains `GearScorer` (Module A); outputs `runs/gear-<ts>/`. |
| `train-store.sh` | Extracts `.sdec.gz` store decisions (optionally scored with `--gear-model`) and trains `StorePolicy` (Module B); outputs `runs/store-<ts>/`. |
| `play-bc.sh` | Plays `N` parallel headless games with `BcPolicy` (+ optional Gear/Store modules); outputs `runs/play-<ts>/`. |
| `eval-sweep.sh` | Runs a grid of `BcPlay` configs (temperatures, module ablations, switches) and builds `comparison.txt` & `comparison.csv`. |
| `pipeline.sh` | Orchestrates `[build-angband] -> [collect] -> train-bc -> train-gear -> train-store -> eval-sweep` in dependency order. |

---

## Dependency Order

`StoreExampleExtractor` precomputes gear upgrade scores for store wares and inventory items when `--gear-model` is provided. Whenever traces or `GearScorer` change, update models in this order:

1. `train-bc.sh` *(independent of Gear/Store)*
2. `train-gear.sh --reextract`
3. `train-store.sh --reextract --gear-model <new-gear-dir>`
4. `play-bc.sh` or `eval-sweep.sh`

`pipeline.sh` enforces this order automatically.

---

## `eval-sweep.sh` Examples

By default, `eval-sweep.sh` auto-discovers the newest `runs/bc-*`, `runs/gear-*`, and `runs/store-*` checkpoints, compiles Java once, runs all configs with the same RNG `--seed` for fairer comparison, and updates `comparison.txt` + `comparison.csv` after **each** config finishes.

```sh
# 1. Full 9-config module + temperature ablation (60 games per config):
scripts/eval-sweep.sh --preset default --games 60

# 2. Fast 4-config check (~15-25 min: bc-only, gear-autowield, full-t1.0, full-t0.7):
scripts/eval-sweep.sh --preset quick --games 30

# 3. Temperature curve (0.0, 0.3, 0.6, 0.8, 1.0, 1.2) on Human Warriors only
#    (--fixed removes random race/class noise when sample sizes are small):
scripts/eval-sweep.sh --preset temps --fixed --games 50

# 4. Module & threshold switches (--no-auto-study, --wield-margin, --leave-bias):
scripts/eval-sweep.sh --preset switches --games 50

# 5. Custom ad-hoc sweep (@GEAR@ and @STORE@ expand to auto-discovered model paths):
scripts/eval-sweep.sh --games 50 \
  --spec "bc-only:--temperature 1.0" \
  --spec "eager-wield:--gear-model @GEAR@ --auto-wield --wield-margin 0.4 --store-model @STORE@" \
  --spec "eager-leave:--gear-model @GEAR@ --auto-wield --store-model @STORE@ --leave-bias 0.75"

# 6. Preview resolved models and exact BcPlay commands without running games:
scripts/eval-sweep.sh --dry-run --preset default

# 7. Resume an interrupted sweep (completed <out>/<label> dirs are skipped unless --force):
scripts/eval-sweep.sh --out runs/sweep-20261203-220000 --preset default --games 60

# 8. Summarize existing play-* or sweep-* folders without playing new games:
scripts/eval-sweep.sh --summarize-only runs/play-2026*
scripts/eval-sweep.sh --summarize-only runs/sweep-20261203-* --out runs/compare-latest
```

### Columns in `comparison.txt`

| Column | Meaning |
|---|---|
| `n` | Completed games in `games.csv` |
| `d_mean`, `d_med`, `d_p90`, `d_max` | Mean, median, 90th-percentile, and best `max_depth` |
| `d>=5%` | Share of games reaching dungeon level 5+ |
| `clvl` | Mean `max_clvl` |
| `stuck%` | Share of games terminated by `--stuck` (no game turns advancing) |
| `froz%` | Share of all actions where game `turn` did not advance |
| `town%` | Share of games ending with `max_depth == 0` (died/stuck in town) |
| `starv%` | Share of games whose cause of death was `starvation` |
| `awld/g` | Mean `GearScorer` auto-wields per game |
| `buys/g` | Mean `StoreController` purchases per game |
| `warrior / hybrid / caster_depth` | Mean `max_depth` (and game count) split by class archetype |

---

## `pipeline.sh` Examples

`pipeline.sh` writes trained artifacts into standard `runs/{bc,gear,store,sweep}-<ts>` directories (so standalone `play-bc.sh` and `eval-sweep.sh` find them automatically) and creates `runs/pipeline-<ts>/` with symlinks (`bc`, `gear`, `store`, `sweep`), `pipeline.log`, `manifest.txt`, and `comparison.{txt,csv}`.

```sh
# 1. Dry-run: inspect planned stages and exact commands without executing:
scripts/pipeline.sh --dry-run --bc-decisions 50000000 --eval-preset default

# 2. Full rebuild from scratch on existing data/ (BC 50M + Gear + Store + quick sweep):
scripts/pipeline.sh --bc-decisions 50000000

# 3. Fine-tune existing BC at lower LR + rebuild Gear & Store + full 9-config sweep:
scripts/pipeline.sh --bc-resume latest --bc-lr 1e-4 --bc-decisions 20000000 --eval-preset default

# 4. Rebuild only Gear + Store after feature changes (reuse existing BC) + switches sweep:
scripts/pipeline.sh --skip-bc --eval-preset switches

# 5. Retrain StorePolicy only (reusing existing BC, existing GearScorer, and cached .sdec.gz):
scripts/pipeline.sh --skip-bc --skip-gear --no-reextract --eval-preset quick

# 6. Rebuild Angband C binary, collect 2 hours of Borg traces, then train everything:
scripts/pipeline.sh --build-angband --collect-hours 2 --bc-decisions 50000000

# 7. Multi-iteration run (2 cycles of 30m Borg collection + BC resume + Gear/Store + quick sweep,
#    followed by a cross-iteration comparison table in runs/pipeline-<ts>/comparison.txt):
scripts/pipeline.sh --iterations 2 --collect-hours 0.5 \
  --bc-resume latest --bc-lr 1e-4 --bc-decisions 10000000 --eval-preset quick
```

---

## Individual Script Quick Reference

```sh
# Build headless + Borg Angband binary:
scripts/build-angband.sh

# Collect Borg traces with 12 instances for 4 hours (~100M decisions):
scripts/collect.sh -n 12 -t 4
scripts/status.sh data/<run-dir>

# Train individual models manually:
scripts/train-bc.sh --decisions 20000000 data
scripts/train-gear.sh --reextract data
scripts/train-store.sh --reextract --gear-model runs/gear-<ts> data

# Run a single BcPlay configuration:
scripts/play-bc.sh --games 100 \
  --gear-model runs/gear-<ts> --auto-wield \
  --store-model runs/store-<ts> \
  runs/bc-<ts>
```
