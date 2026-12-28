# Angband training

Tools for collecting Borg demonstrations and driving Angband from an agent.
The game-side changes live in the `../angband` clone; everything here only
uses the built binary.

## What's in the Angband clone

| Change | Purpose |
|---|---|
| `src/main-headless.c` (`-mheadless`) | Front end that draws nothing and skips delays. `-- -borg`: create a character, start the Borg, respawn after death, exit if game time stops passing. Default mode: write a frame to stdout every time the game waits for input and read one command from stdin; `-- -borgopts` sets the options the Borg uses (automatic pickup, no hitpoint warning, ...). Creates three off-screen sub-windows (inventory, equipment, monster list) that the game keeps up to date. |
| `src/ui-snapshot.[ch]` | Shared layout: 24x80 screen, four 24x80 panels (the three sub-windows above, plus a spells panel drawn from the game state) and 16 status values. Used by both the trace and the agent frames, so demonstrations and live observations match. |
| `src/borg/borg-trace.[ch]` | With `BORG_TRACE=<file>[.zst]`, records one record per Borg decision: the screen before the decision and every key the Borg queued. |
| `src/borg/borg-io.[ch]`, `src/borg/borg.c` | Read-only access to the Borg's key queue; trace hooks around `borg_think()`. |
| `src/main.[ch]`, `Makefile.src`, `Makefile.std`, `Makefile.inc`, `configure.ac`, `CMakeLists.txt` | Build wiring (`--enable-headless`, `SUPPORT_HEADLESS_FRONTEND`; header dependencies of the new files). |

## Layout

```
scripts/build-angband.sh   build ../angband with Borg + curses + headless (Makefile.std, no autotools needed)
scripts/collect.sh         run N headless Borgs that write traces, restarting them as needed
scripts/status.sh          progress, rate, ETA and disk use of a collection run
scripts/train-bc.sh        train the behavior-cloning model (see docs/experiments-log.md & docs/bc-policy-v2-plan.md)
scripts/train-gear.sh      extract gear pairs and train GearScorer (Module A)
scripts/train-inven.sh     extract pack composition pairs and train InvenScorer (Module C)
scripts/train-store.sh     extract store decisions and train StorePolicy (Module B)
scripts/play-bc.sh         play games with a trained model; reports depth, level, causes of death
scripts/eval-sweep.sh      run a grid of BcPlay configs (temps, switches, ablations) into comparison.{txt,csv}
scripts/pipeline.sh        end-to-end dependency-ordered rebuild (collect -> bc -> gear -> store -> eval-sweep)
config/borg-overrides.txt  appended to the stock borg.txt (random respawn, no map dumps)
java/                      dependency-free Java 17+ tools (also a Maven project: see pom.xml)
  Snapshot, Keys           the shared binary layout and keycodes
  TraceReader, TraceStats  read traces / sanity-check a dataset
  AngbandEnv               reset()/step() wrapper around `angband -mheadless`
  RandomAgent              smoke test + throughput benchmark for AngbandEnv
  items/                   item letters <-> item kinds in actions, substitute items
  spells/                  SpellPanel: parses the snapshot's spells panel
java/resources/            items.txt (generated item catalog), class-books.txt and spells.txt (generated:
                           books per class, spells and whether they are aimed), item-groups.txt
                           (substitutes, items and spells)
data/                      collection output (created by collect.sh)
docs/examples/             sample Borg decisions: screen as captured vs. tensors fed to training
```

## Building the Java tools

`mvn package` compiles `java/src` into `target/` (Java 17+). `java/build.sh` and
`java/run.sh` still work and use `java/out`.

## Quick start

```sh
scripts/build-angband.sh
scripts/collect.sh -n 12 -t 4          # ~100M decisions in ~3-4 h on an M4 Pro
scripts/status.sh data/<run>           # in another terminal
java/run.sh TraceStats --show 3 data/<run>
java/run.sh RandomAgent -p 12 -s 3000  # check the agent interface
```

`collect.sh` stops on Ctrl-C or after `-t` hours. Every instance shuts down
cleanly (SIGTERM), so trace files are always complete zstd streams.

## Measured on this machine (M4 Pro, 12 cores)

- Headless Borg collection, 12 instances: ~8-9k decisions/s total
  (tmux + curses managed ~6.6k/s).
- Trace size (v3, with the spells panel): ~29 KB raw per decision, ~87
  bytes compressed (panels rarely change between decisions), so 100M
  decisions are ~8.7 GB on disk. v2 (no spells panel) was ~76 bytes, v1
  (screen only) ~53.
- 10 instances with panels: ~10k decisions/s total; the panels cost no
  measurable collection speed.
- Agent interface, 12 random walkers: ~15k steps/s.
- Characters die often; with random respawn a 3-minute run produced 48
  characters, which gives the dataset varied early-game coverage.

## Trace format (`.btr`, optionally zstd-compressed)

Native little-endian. Header: `"BTRC"`, u32 version (3), u32 snapshot bytes
(28868), u32 rows (24), u32 cols (80), u32 nstats (16), u32 npanels (4).
Then per decision:

```
u32 seq, u32 life              life increments when a new character starts
snapshot (28868 bytes):
  i32 stats[16]                depth, max_depth, lev, max_lev, exp, max_exp, chp, mhp,
                               csp, msp, au, turn, food, race, class, is_dead
  u16 cursor_x, cursor_y
  u16 chars[24*80]             row major
  u8  attrs[24*80]             Angband colour indices
  u16 panel_chars[4][24*80]    inventory, equipment, monster list sub-windows; spells
  u8  panel_attrs[4][24*80]
u16 nkeys, u16 reserved
u32 queued_direction           direction queued this decision, sent only if asked (0 = none)
u32 keys[nkeys]                keycodes, see Keys.java / src/ui-event.h
```

The spells panel lists every spell of the player's class in book order:
rows 0-23 of columns 0-39, then of columns 40-79, one entry each:

```
1aa Magic Missile         1   1  13% L
```

book number (class book order), the book's inventory letter (`-` if not
carried), the spell's letter in the book's menu (so `m` + these two letters
casts it), name, level, mana, fail rate (without the penalty for missing
mana), status: `L` learned, `U` learned but untried, `S` learnable now, `N`
level reached but no free spell slot, `F` forgotten, `-` level too high.
Colours follow the game's spell menu. Blank for classes without spells.

Version 1 (no panels) and 2 (no spells panel) traces are rejected by
`TraceReader`.

## Agent protocol (`angband -mheadless -n -u<name> -d... -- [-fixed] [-borgopts]`)

Whenever the game waits for a key it writes `"AFRM"`, u32 seq and one
snapshot to stdout, then reads one line from stdin:

- `key <code> [<code> ...]` push decimal keycodes
- `text <string>` push the characters of a string
- `quit` exit without saving

Character creation is handled before the first frame (random by default,
Human Warrior with `-fixed`). `AngbandEnv` gives each instance its own temp
user/save directories and can dismiss `-more-` prompts automatically.

## Known issues

- The Borg sometimes gets stuck answering a prompt without game time passing
  (seen: pressing `1` at "Inscribe which item?" right after a respawn). The
  headless watchdog exits after 20,000 such actions and `collect.sh` restarts
  the instance, so at most a few seconds of junk end up in a trace. Filter
  out stretches where `turn` does not change before training.
- Multi-key Borg commands (e.g. `q` + item letter, `+` + direction) are
  stored as full key sequences. The training code turns item letters into
  item kinds (`angband.training.items`, see `docs/archive/HANDOVER-2026-12-11.md` section 4b).
- The Borg reads game memory as well as the screen. The inventory,
  equipment, monster list and spells panels close most of that gap (the
  item text is what the Borg itself parses); other internal state is still
  unseen.
- The Borg's own notes (`# ...`) go into the message log, and its warnings
  can reach the main screen's message line. The message window is
  deliberately not a panel for this reason.
- Ctrl-E swaps the inventory and equipment windows' contents. The Borg
  doesn't press it; an agent shouldn't either.

## Current status, models & experiments

- [`STATE.md`](STATE.md) — active phase, live runs, and immediate next milestone.
- [`REGISTRY.toml`](REGISTRY.toml) & `runs/champions/` — canonical dataset catalog and symlinks to champion checkpoints.
- [`docs/experiments-log.md`](docs/experiments-log.md) — consolidated experiment ledger, paired sweep results, and *"Do Not Repeat"* rules.
- [`docs/phase-4b-rl-guide.md`](docs/phase-4b-rl-guide.md) — Phase 4B outcome-weighted self-play (`--rl-mode rest`) guide.
