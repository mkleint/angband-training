# Handover: training an AI to play Angband

Last updated: 2026-12-11

## Goal

Train a model to play Angband on a single Mac mini (M4 Pro, 12 cores,
64 GB). The plan is to first copy the Borg (Angband's built-in hand-coded
bot) using behavior cloning, then improve on it with reinforcement learning.

Origin: a Claude chat (https://claude.ai/share/a0aa1f81-7124-460e-8ea4-1b35ae013343)
proposed the plan along with Python sketches (`angband_env.py`,
`borg_trace.c`, `borg_demo_loader.py`). Those sketches were reviewed and
replaced by the code described below.

## Repository layout

```
/Users/mkleint/NetBeansProjects/angband/
  angband/           git clone of Angband 4.2.6-267 (base commit 42cd156ac); game-side changes, uncommitted
  angband-traning/   training tools (folder name has a typo); git repo, Maven project
    HANDOVER.md      this file
```

## Working conventions

- **Permanent unit tests go in `angband-traning/java/test/`** (JUnit 5,
  run with `mvn test`). **Ad-hoc experiments and benchmarks go in
  `angband-traning/scratch/`**, not in `/private/var/folders/...` or other
  system temp directories, so the user can review them. `scratch/` is
  git-ignored. Use one subfolder per experiment (for example
  `scratch/djl-mps-test/`), and keep build output and bulky data out of it
  where possible.
- Collected traces still go in `angband-traning/data/` (also git-ignored).

## 1. Review of the original chat (summary)

The overall plan was sound. These parts were wrong or wouldn't have worked:

- **Borg availability:** the chat said "APWBorg lags behind releases". In
  fact the Borg is part of this tree (`src/borg/`) and is built by default.
  It already supports endless play (`borg_cheat_death` or respawn,
  `cheat_live`).
- **Speed of the pty + pyte wrapper:** `step_timeout = 0.05` capped each
  game at about 20 steps/s, not the "thousands" the chat claimed.
- **Wrapper start-up:** `chdir` followed by `execve("./angband")` would fail.
  `HOME` isolation also does nothing for `--with-no-install` builds, which
  need `-duser= -dsave=` instead.
- **Colours and XP:** `hash(c.fg)` gives different colour IDs in each
  process. The XP regex reads `NXT` (XP still needed), which goes down as
  you gain XP.
- **Item choice:** quaff and read always picked item `a`, so the item the
  Borg actually chose was lost.
- **Trace hook:** the Borg often moves with a `+` or `;` prefix plus a
  direction, and sends some directions only when asked. Keeping just the
  first key per decision would have thrown away much of the movement.
- **Wide characters:** `& 0xFF` truncation breaks Unicode map symbols.
- **Hidden information:** the Borg reads game memory directly (inventory,
  spells), so cloning it from the screen alone means learning from less
  than it saw. Partly fixed: the snapshot now includes the inventory,
  equipment and monster list (section 3).

**Language choice:**

- Bash: running and supervising the games.
- C: a headless frontend that talks over pipes, with no pty needed.
- Java: environment client, trace reading and actor processes.
- Training: Java with DJL (PyTorch engine) **can train on the Mac GPU
  (MPS)**. Verified 2026-11-16 with DJL 0.40.0 / libtorch 2.7.1 (the stock
  `osx-aarch64` "cpu" download already includes MPS). A 3.4M-parameter
  CNN+LSTM (21×21×16 input, sequences of 32, 40 actions, Adam) trained at
  28.7 ms per 1,024 decisions on MPS (~35.7k decisions/s), against 611 ms
  on CPU (~21× slower). The loss curves matched on both devices.
  Inference for 12 games: 0.61 ms per call on MPS, 1.15 ms on CPU.
  - **Pitfall:** use `Device.of("mps", 0)`. `Device.fromName("mps")`
    gives `mps(-1)`, while tensors report `mps(0)`, so the trainer's
    `ParameterStore` lookup fails with an NPE.
  - Test project: `angband-traning/scratch/djl-mps-test`
    (`MpsTrainTest.java`, its own `pom.xml`).
  - DJL (BOM 0.40.0: `api`, `pytorch-engine`, `slf4j-simple`) is a
    dependency in `angband-traning/pom.xml`.
  - Not yet tested: real data loading (zstd, copying to the GPU),
    embedding layers, saving and loading models for actors.
  - Python + PyTorch remains an option, mainly for ready-made RL libraries
    (PPO) in phase 8.

## 2. Measurements

| Setup | Throughput |
|---|---|
| Borg via curses in tmux, 1 instance | ~1,280 decisions/s |
| Borg via curses in tmux, 12 instances | ~6,600 decisions/s (CPU saturated, ~1/3 system time) |
| **Headless Borg + tracing, 12 instances** | **~8,200–9,000 decisions/s** |
| Agent interface (`AngbandEnv`), 12 random walkers | ~15,000 steps/s |

- **Trace size (v3, with the spells panel):** about 29 KB raw per decision
  and about 87 bytes with zstd. 100M decisions ≈ 8.7 GB; 1B ≈ 87 GB. (v2,
  without spells: 23 KB raw, 76 bytes compressed; v1, screen only: 5.8 KB
  raw, 53 bytes compressed.)
- **Collection with panels:** 10 instances gave ~10k decisions/s, the same
  as without panels.
- **Time to collect at ~8.5k/s:** 10M takes ~20 min, 100M ~3.3 h, 1B ~33 h.
- **Variety:** a 3-minute run produced 48 characters (random respawn after
  each death).
- **Trace contents:** first keys are about 87% movement digits; 91% of
  decisions are a single key.
- **Game delay:** with curses, the default `delay_factor` of 40 makes the
  Borg sleep 1.6 s per decision. The headless frontend skips all delays.
- **Starting the Borg under curses:** Ctrl-Z can't be used because it
  suspends the process. Use Enter → Hidden → "Borg commands" instead. The
  headless frontend handles this itself.

## 3. Changes in `angband/` (uncommitted)

New files:

- **`src/main-headless.c`:** the `-mheadless` frontend. It draws nothing,
  and `TERM_XTRA_DELAY` does nothing.
  - **Character creation:** answers the birth screens by reading the screen
    text. The character is random by default (`@`); `-fixed` gives a Human
    Warrior.
  - **`-- -borg`:** opens the Borg prompt via Ctrl-Z → `y` → `z` and sets
    `screensaver = true` so the Borg uses `cheat_live` and respawns. If the
    Borg stops, it is restarted (up to 1,000 times).
  - **Watchdog:** in Borg mode, if game `turn` doesn't change for 20,000
    polls, the process calls `quit()` so a supervisor can restart it.
  - **Agent mode (default):** whenever the game blocks for input it writes
    `"AFRM"`, u32 seq and a snapshot to stdout, then reads one line from
    stdin: `key <codes...>`, `text <str>` or `quit`. End of input quits.
  - **`-- -borgopts`:** in agent mode, sets the options the Borg sets for
    itself (`borg_reinit_options()`) once the character exists. The ones
    this version has are `pickup_always` on (default off), `pickup_inven`
    on, `use_old_target`, `show_flavors`, `auto_more` and
    `rogue_like_commands` off, plus `hitpoint_warn = 0` (default 3, which
    changes the HP colour and adds warning messages). Without it, a cloned
    agent would have to press `g` to pick up items, which the Borg never
    needs to.
- **`src/ui-snapshot.[ch]`:** the shared 28,868-byte snapshot: 16 × i32
  stats, cursor, 24×80 u16 characters and 24×80 u8 attributes, then four
  **panels** (24×80 characters + attributes each): inventory, equipment,
  monster list and spells. The first three are window panels
  (`SNAPSHOT_NWINDOW_PANELS`); each is copied from the first sub-window
  (`angband_term[1..7]`) whose `window_flag` has `PW_INVEN`, `PW_EQUIP` or
  `PW_MONLIST`, and is blank if there is none (for example under curses).
  - **Headless sub-windows:** `main-headless.c` creates three off-screen
    terms (`angband_term[1..3]`) and, when the game first waits for a key,
    sets their flags with `subwindows_set_flags()`. It can't do this
    earlier, because `textui_init()` resets the flags. The game redraws
    them through its own events; nothing is drawn. Both an INVEN and an
    EQUIP window must exist, or item prompts flip the window's contents
    (`ui-object.c`).
  - **No messages panel:** the Borg's `borg_note()` writes its reasoning
    (`# Flowing toward ...`) into the message log, so a message window
    would leak it.
  - Item letters skip h, j, k and l (`all_letters_nohjkl`).
  - Checked on 461k decisions: no blank panels, and after a quaff/read
    the next record's inventory row has changed in 487 of 490 cases, so
    the panels are current when the trace snapshot is taken.
  - **Spells panel** (`SNAP_PANEL_SPELLS`, added 2026-11-19): drawn by
    `take_spells()` from the game state, because 4.2 has no spell window.
    Every spell of the class in book order, two columns of 24 entries,
    each `1aa Magic Missile         1   1  13% L`: book number, the book's
    inventory letter (`-` if not carried), spell letter in the book's
    menu, name (20 columns), level, mana, fail rate, status (L learned,
    U untried, S learnable now, N level reached but no free slot, F
    forgotten, - too high). The fail rate is `spell_chance()` with the
    missing-mana penalty left out (csp is raised to the spell's mana for
    the call and restored), so the panel doesn't change with every SP
    point; the necromancer's lit-grid penalty, fear and stun are in.
    Colours as in the game's spell menu. Parsed in Java by
    `angband.training.spells.SpellPanel`.
- **`src/borg/borg-trace.[ch]`:** enabled by the `BORG_TRACE=<path>`
  environment variable. Format version 3 (v2 added `npanels` and the
  window panels, v3 the spells panel); older files are rejected by
  `TraceReader`.
  - A path ending in `.zst` is piped through `zstd -3`.
  - The screen is captured before `borg_think()`; the queued keys are
    collected after it.
  - `life` increments whenever the game turn goes backwards (a new
    character).
  - The queued direction is recorded only if it was queued during that
    decision, tracked with a serial counter.
  - Every 2,000 decisions it writes `<path>.progress`.
  - The file is closed with `atexit`, so SIGTERM and the watchdog leave
    valid files.

Modified files:

- **`src/borg/borg-io.[ch]`:** `borg_peek_keys()`,
  `borg_peek_queued_direction(uint32_t *serial)` and the serial counter.
- **`src/borg/borg.c`:** trace begin/end calls around the
  `while (!borg_think())` loop.
- **`src/main.[ch]`:** registers the `headless` module.
- **`src/Makefile.src`:** `ui-snapshot.o`, `borg/borg-trace.o`,
  `HEADLESSMAINFILES`.
- **`src/Makefile.std`:** `SYS_headless` and `SYS_headless_objs`.
- **`src/Makefile.inc`:** hand-written header dependencies for
  `ui-snapshot.o`, `main-headless.o` and `borg/borg-trace.o` (appended at
  the end), so a change to `ui-snapshot.h` rebuilds everything that uses
  the struct.
- **`configure.ac`:** `--enable-headless`.
- **`CMakeLists.txt`:** `SUPPORT_HEADLESS_FRONTEND` and the new source
  files.

**Not yet verified:** the autotools and CMake builds (neither tool is
installed on this Mac) and the Windows build. `borg-trace.c` maps
`popen`/`pclose` to `_popen`/`_pclose` on Windows, but that is untested.
`Makefile.inc` wasn't regenerated with `make depgen`; the new files have
hand-written entries at its end.

## 4. Files in `angband-traning/`

```
README.md                  usage, trace format, agent protocol, known issues
.gitignore                 data/, java/out/
scripts/build-angband.sh   builds ../angband via Makefile.std (clang, Borg + curses + headless); replaces
                           ../angband with a fresh copy (macOS kills a binary overwritten in place)
scripts/collect.sh         -n instances -t hours -o dir; one supervisor loop per instance; Ctrl-C/-t stops cleanly
scripts/status.sh          per-instance progress, total rate, ETA to 10M/100M/1B, disk, deaths
scripts/train-bc.sh        build + run BcTrain (default data/, output runs/bc-<timestamp>/, caffeinate)
scripts/play-bc.sh         build + run BcPlay (default: newest checkpoint, output runs/play-<timestamp>/)
config/borg-overrides.txt  appended to stock borg.txt: random respawn, no map dumps, death log on
java/build.sh, run.sh      javac --release 17 into java/out; run.sh <Class> args
java/src/angband/training/
  Snapshot.java            parse the shared snapshot
  Keys.java                keycodes (ESC 0xE000, Enter 0x9C, arrows 0x80-0x83) + describe()
  TraceReader.java         read .btr / .btr.zst (via `zstd -dc`)
  TraceStats.java          dataset sanity check: counts, characters, depth histogram, key histograms, --show N
  AngbandEnv.java          reset()/step(int...)/type(String); own temp dirs per instance; auto-dismiss -more-;
                           optional -borgopts (5-argument constructor)
  RandomAgent.java         smoke test + benchmark (-p parallel -s steps)
java/src/angband/training/bc/   behavior-cloning input pipeline (see section 4a)
java/src/angband/training/items/  item letters <-> item kinds, substitutes (see section 4b)
java/src/angband/training/spells/ SpellPanel: parses the snapshot's spells panel (section 3)
java/resources/angband/training/items/  items.txt, class-books.txt, spells.txt (generated), item-groups.txt (hand-written)
java/test/angband/training/  JUnit 5 unit tests (`mvn test`): AngbandEnvDeterminismTest,
                           bc/{BcPlayTest,BcPolicyV2Test,DeathTailFilterTest},
                           gear/GearCatalogTest, items/ItemActionsTest
docs/examples/             8 sample decisions, each as captured (screen, colours, panels, stats, keys) and as
                           encoded for training (Batch arrays); screens.html shows them in colour.
                           Regenerate with bc.BcExamples (see docs/examples/README.md)
scratch/                   reusable ad-hoc tools & benchmarks (git-ignored):
                           bc-v2-bench/ (MPS op/layer/leak benchmarks), diag-v2/ (MakeSwa, MpsVsCpuTest),
                           djl-mps-test/ (standalone MPS repro), item-actions/Dump.java,
                           key-analysis/ (KeySeqStats, ScreenStats), move-vs-attack/MoveAttackStats.java
```

Build with Maven (NetBeans' bundled `mvn` works). For a run classpath:
`mvn package dependency:build-classpath -Dmdep.outputFile=target/cp.txt`,
then `java -cp "target/classes:$(cat target/cp.txt)" <class> ...`.

## 4a. Behavior-cloning input pipeline (`angband.training.bc`)

Data facts it is built on (`data/20261116-095644`: 4 instances, 56 trace
files, ~3.9 GB):
- **Map symbols:** screens are plain ASCII (rare accented letters in
  names), with colours 1–28.
- **Player position:** exactly one `@` in the map area on 98.2% of
  screens; the other 1.8% are menus or stores with no map.
- **Keys:** the Borg sends only ASCII, Enter and Esc.
- **Action variety:** ~19k distinct key sequences. 80% of decisions are a
  single key; 99.93% fit in 31 keys.

**Action representation:** decided with the user to use **key sequences**.
The model generates the Borg's keys token by token (a small decoder), not
from a hand-made command set. The queued direction is appended as the last
key.

| Class | Job |
|---|---|
| `ActionCodec` | Converts between keys and tokens: PAD 0, BOS 1, EOS 2, UNK 3, ASCII 4–98, then Enter/Esc/Tab/BS/arrows, then one token per item kind from 107 (section 4b). VOCAB = 509, MAX_LEN = 32 including EOS. Longer actions or unknown keys are rejected (~0.15%). |
| `ObservationEncoder` | Full screen and the four panels as char IDs (ASCII → 0..94, other 95, pad 96) and colour IDs (pad 31). A 21×21 crop centred on `@`, limited to the map area (rows 1–22, cols ≥ 13). 15 normalised stats (depth/50, logs of exp/au/hp, hp and sp ratios, food, dead, has-`@`, caster). Race and class IDs. |
| `FrozenTurnFilter` | Drops runs of more than 200 decisions with an unchanged `turn` (stuck-Borg junk). Legitimate runs seen are at most ~130 long. |
| `Batch` | Plain arrays `[lanes, steps, ...]`. Panels are **deduplicated per batch**: `panelChars`/`panelAttrs` hold each distinct panel once, and `panelIndex [B,T,4]` points into them. Only ~10% of steps have a new inventory or equipment panel, ~13–18% a new monster list and 0.5% a new spells panel, so 32×32 batches have ~280 distinct panels instead of 4,096. Also `actionIn` (BOS + tokens, for teacher forcing), `actionOut` (tokens + EOS + PAD), `actionMask` (0 for dead, rejected) and `reset`. |
| `BatchLoader` | Background producer. Each lane streams one file in order; lane k of the next batch continues lane k (truncated BPTT, so the LSTM state can be carried over). `reset` = 1 at a new file or a new character. Files come from a shuffled queue that refills forever. Each lane's first file starts at a random offset (read from `.progress`), skipped in parallel. `split()` makes a deterministic train/validation split by file-name hash. |
| `BatchTensors` | `Batch` → named DJL `NDList` on a device. IDs become INT64 on the device. The distinct panels are padded to a multiple of 64 so MPS sees only a few shapes. |
| `BcExamples` | Writes `docs/examples/`: sample decisions as captured and as encoded. Uses `BatchLoader.encodeStep`, the same per-step encoding the loader uses. |
| `BcDataCheck` | Checks the pipeline: action round trip, tensor shapes and devices, value ranges, a decoded crop and action, throughput. |

Measured: ~90k decisions/s into MPS with panels (~300k/s without), with
32×32 batches and the copy at ~5 ms per batch. The first batch takes ~8 s because of the random-offset
skipping. That's far more than training needs (~35k/s). With 56 files a 5%
validation split is only 2 files; it gets better with more data.

```sh
java -cp "target/classes:$(cat target/cp.txt)" angband.training.bc.BcDataCheck --batches 200 --show 3 data
```

### Model and training

| Class | Job |
|---|---|
| `BcPolicy` | ~7.1M parameters (~6.7M before the spells panel). Char embedding (16 dims) + colour embedding (8 dims), shared by the screen, panels and crop. Two 3-layer CNNs (24×80 screen, 21×21 crop) → 256 each. Panels: a row encoder (three 1×3 convolutions along the line, then a full-width kernel → 48 per row), run once per distinct panel and looked up per step with `panelIndex`. The 4 × 24 row vectors are concatenated in order (row = item letter; the spells panel's row y holds spells y and y + 24) → 256. Stats + race/class embeddings → 64. Fuse → 512. A hand-written LSTM step loop (512) that zeroes its state where `reset` = 1. GRU key decoder (256): token embedding + LSTM context, initial state from the context. Outputs logits `[B,T,L,107]` plus the new h, c. |
| `IdEmbedding` | Minimal trainable lookup table (DJL's own embeddings are built for word or string keys). |
| `BcTrain` | Masked token cross-entropy and Adam (lr 3e-4, element clip 1). The decoder is truncated to the longest action in each batch. LSTM state is carried between batches per lane, with no gradient across batches. Validation runs on separate lanes. Writes `metrics.csv`, `run.txt` and `bc-NNNN.params`. `--resume DIR` loads the latest checkpoint (weights only; Adam state and the batch counter restart). The checkpoint must be loaded before the trainer is created, because the trainer caches the parameter arrays. |

`BcPolicy.core()` (observation encoders + LSTM) and `BcPolicy.decode()`
(key decoder) are also callable on their own; inference uses them to run
the encoders once per decision and the decoder once per generated key.

Run: `scripts/train-bc.sh [options] [trace dirs]` (`--help` for options).
Output goes to `runs/` (git-ignored). Accuracies are *teacher-forced*:
each key is predicted given the Borg's previous keys. "action" means every
key of a decision was right.

Measured: ~4,200 decisions/s on MPS with panels (10M ≈ 40 min); ~4,900–5,000
without. Encoding all 3,072 panels per batch instead of only the distinct
ones gave ~1,800 decisions/s. Per batch:
forward + loss 60 ms, backward 136 ms, step 8 ms. A smoke run on 200k
decisions reached validation loss 1.38, token accuracy 63% and exact
actions 44%, still improving (v1 data, before panels). Checkpoints from
before the panels can't be resumed (the model has new parameters).

**MPS pitfall:** feeding a transposed (channels-last-strided) tensor into
`Conv2d` makes its backward pass ~6× slower (whole model: 2,000 → 4,900
decisions/s). `BcPolicy.glyphs()` reshapes through 2-D to force a
contiguous NCHW copy.

Possible speed-ups (untested): bigger batches (`--lanes 64`), a stride-2
first convolution on the full screen (its CNN is the largest cost), and
running the decoder only for the first few keys of long actions.

### Playing with the model (`BcPlay`)

`scripts/play-bc.sh [options] [run dir | bc-NNNN.params]` (`--help` for
options) plays `--games` games, `--parallel` at a time, through
`AngbandEnv` with `-borgopts` and auto-dismissed `-more-`. Each step
batches every game's screen through `core()`. The LSTM state is carried per
game and zeroed when a new game starts. Keys are then decoded one at a time
(sampled at `--temperature`, default 1; 0 = greedy). PAD/BOS/UNK are never
picked, and EOS can't be the first key.

- **Queued directions:** the Borg sends its queued direction (open, close,
  disarm, aim, fire at target) only if the game asks, and the trace
  appends it to the keys. So an action ending in a digit 1–9 is sent
  without the digit first. The digit follows only if the message line then
  contains "direction". In 4.2 opening or closing with a single door next
  to the player picks the direction without asking, which is why this
  matters. Dropped digits are counted and logged.
- **Prompt escape:** a wrong item letter leaves the game at its prompt,
  where move keys do nothing, and the traces hardly ever show that state.
  After `--escape-after` (default 20) actions that changed neither the
  screen nor the game time, the player presses Esc. These presses are
  counted. A game ends on death, after `--stuck` (default 300) actions
  without game time, or after `--max-actions`.
- **Output:** `games.csv` (race, class, outcome, actions, game turns, max
  depth and level, Esc presses, directions sent or dropped, item
  substitutions, spells learned by auto-study, cause of death read from the
  tombstone) and `summary.txt` (outcomes, depth and level
  stats, causes of death, most common actions). For the first `--record`
  games it also writes `game-NNN-keys.txt` (one line per action, with
  `#` notes for dropped directions) and `game-NNN-last-screens.txt` (the
  last 300 screens).

First results (`bc-9766` = 10M decisions, CPU inference while training ran
on MPS, ~130 actions/s for 12 games).
Without the prompt escape, games got stuck at item prompts within a few
hundred actions. With it, 12 games of up to 5,000 actions gave 11 deaths and
1 limit. Max depth averaged 2.3 (median 2, best 9) and character level 2.7
(best 7). 18% of actions passed no game time. Deaths were mostly town and
early-dungeon monsters. Common model errors: wrong item letters, and the
Borg's targeting sequence (`*p<cursor moves>5f15`) with no target, which
turns the cursor moves into walking.

## 4b. Item tokens instead of item letters (`angband.training.items`)

Item letters move as the pack changes, so "quaff `d`" copied from the Borg
means nothing in another game. Actions now name the item's kind:
`qd` → `q <Potion of Cure Light Wounds>`, `*p445f05` →
`*p445f <Arrow> 5`. When playing, the kind is looked up in the current pack
and the current letter goes back in. If the item is missing, a substitute
from the same group can be used instead.

| Class / file | Job |
|---|---|
| `ItemCatalogGen` → `java/resources/angband/training/items/items.txt` | 402 item kinds from `../angband/lib/gamedata` (object.txt, the books in class.txt, artifact base kinds such as Phial), each with the singular and plural name the game shows (a port of `obj_desc_name_format`). Plus 8 "unknown \<type\>" entries for unidentified flavours: flavours are shuffled per character, so "Azure Potion" only means "some untried potion". The line number is the item id and token, so **regenerating after an Angband update changes tokens; retrain afterwards**. |
| `ItemCatalogGen` → `class-books.txt`, `spells.txt` | The spell books each class casts from (class index as in the CLASS stat, which follows class.txt order), used for the book masks below and to map a spell's book number to its item. Every spell name with whether casting it asks for a direction (any of its effects is aimed in `src/list-effects.h`, as `effect_aim()` decides) and the classes that have it. Reads `../../src/list-effects.h` relative to the gamedata directory. |
| `ItemCatalog` | Reads a panel row ("10 Potions of Cure Light Wounds  4.0 lb", "the Long Bow 'Belthronding' (x3) ...", "3 Azure Potions {??}") and returns its kind. It strips the count, article, weight, inscription and `(…)`/`[…]`/`<…>` parts (book titles are kept), and maps egos and artifacts to their base kind. It also knows each type's use command (q r u a z E). |
| `ItemActions` | Parses the Borg's command grammar. It finds the item selections: the item after a command (q r E F u a z v w b I k d { } m G), after any Esc/Enter and a `*p…` targeting prefix; the prompt switches `/`, `\|` and `-`; the command after an inscription (`{` item text Enter, as in `d` drop); and selling (`s` item) in a store. `symbolize()` turns those letters into item symbols (keycode `0x100000 + id`). `resolve()` turns symbols back into letters. `available()` gives the sampling masks. These stay letters: equipment slots (`t`, `A`; their letters are fixed per slot), floor items, store wares, spell letters, and any row that can't be recognised. |
| `ItemGroups` ← `item-groups.txt` | Hand-written groups of interchangeable items and spells (`spell:<name>`), weakest to strongest, e.g. heal (CLW potion, CLW staff, CSW, CCW, …), escape (Phase Door, Teleportation scroll and staff, Teleport Level), recall, mapping, food, the attack wands and rods, and arrows/bolts/shots. A missing item is replaced by the closest member in the pack, preferring the stronger one on a tie. Only the use commands (the key is changed to fit: Scroll → Staff of Teleportation is `r` → `u`) and `f` (fire) take substitutes. Groups are all aimed or all non-aimed, because the keys after the item (direction, target) are kept; `ItemGroups` checks this for spells, wands, potions, scrolls, staffs and food (not rods). Spells: see "Spell substitutes" below. |
| `ItemActionStats` | Coverage report on traces: selections per command, symbolized %, unrecognised rows, round trip. |

**Model and pipeline changes:** `ActionCodec` adds one token per item
(`ITEM_TOKEN_BASE` 107 + id, VOCAB 509). `BatchLoader.encodeStep`
symbolizes before encoding. `BcPlay` lets the decoder pick an item token
only where the key prefix ends at an item prompt. It only offers items that
fit the command: usable items or their substitutes for use commands, the
class's own books for `m`/`G` (any book for `b`), quiver ammo or
substitutes for `f`, and inventory items otherwise. The class's books are
never offered to `v` (throw) or `k` (ignore), and only spare copies to `d`
(drop) and `s` (sell). At an inventory or quiver prompt it also never picks
the letter of a recognised item, because the traces always name those by
token (a raw letter was how the model cast and threw with its book). Before
sending an action it resolves the symbols. A failed
lookup is replaced by Esc. Both cases are counted (`item_actions`,
`item_substitutions`, `items_not_found` in `games.csv`), and substitutions
are logged in the key logs. **Checkpoints from before this change can't be
loaded** (the token embedding and output layer grew).

Measured (`ItemActionStats`, 6M decisions from 4 files): 11.7% of decisions
contain an item selection. All inventory and quiver selections except 5 were
recognised. Resolving against the same screen gives back the Borg's exact
keys in 99.8% of cases. The rest pick the other of two stacks of the same
kind, e.g. two Phase Door stacks, one of them inscribed for dropping.
Training speed is unchanged (~3,800 decisions/s). A 300k-decision smoke
model played 12 games with no failed item lookups; its substitutes
included CSW for CLW and Ration of Food for Apple.
Checks: `java/test/angband/training/items/ItemActionsTest.java` (hand-made
snapshots), and `BcDataCheck` now reports the item round trip.

```sh
java -cp target/classes angband.training.items.ItemActionStats --limit 1500000 data/<run>
java -cp target/classes angband.training.items.ItemCatalogGen   # after an Angband update
```

### Spells (2026-11-19)

Casters did much worse than warriors (`runs/play-20261119-112816`, 300
games: 96–98% of Mages, Necromancers and Druids died at character level 1,
against 26% of Warriors). None of the recorded casters ever learned a
spell: `Study (n)` stayed on the status bar, SP never changed, and its
`m` casts did nothing. The Borg learns with `G` + book (+ spell for classes that choose), and
checks on the traces show why the model doesn't copy it:

- `G` is rare: 5–25 per character life, about 1 in 20,000 decisions. The
  Borg presses it within 1–3 decisions of a spell becoming learnable.
- `Study` on screen doesn't mean a spell can be learned: priests show it on
  56–90% of decisions, mostly because the next spell is in a book they
  don't have. The game then draws it dark grey instead of white.
- The Borg does throw, drop and sell books,
  but only ones its class can't use (a Rogue's *Attacks and Knowledge*, a
  Paladin's *Cleansing Power*) or spare copies (`da1<Enter>`). So the book
  masks above go by each class's book list, not by realm.

**Auto-study** (`BcPlay`, on by default, `--no-auto-study` turns it off):
after each action, if the status bar shows a white `Study (n)`, the cursor
is on `@` (the game waits for a command, not a prompt) and HP is at least
half, the player sends `G`, the first offered book that is the class's own,
and at "Study which spell/prayer/ritual?" the first spell marked `unknown`
(learnable). If nothing was learned (dark, blind, ...) it retries after 50
actions. `games.csv` has `spells_studied` and `study_failed`; key logs have
`# auto-study` notes. `G` is now an item command, so its book becomes an
item token in training data (100% of 56 `G` actions in 1.5M decisions).

**Spell state in the observation** (trace v3): the snapshot's fourth
panel lists the class's spells (section 3, `src/ui-snapshot.[ch]`). Checked
on 1.86M decisions from a 5-minute, 6-Borg collection:

- Every caster decision's panel parses (`SpellPanel`).
- Every Borg cast (`m` + book letter + spell letter, 67,610) names a spell
  the panel shows as learned; the 674 "misses" are store purchases (`mp`).
  Every white `Study` on the status bar coincides with an `S` spell in a
  carried book; the 10 `G` without one were in stores.
- The panel changes on 0.5% of decisions (necromancers 4.7%, moving
  between lit and dark grids), so it adds few distinct panels per batch.
- End to end: `BcDataCheck`, a 60-batch CPU `BcTrain` smoke run (7.1M
  parameters, loss 4.1 → 1.9) and `BcPlay` with that checkpoint (8 games,
  v3 agent frames, 8 spells auto-studied).

Checkpoints from before the spells panel can't be loaded (the panel head's
input grew), and v2 traces can't be read: collect again and retrain.

### Spell substitutes and throwing (2026-11-19)

**Spells in groups** (`item-groups.txt`): e.g. escape = Phase Door scroll,
Phase Door spell, Shadow Shift, Portal, Teleportation scroll, Teleport
Self, ...; heal starts with Minor Healing; attack has Magic Missile,
Nether Bolt, Stinking Cloud, Frost Bolt, ... next to the wands and rods of
similar strength. `ItemActions.resolve` reads the spells panel
(`SpellPanel.spells()`):

- A use command whose item is missing takes the closest member that can
  be used: an item in the pack, or a spell that is learned, whose book is
  carried, with enough SP, a fail rate of at most 35%
  (`SpellPanel.MAX_SUBSTITUTE_FAIL`) and no `Blind`/`Confused` on the
  status bar. The command and item become `m` + book letter + spell letter;
  the keys after them (direction, target) stay, so "aim a Wand of Magic
  Missile at the target" becomes `*p…maa5`.
- A cast (`m` + book + spell letter) of a spell that can't be cast now (not
  learned, book not carried, not enough SP, blind or confused) takes the
  closest usable member of its group: the Phase Door spell without SP
  becomes "read the scroll", an unlearned Electric Arc becomes Magic
  Missile. Without one the action fails and Esc is sent instead of keys
  that would land at the wrong prompt.
- Masks: a use command's item token is offered if a spell could stand in;
  after `m` + book only the letters of that book's spells that can be cast
  or substituted are offered (the old model cast unlearned spells with
  `mab`, `mac`).
- `games.csv` adds `spell_substitutions`. Checked with `ItemActionsTest`
  (hand-made panels), live ("aim a Wand of Magic Missile" without a wand →
  `maa2`, SP 2 → 1), and on the v3 test traces: all 54,800 Borg casts
  resolve to the same keys.

**Throwing:** if the pack, quiver or floor holds a throwing weapon (Flask
of oil, Dagger, Spear, Throwing Axe/Hammer, shots), `v` opens a "Throwing
items" list with its own letters, so the inventory letter of the action
picked nothing (or the wrong item) and the prompt stayed open; the next
actions' keys landed in it (2–7% of recorded actions began at that prompt;
once a "Drop which item?" prompt reached that way dropped the
Necromancer's only book). `BcPlay` now sends a throw in two parts: the
keys up to `v`, then `/` (to the inventory list) if the throwing list is
showing, then the letter and the rest. Counted as `throw_list_switches`.
The Borg sends inventory letters too; its traces never stall there because
it starts its next decision with Esc.

Possible next steps: preferring the stack the Borg would choose when two
stacks share a kind; putting floor items (`-`) and store wares into the
same scheme.

Typical use:

```sh
cd angband-traning
scripts/build-angband.sh
scripts/collect.sh -n 12 -t 4
scripts/status.sh data/<run>
java/run.sh TraceStats --show 3 data/<run>
java/run.sh RandomAgent -p 12 -s 3000
```

## 5. Known issues

- **Borg stuck after respawn:** seen while in town, pressing `1` at
  "Inscribe which item?" with game time frozen. The watchdog covers it, but
  the real fix belongs in the Borg's prompt and message handling. Three
  instances hit it in a 3-minute run.
- **Junk records:** up to about 20,000 records per stuck episode get into
  the trace. Filter out stretches where `turn` doesn't change before
  training.
- **Exit code:** `collect.sh` logged exit code 0 for watchdog exits. The
  script now captures `rc` properly, but this hasn't been checked again;
  `quit()`'s path may exit 0 anyway.
- **Multi-key commands:** handled by modelling actions as key sequences
  (section 4a). The queued direction is appended to the keys; when the
  actor replays an action, the game reads it at the direction prompt. That
  is untested against `AngbandEnv`.
- **Screen symbols:** the headless and curses builds show different map
  symbols (`.` and `·` for floor, because of the locale). Always use the
  same frontend for collection and for the agent; currently both use
  headless.
- **Big-picture limit:** cloning from the screen alone can't fully match
  the Borg, which reads game memory. The inventory, equipment, monster
  list and spells panels close most of that gap; other internal state is
  still hidden. The visible-item list (`PW_ITEMLIST`) was left out for
  now; adding it is one more entry in `ui_snapshot_panel_flags`.
- **Borg notes on screen:** Borg warnings use `msg()` and can appear on the
  main screen's message line in the traces. This hasn't been measured.
- **Ctrl-E** swaps the inventory and equipment windows. The Borg doesn't
  use it; keep it out of the agent's actions.
- **Temp data:** older test data is in
  `/private/var/folders/8g/psf4vnsd53b1rkhv7f6g7c7r0000gn/T/opencode/`
  (`angbench`, `hl`, `collect-test*`) and can be deleted. New experiments
  go in `scratch/` (see "Working conventions").

## 6. Plan / next steps

1. **Commit** the Angband changes on a branch. Optionally split them into:
   the headless frontend + snapshot, the Borg trace, and the build wiring.
2. **Full collection:** run `scripts/collect.sh -n 12 -t 4` for about 100M
   decisions (~8.7 GB). Check `TraceStats` and the death log. Only v3
   traces (with the spells panel, 2026-11-19 on) can be read.
3. **Fix the Borg stuck-prompt bug** in `src/borg/`. That's where the
   current commit work is anyway.
4. ~~**Choose the action space**~~ **Done:** key sequences (section 4a).
5. ~~**Observation encoding**~~ **Done:** full screen, crop around `@`,
   stats, race and class (section 4a).
6. **Behavior-cloning training:** *implemented* (`BcPolicy`, `BcTrain`,
   `scripts/train-bc.sh`); next, a full run on the existing data, then
   more data. Original design notes: Java with DJL on MPS, fed by
   `BatchLoader` / `BatchTensors`. Model: embeddings for chars and colours,
   a CNN over the crop, a CNN or pooling over the full screen (message line,
   menus), an MLP over the stats, an LSTM across steps (zeroed where
   `reset` = 1, carried between batches), and a small key decoder (a GRU or
   a transformer with a few layers) over `actionIn` → `actionOut`. Loss:
   cross-entropy over tokens, masked by PAD and `actionMask`. Total size: a
   few million parameters. Start with 10M decisions and grow while results
   keep improving.
7. **Evaluation loop:** *implemented* as `BcPlay` / `scripts/play-bc.sh`
   (section 4a). Next: compare with the Borg's own per-character depth and
   level (from the traces or `borg-log.txt`), and evaluate checkpoints
   from longer training runs.
8. **RL fine-tuning (PPO/APPO):** about 12 actor processes plus 1 learner
   on MPS. Reward: depth, a little XP, and a death penalty. Expect 100M
   steps to take hours and 1B to take days.
9. **Later options:** a faster in-process environment (Java Panama FFM, or
   several games per process); renting a cloud GPU for the RL phase.
