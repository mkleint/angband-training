# `GearScorer` & `GearEvaluator` Improvements Roadmap

Created: 2026-12-19  
Target package: `angband-traning/java/src/angband/training/gear/` + `BcPlay.java` / `StoreController.java`  
Current baseline checkpoint: `runs/baselines/bc-v2.1-250m-20261212/gear` (`runs/gear-20261212-111551`)

---

## 1. Current State & Evidence of Gaps

In `runs/gear-20261212-111551/metrics.csv`, overall pairwise accuracy reaches **`96.39%`**, largely driven by easy pairs (`wield_empty`, `drop_gear`, `sell_gear`). On the decisions that actually determine mid-game survival and progression—**`val_wield_swap` (slot-for-slot equipment upgrades)**—accuracy plateaus at **`85.70%`** (**1 in 7 real equipment swaps disagrees with the Borg**).

In live play and DAgger collection, this `14.3%` gap manifests in concrete failure modes:
- **Heavy-weapon blow collapse (`data-dagger/iter-01-ctx/auto-wield-anomalies.txt`, `game 5`):** `autoWield` equipped a **`30.0 lb Lance (2d8) (+4,+5)`** over a **`1.2 lb Dagger (1d4) (+0,+0)`** (`delta +6.84`) **25 times** on a low-level Dwarf Warrior, while every Borg burst switched back to the Dagger because the `30 lb` Lance drops melee attacks to **1 blow/round** with severe heavy-weapon to-hit penalties.
- **Unidentified `{??}` rune thrashing (`auto-wield-anomalies.txt`, `game 11`):** `Soft Leather Armour [8,+0]` and `Robe [2,+4] {??}` swapped **30+ times** because `{??}` items are excluded from `GearScorer` training, skipped by `autoWield`, and inconsistent with Borg rune-probing.
- **No standalone depth lift in ablations (`sweep-20261212-111551` & `sweep-dagger-iter-01-ctx`):** `gear-autowield` reduces frozen/downgrade loops, yet has not produced a statistically significant `max_depth` gain over `bc-only`.

---

## 2. Priority Improvements

### P1. Explicit Angband Combat Mechanics: Blows/Round, Heavy-Weapon Penalty & Effective DPS
**Where:** `GearFeatureEncoder.java` (`encodeItem`, `encodeKitAgg`, `encodeChar`) + new `CombatCalc.java` helper porting Angband 4.2's `calc_blows()` (`angband/src/player-calcs.c`).

**Problem:**
- `GearFeatureEncoder.encodeItem()` (`lines 57–66`) passes raw `dd`, `ds`, `dd*(ds+1)/2`, `toHit`, `toDam`, and `weightLb / 30f` separately.
- In Angband 4.2, melee blows/round is a sharp non-linear table lookup over `(effective_STR, effective_DEX, class_max_blows, class_str_mult, weapon_weight)`, plus a heavy-weapon penalty when `STR` cannot support `weapon.weightLb`.
- Every off-weapon damage bonus (rings of damage, gauntlets of slaying, `STR` bonus) multiplies by **blows/round**, so a `1d4` Dagger at `3.2` blows/round vastly outperforms a `2d8` Lance at `1.0` blow/round once any `+dam` is present.

**Fix:**
1. Port Angband 4.2's exact `calc_blows()` and STR/DEX stat-adjustment tables into Java (`CombatCalc`), accounting for `cand.mods[STR]`, `cand.mods[DEX]`, `cand.mods[BLOWS]`, and the other 11 slots' stat modifiers.
2. Add explicit candidate features for `SLOT_WEAPON` (and kit weapon interaction when scoring `STR`/`DEX`/`+dam` rings & gloves!):
   - `est_blows / 6.0f`
   - `heavy_wield_flag` (`1.0f` if weapon weight exceeds STR blow/to-hit threshold)
   - `base_melee_dps / 100.0f` (`est_blows * (avg_dice * best_brand_or_slay_hint + total_to_dam)`)
   - `delta_kit_melee_dps / 50.0f` (critical so `+STR`, `+DEX`, `+BLOWS`, and `(+hit,+dam)` rings/gloves see their true marginal DPS gain on a 4-blow light weapon vs a 1-blow heavy weapon).
3. For `SLOT_BOW`: add `has_matching_ammo` (from pack/quiver: pebble/shot for Sling, arrow for Bow, bolt for Crossbow) so `autoWield` / `StoreController` does not value an unusable bow with 0 matching ammo over a usable sling/bow with 40 ammo.

---

### P2. Caster Encumbrance, Shield/Glove Mana Penalties, Edged-Weapon Penalty & Burden Speed Loss
**Where:** `GearFeatureEncoder.java` (`encodeInteract`, `encodeChar`) + `BcPlay.autoWield()`.

**Problem:**
- `GearFeatureEncoder` only passes a single boolean `c.caster()` (`line 199`) and raw `burdenLb / 150f` (`line 206`). It does not compute Angband 4.2's class-specific equipment penalties (`angband/src/player-calcs.c`):
  1. **Arcane glove encumbrance:** Mages, Necromancers, Rogues, and Rangers lose mana / suffer spell-fail penalties wearing gloves that lack `FREE_ACT` or `+DEX` (or `SPELLS_OK`).
  2. **Armor weight mana encumbrance & shield fail penalty:** Heavy armor above the class weight cap cuts `MSP` dramatically; shields spike spell fail rates for arcane casters.
  3. **Priest / Paladin non-`BLESSED` edged weapon penalty:** Wielding an unblessed sword/polearm penalizes combat and piety/mana compared to hafted weapons or `BLESSED` blades.
  4. **Over-burden speed penalty:** Equipping a `38 lb` Full Plate Armour at low `STR` can push total carried weight past the `STR` carry threshold, inflicting **`-1` to `-3` permanent speed**—almost always fatal.

**Fix:**
- Compute exact binary/continuous penalty flags for `(CharContext, kit + candidate)`:
  - `encumbers_gloves`, `encumbers_armor_mana_loss_ratio`, `unblessed_edged_penalty`, and `burden_speed_penalty` (`new_total_weight / str_carry_limit(new_STR)`).
- Add a hard guard in `BcPlay.autoWield()`: never auto-wield an item into `EQ_BODY` / `EQ_HANDS` / `EQ_WEAPON` that drops a caster's `CSP/MSP` or triggers `burden_speed_penalty < 0` unless `delta` exceeds a high emergency margin.

---

### P3. Racial/Class Intrinsics & Stat-Cap Awareness in Kit Coverage (`encodeKitAgg` / `encodeInteract`)
**Where:** `GearFeatureEncoder.java` (`lines 108–188`).

**Problem:**
- `encodeKitAgg()` builds `resMask` and `flagMask` **exclusively from the 11 other equipped items**, ignoring **racial and class intrinsics** (`angband/lib/gamedata/p_race.txt`, `class.txt`):
  - High-Elf: intrinsic `SEE_INVIS` + `rLight`
  - Elf: intrinsic `rLight`
  - Dwarf: intrinsic `PROT_BLIND`
  - Gnome: intrinsic `FREE_ACT`
  - Half-Orc: intrinsic `rDark`
  - Half-Troll: intrinsic `SUST_STR` + `REGEN`
  - Kobold: intrinsic `rPois`
  - Warrior (`clvl >= 30`) / Paladin / Blackguard: level-unlocked `PROT_FEAR`
- As a result, `encodeInteract()` sets `newFlag = 1, dupFlag = 0` for a Ring of Free Action on a Gnome, a Ring of Resist Poison on a Kobold, or a Ring of See Invisible on a High-Elf—teaching and predicting false "first-copy" synergy bonuses!
- Similarly, sidebar `18/***` stat caps are flattened into `str() / 30f` without indicating whether internal base+gear stat is already capped (where extra `+STR` adds 0 combat/carry gain).

**Fix:**
- Seed `resMask` and `flagMask` in `encodeKitAgg()` with the static racial + `(class, clvl)` intrinsic masks from `p_race.txt` / `class.txt` before OR-ing the 11 equipped items.
- Add marginal stat-gain features (`effective_stat_delta` after cap) or normalized distance-to-max-blows/carry breakpoints.

---

### P4. Hidden Random Ego Properties & `{??}` Rune-Identification Policy
**Where:** `GearCatalog.java`, `GearPairExtractor.java`, `BcPlay.java` (`autoWield`, `adjustGearAction`), and C `telemetry` / inspect support.

**Problem (Two-Part):**
1. **Random hidden ego resists are invisible to 1-line name parsing:**
   - In Angband 4.2 (`ego_item.txt`), key mid/late-game egos roll **random extra properties** per instance: e.g., *Elvenkind* body armor/shields (`Basic4` + **1 random high resist**: `rPois`, `rChaos`, `rDisen`, `rNether`, etc.), *Lordly* armor/helms, *Dwarven* armor, *Resistance* shields with bonus runes.
   - `GearCatalog.parse()` (`lines 541–557`) only knows the static `ego_item.txt` base template from the 1-line inventory string, so an *Elvenkind* armor with **`rPois`** and one with **`rLight`** get identical feature vectors!
2. **`{??}` (`unknown == true`) training-vs-runtime mismatch:**
   - `GearPairExtractor.java` (`lines 247, 280, 304`) skips **100% of `{??}` items**, leaving `GearScorer`'s `unknown` feature weight untrained.
   - At runtime, `autoWield()` (`BcPlay.java:1398`) ignores all `gi.unknown` items (never testing a `Robe [2,+6] {??}` or `Long Sword (2d5) (+6,+8) {??}` found on the floor!), while `adjustGearAction()` (`line 1267`) runs `GearScorer` on `gi.unknown` items anyway.

**Fix:**
1. **Controlled Auto-Probe for `{??}` Wearable Upgrades in `BcPlay`:**
   - When safe (`CHP == MHP`, no visible monsters in `MONLIST`, `waitsForCommand`), allow `autoWield` (or a dedicated `autoProbeUnknownGear` helper) to briefly wield-test an uncursed-looking `{??}` ego/high-bonus wearable **once per item** to reveal on-wield runes (`w<item>`, and if `GearEvaluator` then scores the newly revealed item lower than the previous item, swap back immediately and remember `probedSet` so it is never re-probed!).
   - This turns `{??}` items into known items cleanly in 1–2 safe turns and eliminates the 30× `Robe {??}` thrashing loop.
2. **Expose True Instance Flags (for live play / Phase 4B):**
   - Extend the planned `main-headless.c` `telemetry` command (or an optional equipment/pack rune bitmask sideband, or parse `I` inspect once per newly picked-up ego item and cache by item signature in `Game`) so random high resists on *Elvenkind* / *Lordly* items are scored accurately.

---

### P5. Clean Up Training Pair Extraction Noise (`GearPairExtractor.java`)
**Where:** `GearPairExtractor.java` (`lines 241–375`).

**Problems in current `.gpair.gz` extraction:**
1. **Contradictory temporary-swap pairs (`A > B` AND `B > A` in the same life):**
   - With `borg_uses_swaps = TRUE` (`borg.txt:80`) and Borg `{??}` test-wielding, the Borg frequently equips `B` over `A` temporarily (to test an unknown rune, dig, or cover a temporary threat) and re-equips `A` over `B` a few turns later.
   - `seenInLife` (`line 329`) deduplicates directionally (`src|eqSlot|winner|loser`), so **both `(B > A)` and `(A > B)` are emitted into `wield_swap`** (`weight = 3.0f`!), creating an irreducible label-noise ceiling around ~86–88%.
   - **Fix:** Buffer `wield_swap` events per life and **cancel / drop transient round-trip swaps** where the Borg reverts `B -> A` within `N = 50` game turns without `A` changing, keeping only settled upgrades.
2. **Mid/late-game store ring purchases are 100% discarded (`buyEquipSlot`, `line 366`):**
   - When both ring slots are occupied (almost always after `L5`!), `buyEquipSlot()` returns `-1` and **drops every store ring purchase** (e.g., buying a Black Market `Ring of Speed` or `Ring of Free Action`).
   - **Fix:** Look ahead within the next ~30 records of the same life to see which ring (`c` or `d`) the Borg replaces with the bought ring; if neither (kept as swap), compare against the lower-valued equipped ring or skip.
3. **Include `t` (takeoff without replacement) negative pairs for cursed / harmful / encumbering gear:**
   - Currently `t` commands are ignored in `GearPairExtractor`. Recording `(EMPTY > removed_item)` when the Borg explicitly removes an item (`t<slot>`) without immediately wielding another teaches `GearScorer` when an item (encumbering gloves/armor on a caster, aggravate/impair item) is worse than `(nothing)`—directly improving `BcPlay.adjustGearAction()`'s `t`-blocking check (`lines 1211–1229`).

---

### P6. Depth-Aware Score Calibration & Adaptive `--wield-margin`
**Where:** `GearTrain.java` (`lines 155–161`, `346–385`) + `BcPlay.java` (`line 1409`).

**Problem:**
- Uncalibrated Bradley-Terry logit differences (`sw - sl`) vary widely in scale by slot and game phase: early weapon/empty-slot upgrades routinely score `delta = +5.0..+20.0`, while critical mid-game resistance swaps (e.g. swapping a `[+6]` protection ring for `rPois` at `L35` or `FREE_ACT` at `L15`) can score `delta = +0.25..+0.65`—which the fixed **`--wield-margin 0.75`** (`BcPlay.java:1409`) blocks from auto-wielding!
- Conversely, a `+0.80` noise margin on trivial early `+1 toHit` sidegrades can cause unnecessary turn-wasting swaps.

**Fix:**
1. Add margin-ranking / temperature calibration (or L2 logit scale anchor / weight decay `1e-3`) in `GearTrain`, and report **calibration quantiles of `sw - sl`** separately for:
   - major survival-lock upgrades (`+FA`, `+SInv`, `+rPois`, `+Basic4` at target depth),
   - minor numeric `+1/+1` enchant upgrades, and
   - contradictory/near-tie pairs.
2. In `BcPlay.autoWield()`, use a smaller margin (`~0.25–0.35`) when the candidate adds a **missing critical survival flag/resist** (`FREE_ACT`, `SEE_INVIS`, `PROT_CONF`, `PROT_BLIND`, `rFire..rPois` at relevant depth), while keeping `0.75` for pure numeric AC/hit/dam tweaks.
3. Expand `GearTrain.runSanityProbe()` (`lines 346–385`) into unit-tested regression probes in `GearCatalogTest` / `GearScorerProbeTest`:
   - Low-STR `clvl 1` Warrior: `Dagger (1d4) (+0,+0) 1.2 lb` **must beat** `Lance (2d8) (+4,+5) 30.0 lb`.
   - `clvl 15` Mage: `(nothing)` on hands **must beat** plain `Leather Gloves [1,+3]` (encumbrance), while `Set of Leather Gloves of Free Action [1,+3]` **must beat** `(nothing)`.
   - `clvl 12` Gnome (intrinsic `FA`): `Ring of Protection [+8]` **must beat** `Ring of Free Action`.
   - `clvl 38` Warrior missing `rPois`: `Ring of Poison Resistance` **must beat** `Ring of Protection [+8]`.

---

### P7. Quiver / Ammo Management Extension (Companion to `GearEvaluator`)
**Where:** `BcPlay.java` / `StoreController.java`.

**Problem:**
- `GearCatalog` only parses the 17 wearable `tvals` (`sword..boots`), ignoring **ammo (`shot`, `arrow`, `bolt`)**.
- As a result, `autoWield` and `GearEvaluator` never upgrade or prune quiver slots, and `StoreController` / `BcPlay` can fill pack slots with mismatched ammo (e.g., carrying bolts and shots while wielding a Short Bow) or fail to drop `+0,+0` arrows when branded/ego arrows are available.

**Fix:**
- Add lightweight deterministic ammo scoring (matched to currently equipped `EQ_BOW` tval: `Sling -> shot`, `Bow -> arrow`, `Crossbow -> bolt`, ranked by `(avg_dice + toDam) * brand_slay_mult` + `toHit`), allowing `BcPlay` / `StoreController` to buy matching ammo and drop mismatched/obsolete ammo when pack slots run tight.

---

## 3. Recommended Execution Order

1. **P1 + P2 + P3 + P5** together (feature & pair-extraction upgrade → re-extract `runs/gear-data` → retrain `GearScorer` in ~4 minutes on MPS; target `val_wield_swap` jumping from **`85.7%` → `91–93%+`** and passing all sanity probes including `Dagger > 30 lb Lance` at `clvl 1`).
2. **P4.1 + P6** in `BcPlay.java` (safe once-per-item `{??}` rune probing + survival-flag-aware `wieldMargin`).
3. **P4.2 + P7** alongside the `main-headless.c` `telemetry` hook for Phase 4B self-play.
