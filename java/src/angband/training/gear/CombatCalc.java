package angband.training.gear;

import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;

import java.util.Locale;

/**
 * Deterministic port of Angband 4.2's core combat, encumbrance, burden, and racial/class
 * intrinsic calculations ({@code angband/src/player-calcs.c}, {@code player.c},
 * {@code lib/gamedata/p_race.txt}, and {@code lib/gamedata/class.txt}).
 */
public final class CombatCalc {

    private CombatCalc() {
    }

    // --- Race indices matching angband/lib/gamedata/p_race.txt (player->race->ridx) ---
    public static final int RACE_HUMAN = 0;
    public static final int RACE_HALF_ELF = 1;
    public static final int RACE_ELF = 2;
    public static final int RACE_HOBBIT = 3;
    public static final int RACE_GNOME = 4;
    public static final int RACE_DWARF = 5;
    public static final int RACE_HALF_ORC = 6;
    public static final int RACE_HALF_TROLL = 7;
    public static final int RACE_DUNADAN = 8;
    public static final int RACE_HIGH_ELF = 9;
    public static final int RACE_KOBOLD = 10;
    public static final int NUM_RACES = 11;

    // --- Class indices matching angband/lib/gamedata/class.txt (player->class->cidx) ---
    public static final int CLASS_WARRIOR = 0;
    public static final int CLASS_MAGE = 1;
    public static final int CLASS_DRUID = 2;
    public static final int CLASS_PRIEST = 3;
    public static final int CLASS_NECROMANCER = 4;
    public static final int CLASS_PALADIN = 5;
    public static final int CLASS_ROGUE = 6;
    public static final int CLASS_RANGER = 7;
    public static final int CLASS_BLACKGUARD = 8;
    public static final int NUM_CLASSES = 9;

    // --- Stat indices matching GearProps.MODS[0..4] ---
    public static final int STAT_STR = 0;
    public static final int STAT_INT = 1;
    public static final int STAT_WIS = 2;
    public static final int STAT_DEX = 3;
    public static final int STAT_CON = 4;
    public static final int STAT_RANGE = 38; // indices 0..37 (3..17, 18/00..18/220+)
    public static final float STAT_CAP = 40f; // 18/*** display cap (18/220+)

    // --- Ammo availability bitmask stored in CharContext.ammoMask() ---
    public static final int AMMO_SHOT = 1;
    public static final int AMMO_ARROW = 2;
    public static final int AMMO_BOLT = 4;
    public static final int AMMO_KNOWN = 8;

    // --- Stat adjustment tables from angband/src/player-calcs.c (STAT_RANGE = 38) ---

    /** Stat Table (STR) -- bonus to dam (player-calcs.c:adj_str_td). */
    public static final int[] ADJ_STR_TD = {
            -2, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2,
            2, 2, 3, 3, 3, 3, 3, 4, 5, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20
    };

    /** Stat Table (DEX) -- bonus to hit (player-calcs.c:adj_dex_th). */
    public static final int[] ADJ_DEX_TH = {
            -3, -2, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2,
            3, 3, 3, 3, 3, 4, 4, 4, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 15, 15, 15
    };

    /** Stat Table (STR) -- bonus to hit (player-calcs.c:adj_str_th). */
    public static final int[] ADJ_STR_TH = {
            -3, -2, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 15
    };

    /** Stat Table (STR) -- weight limit in deca-pounds (player-calcs.c:adj_str_wgt). */
    public static final int[] ADJ_STR_WGT = {
            5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            20, 22, 24, 26, 28, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30
    };

    /** Stat Table (STR) -- weapon/bow weight limit in pounds (player-calcs.c:adj_str_hold). */
    public static final int[] ADJ_STR_HOLD = {
            4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
            30, 30, 35, 40, 45, 50, 55, 60, 65, 70, 80, 80, 80, 80, 80, 90, 90, 90, 90, 90, 100, 100, 100
    };

    /** Stat Table (STR) -- help index into the blow table (player-calcs.c:adj_str_blow). */
    public static final int[] ADJ_STR_BLOW = {
            3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
            20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 210, 220, 230, 240
    };

    /** Stat Table (DEX) -- index into the blow table (player-calcs.c:adj_dex_blow). */
    public static final int[] ADJ_DEX_BLOW = {
            0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2,
            2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 11, 11, 11
    };

    /** Stat Table (INT/WIS) -- extra 1/100 mana-points per level (player-calcs.c:adj_mag_mana). */
    public static final int[] ADJ_MAG_MANA = {
            0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140,
            150, 160, 170, 180, 190, 200, 225, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 800, 800, 800, 800
    };

    /** Energy cost per melee blow indexed by [str_index][dex_index] (player-calcs.c:blows_table). */
    private static final int[][] BLOWS_TABLE = {
            {100, 100, 95, 85, 75, 60, 50, 42, 35, 30, 25, 23},
            {100,  95, 85, 75, 60, 50, 42, 35, 30, 25, 23, 21},
            { 95,  85, 75, 60, 50, 42, 35, 30, 26, 23, 21, 20},
            { 85,  75, 60, 50, 42, 36, 32, 28, 25, 22, 20, 19},
            { 75,  60, 50, 42, 36, 33, 28, 25, 23, 21, 19, 18},
            { 60,  50, 42, 36, 33, 30, 27, 24, 22, 21, 19, 17},
            { 50,  42, 36, 33, 30, 27, 25, 23, 21, 20, 18, 17},
            { 42,  36, 33, 30, 28, 26, 24, 22, 20, 19, 18, 17},
            { 36,  33, 30, 28, 26, 24, 22, 21, 20, 19, 17, 16},
            { 35,  32, 29, 26, 24, 22, 21, 20, 19, 18, 17, 16},
            { 34,  30, 27, 25, 23, 22, 21, 20, 19, 18, 17, 16},
            { 33,  29, 26, 24, 22, 21, 20, 19, 18, 17, 16, 15}
    };

    // --- Race and class tables from angband/lib/gamedata/p_race.txt and class.txt ---

    private static final int[][] RACE_STAT_ADJ = {
            { 0,  0,  0,  0,  0}, // 0 Human
            { 0,  1, -1,  1, -1}, // 1 Half-Elf
            {-1,  2, -1,  1, -1}, // 2 Elf
            {-2,  2,  1,  3,  2}, // 3 Hobbit
            {-1,  2,  0,  2,  1}, // 4 Gnome
            { 2, -3,  2, -2,  2}, // 5 Dwarf
            { 2, -1,  0,  0,  1}, // 6 Half-Orc
            { 4, -4, -2, -4,  3}, // 7 Half-Troll
            { 1,  2,  2,  2,  3}, // 8 Dunadan
            { 1,  3, -1,  3,  1}, // 9 High-Elf
            {-1, -1,  0,  2,  2}  // 10 Kobold
    };

    private static final int[][] CLASS_STAT_ADJ = {
            { 3, -2, -2,  2,  2}, // 0 Warrior
            {-3,  3,  0,  0, -2}, // 1 Mage
            {-2,  0,  3, -2,  0}, // 2 Druid
            {-1, -3,  3, -1,  1}, // 3 Priest
            {-3,  3,  0,  0, -2}, // 4 Necromancer
            { 1, -3,  1, -1,  2}, // 5 Paladin
            { 0,  1, -3,  3, -1}, // 6 Rogue
            { 0,  0,  2,  1, -1}, // 7 Ranger
            { 2,  0, -3,  0,  2}  // 8 Blackguard
    };

    private static final int[] CLASS_MAX_ATTACKS = {6, 4, 4, 4, 4, 5, 5, 5, 5};
    private static final int[] CLASS_MIN_WEIGHT = {30, 40, 35, 35, 35, 30, 20, 35, 100};
    private static final int[] CLASS_STR_MULT = {5, 2, 3, 3, 3, 5, 4, 4, 5};
    private static final int[] CLASS_SPELL_FIRST = {0, 1, 1, 1, 1, 1, 5, 3, 1};
    private static final int[] CLASS_SPELL_WEIGHT = {0, 300, 350, 350, 300, 400, 350, 400, 600};
    private static final int[] CLASS_SPELL_STAT = {
            -1, STAT_INT, STAT_WIS, STAT_WIS, STAT_INT, STAT_WIS, STAT_INT, STAT_WIS, STAT_INT
    };
    private static final boolean[] CLASS_BLESS_WEAPON = {
            false, false, false, true, false, true, false, false, false
    };
    private static final boolean[] CLASS_FAST_SHOT = {
            false, false, false, false, false, false, false, true, false
    };

    // Cached property bit indices
    private static final int TVAL_HAFTED = GearProps.tvalIndex("hafted");
    private static final long BIT_BLESSED = 1L << GearProps.flagIndex("BLESSED");
    private static final long BIT_SUST_STR = 1L << GearProps.flagIndex("SUST_STR");
    private static final long BIT_SUST_DEX = 1L << GearProps.flagIndex("SUST_DEX");
    private static final long BIT_SUST_CON = 1L << GearProps.flagIndex("SUST_CON");
    private static final long BIT_PROT_FEAR = 1L << GearProps.flagIndex("PROT_FEAR");
    private static final long BIT_PROT_BLIND = 1L << GearProps.flagIndex("PROT_BLIND");
    private static final long BIT_REGEN = 1L << GearProps.flagIndex("REGEN");
    private static final long BIT_SEE_INVIS = 1L << GearProps.flagIndex("SEE_INVIS");
    private static final long BIT_FREE_ACT = 1L << GearProps.flagIndex("FREE_ACT");
    private static final long BIT_HOLD_LIFE = 1L << GearProps.flagIndex("HOLD_LIFE");
    private static final long BIT_IMPAIR_HP = 1L << GearProps.flagIndex("IMPAIR_HP");

    private static final long RES_POIS = 1L << GearProps.elemIndex("POIS");
    private static final long RES_LIGHT = 1L << GearProps.elemIndex("LIGHT");
    private static final long RES_DARK = 1L << GearProps.elemIndex("DARK");
    private static final long RES_NETHER = 1L << GearProps.elemIndex("NETHER");

    private static final long[] RACE_RES_MASK = {
            0L,        // 0 Human
            0L,        // 1 Half-Elf
            RES_LIGHT, // 2 Elf
            0L,        // 3 Hobbit
            0L,        // 4 Gnome
            0L,        // 5 Dwarf
            RES_DARK,  // 6 Half-Orc
            0L,        // 7 Half-Troll
            0L,        // 8 Dunadan
            RES_LIGHT, // 9 High-Elf
            RES_POIS   // 10 Kobold
    };

    private static final long[] RACE_FLAG_MASK = {
            0L,                       // 0 Human
            BIT_SUST_DEX,             // 1 Half-Elf
            BIT_SUST_DEX,             // 2 Elf
            BIT_HOLD_LIFE,            // 3 Hobbit
            BIT_FREE_ACT,             // 4 Gnome
            BIT_PROT_BLIND,           // 5 Dwarf
            0L,                       // 6 Half-Orc
            BIT_SUST_STR | BIT_REGEN, // 7 Half-Troll
            BIT_SUST_CON,             // 8 Dunadan
            BIT_SEE_INVIS,            // 9 High-Elf
            0L                        // 10 Kobold
    };

    // --- Class parameter accessors ---

    public static int classMaxAttacks(int cls) {
        return cls >= 0 && cls < NUM_CLASSES ? CLASS_MAX_ATTACKS[cls] : 4;
    }

    public static int classMinWeight(int cls) {
        return cls >= 0 && cls < NUM_CLASSES ? CLASS_MIN_WEIGHT[cls] : 35;
    }

    public static int classStrMult(int cls) {
        return cls >= 0 && cls < NUM_CLASSES ? CLASS_STR_MULT[cls] : 3;
    }

    public static int classSpellFirst(int cls) {
        return cls >= 0 && cls < NUM_CLASSES ? CLASS_SPELL_FIRST[cls] : 0;
    }

    /** Armor weight allowance in tenths of a pound (0 for non-casters). */
    public static int classSpellWeight(int cls) {
        return cls >= 0 && cls < NUM_CLASSES ? CLASS_SPELL_WEIGHT[cls] : 0;
    }

    /** Primary spellcasting stat index (STAT_INT or STAT_WIS), or -1 for non-casters. */
    public static int classSpellStat(int cls) {
        return cls >= 0 && cls < NUM_CLASSES ? CLASS_SPELL_STAT[cls] : -1;
    }

    public static boolean isCaster(int cls) {
        return classSpellWeight(cls) > 0;
    }

    /** True for Priest and Paladin ({@code PF_BLESS_WEAPON}). */
    public static boolean classBlessWeapon(int cls) {
        return cls >= 0 && cls < NUM_CLASSES && CLASS_BLESS_WEAPON[cls];
    }

    /** True for Ranger ({@code PF_FAST_SHOT} in {@code class.txt}). */
    public static boolean classFastShot(int cls) {
        return cls >= 0 && cls < NUM_CLASSES && CLASS_FAST_SHOT[cls];
    }

    // --- Racial & class intrinsics (P3) ---

    /**
     * Elemental resistance bitmask (matching {@link GearProps#ELEMENTS}) granted intrinsically
     * by race ({@code p_race.txt}) and class ({@code class.txt} / {@code player-calcs.c}).
     */
    public static long intrinsicResMask(int race, int cls) {
        long mask = (race >= 0 && race < NUM_RACES) ? RACE_RES_MASK[race] : 0L;
        // Necromancer has PF_UNLIGHT (RES_DARK) and PF_EVIL (RES_NETHER) in player-calcs.c:2044-2050.
        if (cls == CLASS_NECROMANCER) {
            mask |= RES_DARK | RES_NETHER;
        }
        return mask;
    }

    /**
     * Object flag bitmask (matching {@link GearProps#FLAGS}) granted intrinsically by race
     * ({@code p_race.txt}) and class + level ({@code class.txt} / {@code player.c:player_flags}).
     */
    public static long intrinsicFlagMask(int race, int cls, int clvl) {
        long mask = (race >= 0 && race < NUM_RACES) ? RACE_FLAG_MASK[race] : 0L;
        if (cls == CLASS_WARRIOR && clvl >= 30) {
            mask |= BIT_PROT_FEAR;
        } else if (cls == CLASS_BLACKGUARD) {
            mask |= BIT_IMPAIR_HP;
        }
        return mask;
    }

    // --- Stat indexing & fallbacks ---

    /**
     * Maps a stat on {@link CharContext}'s linear scale ({@code 3..18} for 3..18,
     * {@code 18 + bonus/10} for 18/xx, {@code 40} for {@code 18/***}) to Angband's
     * {@code stat_ind} in {@code 0..37}.
     */
    public static int statIndex(float stat) {
        int ind = (int) Math.floor(stat) - 3;
        if (ind < 0) return 0;
        if (ind >= STAT_RANGE) return STAT_RANGE - 1;
        return ind;
    }

    /**
     * Reads stat {@code s} (0=STR..4=CON) from {@code ctx}. If {@code !ctx.hasSidebarStats()},
     * returns a reasonable race+class+level estimate so combat/burden math never runs on zeros.
     */
    public static float baseStat(CharContext ctx, int statIdx) {
        if (ctx.hasSidebarStats()) {
            float v = switch (statIdx) {
                case STAT_STR -> ctx.str();
                case STAT_INT -> ctx.intel();
                case STAT_WIS -> ctx.wis();
                case STAT_DEX -> ctx.dex();
                case STAT_CON -> ctx.con();
                default -> 10f;
            };
            if (v > 0f) return Math.max(3f, v);
        }
        int rAdj = (ctx.race() >= 0 && ctx.race() < NUM_RACES && statIdx >= 0 && statIdx < 5)
                ? RACE_STAT_ADJ[ctx.race()][statIdx] : 0;
        int cAdj = (ctx.cls() >= 0 && ctx.cls() < NUM_CLASSES && statIdx >= 0 && statIdx < 5)
                ? CLASS_STAT_ADJ[ctx.cls()][statIdx] : 0;
        float levelBoost = Math.max(0, ctx.clvl() - 1) * 0.25f;
        return Math.max(3f, Math.min(STAT_CAP, 14f + rAdj + cAdj + levelBoost));
    }

    // --- Melee blows, heavy weapon/bow, and effective DPS (P1) ---

    /** True if {@code weaponWeightLb} triggers {@code state->heavy_wield} at {@code strInd}. */
    public static boolean isHeavyWield(int strInd, float weaponWeightLb) {
        int weightTenths = Math.max(0, Math.round(weaponWeightLb * 10f));
        return weightTenths > 0 && ADJ_STR_HOLD[clampInd(strInd)] < (weightTenths / 10);
    }

    /**
     * Exact Angband 4.2 {@code heavy_wield} to-hit penalty ({@code player-calcs.c:2298-2301}):
     * {@code 2 * (hold - weight_lb)} (negative) when heavy, else {@code 0}.
     */
    public static int heavyWieldToHitPenalty(int strInd, float weaponWeightLb) {
        int weightLbFloor = Math.max(0, Math.round(weaponWeightLb * 10f)) / 10;
        int hold = ADJ_STR_HOLD[clampInd(strInd)];
        return weightLbFloor > hold ? 2 * (hold - weightLbFloor) : 0;
    }

    /** True if {@code bowWeightLb} triggers {@code state->heavy_shoot} at {@code strInd}. */
    public static boolean isHeavyShoot(int strInd, float bowWeightLb) {
        return isHeavyWield(strInd, bowWeightLb);
    }

    /**
     * Exact Angband 4.2 {@code heavy_shoot} to-hit penalty ({@code player-calcs.c:2259-2261}):
     * {@code 2 * (hold - weight_lb)} (negative) when heavy, else {@code 0}.
     */
    public static int heavyShootToHitPenalty(int strInd, float bowWeightLb) {
        return heavyWieldToHitPenalty(strInd, bowWeightLb);
    }

    /**
     * Exact port of Angband 4.2 {@code calc_blows()} + {@code calc_bonuses()} heavy-wield guard
     * ({@code player-calcs.c:1703-1735, 2298-2307}). Returns blows per round (e.g. {@code 1.0..6.0+}).
     */
    public static float calcBlows(int cls, int strInd, int dexInd, float weaponWeightLb, int extraBlows) {
        int sInd = clampInd(strInd);
        int dInd = clampInd(dexInd);
        int weightTenths = Math.max(0, Math.round(weaponWeightLb * 10f));
        // Heavy weapons stay at default 1.00 blow/round (calc_bonuses skips calc_blows when heavy_wield)
        if (weightTenths > 0 && ADJ_STR_HOLD[sInd] < (weightTenths / 10)) {
            return 1.0f;
        }
        int div = Math.max(weightTenths, classMinWeight(cls));
        int strIndex = Math.min(11, ADJ_STR_BLOW[sInd] * classStrMult(cls) / div);
        int dexIndex = Math.min(11, ADJ_DEX_BLOW[dInd]);
        int blowEnergy = BLOWS_TABLE[strIndex][dexIndex];
        int blows100 = Math.min(10000 / blowEnergy, 100 * classMaxAttacks(cls));
        blows100 = Math.max(blows100 + 100 * extraBlows, 100);
        return blows100 / 100.0f;
    }

    /**
     * Expected weapon dice multiplier from brands and slays. In Angband, only the highest
     * applicable brand/slay multiplies weapon dice against a given monster, so we weight the
     * strongest broad brand/slay most heavily and add diminishing credit for extra coverage.
     */
    public static float brandSlayMult(GearItem w) {
        if (w == null || !w.present) return 1.0f;
        float best = 0f;
        float sumOther = 0f;

        // Elemental brands: ACID, ELEC, FIRE, COLD, POIS (broad coverage across dungeon monsters)
        for (int b = 0; b < GearProps.NUM_BRANDS; b++) {
            int m = w.brands[b];
            if (m > 1) {
                float bonus = (m - 1) * 0.35f;
                if (bonus > best) {
                    sumOther += best;
                    best = bonus;
                } else {
                    sumOther += bonus;
                }
            }
        }
        // Slays: EVIL(0), ANIMAL(1), ORC(2), TROLL(3), GIANT(4), DEMON(5), DRAGON(6), UNDEAD(7)
        for (int s = 0; s < GearProps.NUM_SLAYS; s++) {
            int m = w.slays[s];
            if (m > 1) {
                float weight = switch (s) {
                    case 0 -> 0.50f;          // EVIL: very broad mid/late game
                    case 5, 6, 7 -> 0.16f;    // DEMON, DRAGON, UNDEAD: major mid/late threats
                    default -> 0.08f;         // ANIMAL, ORC, TROLL, GIANT
                };
                float bonus = (m - 1) * weight;
                if (bonus > best) {
                    sumOther += best;
                    best = bonus;
                } else {
                    sumOther += bonus;
                }
            }
        }
        return Math.min(3.5f, 1.0f + best + 0.25f * sumOther);
    }

    /** True if {@code cls} has {@code PF_BLESS_WEAPON} and the equipped weapon lacks hafted/BLESSED. */
    public static boolean isUnblessedEdged(int cls, GearItem weapon, long allFlags) {
        if (!classBlessWeapon(cls) || weapon == null || !weapon.present) return false;
        if (weapon.tvalIdx == TVAL_HAFTED) return false;
        return ((allFlags | weapon.flags) & BIT_BLESSED) == 0L;
    }

    /**
     * Effective melee damage per round for {@code weapon} given effective STR/DEX indices,
     * off-weapon {@code +to_dam}, extra blows, and combined kit+weapon flags.
     *
     * <p>When {@code state->heavy_wield} triggers ({@code hold < floor(weight)}), Angband 4.2
     * drops blows to {@code 1.0} and inflicts {@code to_h += 2 * (hold - weight)}, collapsing
     * effective hit rate and DPS.
     */
    public static float calcMeleeDps(int cls, GearItem weapon, int strInd, int dexInd,
            int offWeaponToDam, int extraBlows, long allFlags) {
        if (weapon == null || !weapon.present) return 0f;
        int sInd = clampInd(strInd);
        int dInd = clampInd(dexInd);
        float blows = calcBlows(cls, sInd, dInd, weapon.weightLb, extraBlows);
        float avgDice = weapon.dd * (weapon.ds + 1f) * 0.5f;
        float mult = brandSlayMult(weapon);
        int blessDam = (classBlessWeapon(cls) && !isUnblessedEdged(cls, weapon, allFlags)) ? 2 : 0;
        float perBlow = avgDice * mult + weapon.toDam + offWeaponToDam + ADJ_STR_TD[sInd] + blessDam;
        float dps = Math.max(0f, blows * Math.max(0f, perBlow));
        int heavyPen = heavyWieldToHitPenalty(sInd, weapon.weightLb);
        if (heavyPen < 0) {
            dps *= 0.20f / (1.0f + 0.10f * (-heavyPen));
        }
        return dps;
    }

    /**
     * Effective ranged damage per round for {@code bow} using Angband 4.2's {@code num_shots}
     * and {@code ammo_mult} rules ({@code player-calcs.c:2255-2288}). When {@code requireMatchingAmmo}
     * is {@code true} and {@code ammoMask} indicates the player lacks matching ammo, returns {@code 0f}.
     */
    public static float calcRangedDps(int cls, int clvl, GearItem bow, int strInd,
            int extraShotsTenths, int extraMight, boolean requireMatchingAmmo, int ammoMask) {
        if (bow == null || !bow.present || bow.slot != GearProps.SLOT_BOW) return 0f;
        int ammoBit = bowAmmoBit(bow);
        if (requireMatchingAmmo && (ammoMask & AMMO_KNOWN) != 0 && ammoBit != 0 && (ammoMask & ammoBit) == 0) {
            return 0f;
        }
        int sInd = clampInd(strInd);
        int heavyPen = heavyShootToHitPenalty(sInd, bow.weightLb);
        int shotsTenths = 10;
        int mult = Math.max(1, bow.bowMult);
        if (heavyPen == 0) {
            shotsTenths += extraShotsTenths;
            mult = Math.max(1, mult + extraMight);
            if (classFastShot(cls)) {
                shotsTenths += Math.max(0, clvl) / 3;
            }
        }
        if (shotsTenths < 10) shotsTenths = 10;
        float ammoAvgDice = switch (ammoBit) {
            case AMMO_SHOT -> 2.0f;  // 1d3
            case AMMO_ARROW -> 2.5f; // 1d4
            case AMMO_BOLT -> 3.0f;  // 1d5
            default -> 2.5f;
        };
        float perShot = Math.max(0f, (ammoAvgDice + bow.toDam) * mult);
        float dps = (shotsTenths / 10.0f) * perShot;
        if (heavyPen < 0) {
            dps *= 0.20f / (1.0f + 0.10f * (-heavyPen));
        }
        return dps;
    }

    /** Returns {@link #AMMO_SHOT}, {@link #AMMO_ARROW}, {@link #AMMO_BOLT}, or 0 for non-bows. */
    public static int bowAmmoBit(GearItem bow) {
        if (bow == null || !bow.present || bow.slot != GearProps.SLOT_BOW) return 0;
        GearCatalog.KindDef k = GearCatalog.get().kind(bow.kindId);
        String name = k != null ? k.singular() : (bow.raw != null ? bow.raw : "");
        String low = name.toLowerCase(Locale.ROOT);
        if (low.contains("sling")) return AMMO_SHOT;
        if (low.contains("crossbow")) return AMMO_BOLT;
        if (low.contains("bow")) return AMMO_ARROW;
        return 0;
    }

    // --- Caster armor encumbrance & mana calculation (P2) ---

    /**
     * True if logical slot {@code slot} is counted toward Angband 4.2's {@code calc_mana()}
     * armor weight cap (everything except weapon, bow, ring, amulet, light).
     */
    public static boolean isArmorSlot(int slot) {
        return slot == GearProps.SLOT_BODY
                || slot == GearProps.SLOT_CLOAK
                || slot == GearProps.SLOT_SHIELD
                || slot == GearProps.SLOT_HAT
                || slot == GearProps.SLOT_GLOVES
                || slot == GearProps.SLOT_BOOTS;
    }

    /** Base maximum SP before armor weight penalty ({@code player-calcs.c:1493-1500}). */
    public static int calcBaseMsp(int cls, int clvl, int spellStatInd) {
        if (!isCaster(cls)) return 0;
        int levels = clvl - classSpellFirst(cls) + 1;
        if (levels <= 0) return 0;
        return 1 + (ADJ_MAG_MANA[clampInd(spellStatInd)] * levels) / 100;
    }

    /** SP lost to armor exceeding {@code class.magic.spell_weight} ({@code player-calcs.c:1526-1532}). */
    public static int calcArmorManaLoss(int cls, int armorWeightTenths) {
        int maxWgt = classSpellWeight(cls);
        if (maxWgt <= 0) return 0;
        int excess = (armorWeightTenths - maxWgt) / 10;
        return Math.max(0, excess);
    }

    /**
     * True if {@code cls} is a spellcaster whose total equipped armor weight across all 6 armor
     * slots ({@code BODY, CLOAK, SHIELD, HAT, GLOVES, BOOTS}) exceeds {@code class.magic.spell_weight}
     * and triggers {@code state->cumber_armor} ({@code player-calcs.c:1503-1532}).
     *
     * <p>Note: Angband 4.2 removed legacy 3.x {@code PF_CUMBER_GLOVE}; plain gloves incur zero
     * mana or spell-fail penalty in Angband 4.2 unless their weight pushes total armor weight
     * past {@code spell_weight}.
     */
    public static boolean isCumberArmor(int cls, int armorWeightTenths) {
        return calcArmorManaLoss(cls, armorWeightTenths) > 0;
    }

    /** Net maximum SP after armor weight penalty ({@code player-calcs.c:1480-1536}). */
    public static int calcNetMsp(int cls, int clvl, int spellStatInd, int armorWeightTenths) {
        if (!isCaster(cls)) return 0;
        return Math.max(0, calcBaseMsp(cls, clvl, spellStatInd) - calcArmorManaLoss(cls, armorWeightTenths));
    }

    /** Total armor weight (in tenths of a pound) across a full 12-slot equipment array. */
    public static int totalArmorWeightTenths(GearItem[] equip12) {
        int sum = 0;
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
            GearItem g = equip12[i];
            if (g != null && g.present && isArmorSlot(GearProps.EQUIP_TO_SLOT[i])) {
                sum += Math.max(0, Math.round(g.weightLb * 10f));
            }
        }
        return sum;
    }

    // --- Carry weight & burden speed penalty (P2) ---

    /** Angband 4.2 {@code weight_limit()} in tenths of a pound ({@code player-calcs.c:1741-1750}). */
    public static int weightLimitTenths(int strInd) {
        return ADJ_STR_WGT[clampInd(strInd)] * 100;
    }

    /**
     * Exact Angband 4.2 burden speed loss (non-negative integer: {@code 0} = unburdened,
     * {@code 1} = {@code -1} speed, etc.; {@code player-calcs.c:2223-2226}).
     */
    public static int burdenSpeedPenalty(int totalWeightTenths, int strInd) {
        int limit = weightLimitTenths(strInd);
        int half = limit / 2;
        if (totalWeightTenths <= half) return 0;
        int step = Math.max(1, limit / 10);
        return (totalWeightTenths - half) / step;
    }

    private static int clampInd(int ind) {
        if (ind < 0) return 0;
        if (ind >= STAT_RANGE) return STAT_RANGE - 1;
        return ind;
    }
}
