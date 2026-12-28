package angband.training.inven;

import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.items.ItemCatalog;
import angband.training.spells.SpellPanel;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static angband.training.inven.InvenProps.*;

/**
 * Static Angband 4.2 inventory item metadata table (potions, scrolls, rods, wands, staves, food,
 * mushrooms, flasks, fuel torches, books, ammo, backup diggers) and 1-line description parser into
 * {@link InvenItem} records, plus {@link Snapshot} parsers for pack, quiver, equipment summary,
 * castable spells, and status flags.
 */
public final class InvenCatalog {

    private static final InvenCatalog DEFAULT = new InvenCatalog();

    public static InvenCatalog get() {
        return DEFAULT;
    }

    /** Static gamedata properties for one {@link ItemCatalog} item kind. */
    public record InvenDef(
            int itemId,
            int category,
            float unitWeightLb,
            int baseCost,
            int baseLevel,
            float healHp,
            int nutrition,
            float attackDmg,
            int statGainMask,
            boolean isDungeonBook,
            int bookMinLevel,
            int ammoType,
            int baseDd,
            int baseDs,
            long capFlags,
            boolean managedCandidate) {

        public boolean hasCap(int cap) {
            return InvenProps.hasCap(capFlags, cap);
        }

        public boolean isHeal() {
            return hasCap(CAP_HEAL) && healHp > 0f;
        }

        public boolean isHarmful() {
            return hasCap(CAP_HARMFUL);
        }

        public boolean isReusable() {
            return hasCap(CAP_REUSABLE);
        }
    }

    /**
     * A parsed inventory, quiver, floor, or store item instance (or {@link #EMPTY} for the
     * zero-addition sentinel).
     */
    public static final class InvenItem {
        public final boolean present;
        public final int itemId;        // 0..ItemCatalog.size()-1, or -1 if empty/unrecognized
        public final InvenDef def;      // non-null for present items; FALLBACK_DEF if unrecognized
        public final int stackCount;
        public final int charges;       // -1 if not wand/staff; >= 0 if parsed (N charges)
        public final int chargingCount; // >= 0 for rods (number currently charging)
        public final float unitWeightLb;
        public final int fuelTurns;
        public final int dd, ds, toHit, toDam;
        public final boolean egoAmmo;
        public final boolean egoLight;
        public final boolean unknown;
        public final boolean cursed;
        public final String raw;

        public InvenItem(boolean present, int itemId, InvenDef def, int stackCount, int charges,
                int chargingCount, float unitWeightLb, int fuelTurns, int dd, int ds, int toHit, int toDam,
                boolean egoAmmo, boolean egoLight, boolean unknown, boolean cursed, String raw) {
            this.present = present;
            this.itemId = itemId;
            this.def = def;
            this.stackCount = stackCount;
            this.charges = charges;
            this.chargingCount = chargingCount;
            this.unitWeightLb = unitWeightLb;
            this.fuelTurns = fuelTurns;
            this.dd = dd;
            this.ds = ds;
            this.toHit = toHit;
            this.toDam = toDam;
            this.egoAmmo = egoAmmo;
            this.egoLight = egoLight;
            this.unknown = unknown;
            this.cursed = cursed;
            this.raw = raw;
        }

        /** Structural zero-addition / do-nothing sentinel. */
        public static final InvenItem EMPTY = new InvenItem(false, -1,
                new InvenDef(-1, CAT_OTHER, 0f, 0, 0, 0f, 0, 0f, 0, false, 0, 0, 0, 0, 0L, false),
                0, -1, 0, 0f, 0, 0, 0, 0, 0, false, false, false, false, "");

        /** True if this item is managed by {@link InvenScorer} (consumables, devices, fuel, books, ammo, diggers). */
        public boolean isManagedCandidate() {
            if (!present || def == null || !def.managedCandidate) return false;
            if (def.category == CAT_LIGHT_FUEL && egoLight) return false;
            return true;
        }

        /** Returns a 1-unit view of this item (used when scoring +1 marginal unit). */
        public InvenItem singleUnit() {
            if (!present || stackCount <= 1) return this;
            int unitChg = charges >= 0 ? Math.max(0, charges / stackCount) : -1;
            int unitChging = chargingCount > 0 ? Math.min(1, chargingCount) : 0;
            return new InvenItem(true, itemId, def, 1, unitChg, unitChging, unitWeightLb,
                    fuelTurns, dd, ds, toHit, toDam, egoAmmo, egoLight, unknown, cursed, raw);
        }

        /** Returns a copy with stackCount changed to {@code newCount} (prorating wand/staff charges). */
        public InvenItem withCount(int newCount) {
            if (!present || newCount <= 0) return EMPTY;
            if (newCount == stackCount) return this;
            int newChg = charges;
            if (charges >= 0 && stackCount > 0) {
                newChg = Math.max(0, (charges * newCount) / stackCount);
            }
            int newChging = Math.min(newCount, chargingCount);
            return new InvenItem(true, itemId, def, newCount, newChg, newChging, unitWeightLb,
                    fuelTurns, dd, ds, toHit, toDam, egoAmmo, egoLight, unknown, cursed, raw);
        }
    }

    /** Compact summary of equipped items (resists, flags, light source, bow ammo type, enchant/curse needs). */
    public record EquipSummary(
            long resMask,
            long immMask,
            long flagMask,
            int lightKind,
            int lightFuelTurns,
            int bowAmmoBit,
            int bowMult,
            int equipFlags) {

        public boolean hasRes(int elemIdx) {
            return elemIdx >= 0 && ((resMask >>> elemIdx) & 1L) != 0L;
        }

        public boolean hasImm(int elemIdx) {
            return elemIdx >= 0 && ((immMask >>> elemIdx) & 1L) != 0L;
        }

        public boolean hasFlag(int flagIdx) {
            return flagIdx >= 0 && ((flagMask >>> flagIdx) & 1L) != 0L;
        }

        public boolean hasEquipFlag(int bit) {
            return (equipFlags & bit) != 0;
        }
    }

    /** Parsed quiver state from {@link Snapshot#EQUIP}. */
    public record QuiverSummary(int arrows, int bolts, int shots, int slotsUsed, List<InvenItem> entries) {
        public static final QuiverSummary EMPTY = new QuiverSummary(0, 0, 0, 0, List.of());
    }

    private static final InvenDef FALLBACK_DEF = new InvenDef(
            -1, CAT_OTHER, 1.0f, 0, 0, 0f, 0, 0f, 0, false, 0, 0, 0, 0, 0L, false);

    private final ItemCatalog itemCatalog = ItemCatalog.get();
    private final InvenDef[] defs;
    private final Map<String, InvenItem> parseCache = new ConcurrentHashMap<>();

    // Cached key item IDs for fast capability queries
    public final int idTorch;
    public final int idFlaskOil;
    public final int idRation;
    public final int idWaybread;
    public final int idClw;
    public final int idCsw;
    public final int idCcw;
    public final int idHealing;
    public final int idStarHealing;
    public final int idLife;
    public final int idNeutralizePoison;
    public final int idRestoreMana;
    public final int idSpeedPot;
    public final int idRodCuring;
    public final int idRodHealing;
    public final int idRodRecall;
    public final int idRodDetection;
    public final int idRodMapping;
    public final int idRodIllum;
    public final int idRodSpeed;
    public final int idStaffCuring;
    public final int idStaffHealing;
    public final int idStaffTeleport;
    public final int idStaffSpeed;
    public final int idStaffMagi;
    public final int idStaffDestruction;
    public final int idScrollPhase;
    public final int idScrollTeleport;
    public final int idScrollTeleportLevel;
    public final int idScrollRecall;
    public final int idScrollIdentify;
    public final int idScrollRemoveCurse;
    public final int idScrollStarRemoveCurse;

    private InvenCatalog() {
        int n = itemCatalog.size();
        this.defs = new InvenDef[n];
        Set<String> dungeonBooks = new HashSet<>(DUNGEON_BOOK_KEYS);
        for (int id = 0; id < n; id++) {
            defs[id] = buildDef(id, itemCatalog.key(id), itemCatalog.type(id), dungeonBooks);
        }
        idTorch = itemCatalog.id("light:Wooden Torch");
        idFlaskOil = itemCatalog.id("flask:Flask of oil");
        idRation = itemCatalog.id("food:Ration of Food");
        idWaybread = itemCatalog.id("food:Piece of Elvish Waybread");
        idClw = itemCatalog.id("potion:Cure Light Wounds");
        idCsw = itemCatalog.id("potion:Cure Serious Wounds");
        idCcw = itemCatalog.id("potion:Cure Critical Wounds");
        idHealing = itemCatalog.id("potion:Healing");
        idStarHealing = itemCatalog.id("potion:*Healing*");
        idLife = itemCatalog.id("potion:Life");
        idNeutralizePoison = itemCatalog.id("potion:Neutralize Poison");
        idRestoreMana = itemCatalog.id("potion:Restore Mana");
        idSpeedPot = itemCatalog.id("potion:Speed");
        idRodCuring = itemCatalog.id("rod:Curing");
        idRodHealing = itemCatalog.id("rod:Healing");
        idRodRecall = itemCatalog.id("rod:Recall");
        idRodDetection = itemCatalog.id("rod:Detection");
        idRodMapping = itemCatalog.id("rod:Magic Mapping");
        idRodIllum = itemCatalog.id("rod:Illumination");
        idRodSpeed = itemCatalog.id("rod:Speed");
        idStaffCuring = itemCatalog.id("staff:Curing");
        idStaffHealing = itemCatalog.id("staff:Healing");
        idStaffTeleport = itemCatalog.id("staff:Teleportation");
        idStaffSpeed = itemCatalog.id("staff:Speed");
        idStaffMagi = itemCatalog.id("staff:the Magi");
        idStaffDestruction = itemCatalog.id("staff:*Destruction*");
        idScrollPhase = itemCatalog.id("scroll:Phase Door");
        idScrollTeleport = itemCatalog.id("scroll:Teleportation");
        idScrollTeleportLevel = itemCatalog.id("scroll:Teleport Level");
        idScrollRecall = itemCatalog.id("scroll:Word of Recall");
        idScrollIdentify = itemCatalog.id("scroll:Identify Rune");
        idScrollRemoveCurse = itemCatalog.id("scroll:Remove Curse");
        idScrollStarRemoveCurse = itemCatalog.id("scroll:*Remove Curse*");
    }

    public int numItemIds() {
        return itemCatalog.size();
    }

    public InvenDef def(int itemId) {
        return itemId >= 0 && itemId < defs.length ? defs[itemId] : FALLBACK_DEF;
    }

    // --- Parsing item descriptions ---

    private static final Pattern WEIGHT_TRAIL = Pattern.compile("\\s+(\\d+\\.\\d)\\s+lb(?:\\s+\\d+)?\\s*$");
    private static final Pattern INSCRIPTION = Pattern.compile("\\s*\\{([^}]*)(?:\\}|$)");
    private static final Pattern CHARGES = Pattern.compile("\\((\\d+)\\s+charges?\\)");
    private static final Pattern CHARGING_N = Pattern.compile("\\((\\d+)\\s+charging\\)");
    private static final Pattern FUEL_TURNS = Pattern.compile("\\((\\d+)\\s+turns?\\)");
    private static final Pattern DICE = Pattern.compile("\\((\\d+)d(\\d+)\\)");
    private static final Pattern HIT_DAM = Pattern.compile("\\(([+-]\\d+),([+-]\\d+)\\)");

    /** Parses a 1-line item description (from inventory, quiver, floor, or store) into an {@link InvenItem}. */
    public InvenItem parse(String description) {
        if (description == null) return InvenItem.EMPTY;
        String d = description.strip();
        if (d.isEmpty() || d.equals("(nothing)")) return InvenItem.EMPTY;
        InvenItem cached = parseCache.get(d);
        if (cached != null) return cached;
        InvenItem parsed = parseUncached(d);
        if (parseCache.size() < 250_000) parseCache.put(d, parsed);
        return parsed;
    }

    private InvenItem parseUncached(String raw) {
        String s = raw;
        float rawWeight = -1f;
        Matcher wm = WEIGHT_TRAIL.matcher(s);
        if (wm.find()) {
            rawWeight = Float.parseFloat(wm.group(1));
            s = s.substring(0, wm.start()).strip();
        }

        boolean unknown = false;
        boolean cursed = false;
        int chargingCount = 0;
        Matcher im = INSCRIPTION.matcher(s);
        while (im.find()) {
            String ins = im.group(1).toLowerCase(Locale.ROOT);
            if (ins.contains("??")) unknown = true;
            if (ins.contains("cursed")) cursed = true;
            if (ins.contains("charging")) chargingCount = Math.max(chargingCount, 1);
        }
        s = INSCRIPTION.matcher(s).replaceAll("").strip();

        if (s.contains("(charging)")) {
            chargingCount = Math.max(chargingCount, 1);
            s = s.replace("(charging)", "").strip();
        }
        Matcher cmN = CHARGING_N.matcher(s);
        if (cmN.find()) {
            chargingCount = Integer.parseInt(cmN.group(1));
        }

        int charges = -1;
        Matcher chm = CHARGES.matcher(s);
        if (chm.find()) {
            charges = Integer.parseInt(chm.group(1));
        }

        int fuelTurns = 0;
        Matcher fm = FUEL_TURNS.matcher(s);
        if (fm.find()) {
            fuelTurns = Integer.parseInt(fm.group(1));
        }

        int stackCount = 1;
        if (s.startsWith("no more ")) {
            stackCount = 0;
        } else {
            int ci = 0;
            while (ci < s.length() && Character.isDigit(s.charAt(ci))) ci++;
            if (ci > 0 && ci < s.length() && s.charAt(ci) == ' ') {
                try {
                    stackCount = Math.max(1, Integer.parseInt(s.substring(0, ci)));
                } catch (NumberFormatException ignored) {
                    stackCount = 1;
                }
            }
        }

        int itemId = itemCatalog.parse(s);
        if (itemId == ItemCatalog.NONE) {
            itemId = itemCatalog.parse(raw);
        }
        InvenDef def = def(itemId);
        if (itemId >= 0 && itemCatalog.isUnknown(itemId)) {
            unknown = true;
        }

        int dd = def.baseDd;
        int ds = def.baseDs;
        int toHit = 0;
        int toDam = 0;
        boolean egoAmmo = false;
        boolean egoLight = false;
        if (isAmmoCategory(def.category)) {
            Matcher dm = DICE.matcher(s);
            if (dm.find()) {
                dd = Integer.parseInt(dm.group(1));
                ds = Integer.parseInt(dm.group(2));
            }
            Matcher hm = HIT_DAM.matcher(s);
            if (hm.find()) {
                toHit = Integer.parseInt(hm.group(1));
                toDam = Integer.parseInt(hm.group(2));
                if (toHit < 0 || toDam < 0) cursed = true;
            }
            String low = s.toLowerCase(Locale.ROOT);
            int paren = low.indexOf('(');
            String stem = paren > 0 ? low.substring(0, paren) : low;
            egoAmmo = stem.contains(" of ");
        } else if (def.category == CAT_LIGHT_FUEL) {
            String low = s.toLowerCase(Locale.ROOT);
            int paren = low.indexOf('(');
            String stem = paren > 0 ? low.substring(0, paren) : low;
            egoLight = stem.contains(" of ") || stem.contains("'");
        }

        float unitWeight = def.unitWeightLb;
        if (rawWeight >= 0f) {
            if (stackCount > 1 && def.unitWeightLb > 0f && rawWeight > def.unitWeightLb * 1.4f) {
                unitWeight = rawWeight / stackCount;
            } else {
                unitWeight = rawWeight;
            }
        }

        return new InvenItem(true, itemId, def, stackCount, charges, chargingCount,
                unitWeight, fuelTurns, dd, ds, toHit, toDam, egoAmmo, egoLight, unknown, cursed, raw);
    }

    // --- Snapshot parsing helpers ---

    /** Parses all occupied inventory slots (up to {@link InvenProps#MAX_PACK}) from {@link Snapshot#INVEN}. */
    public List<InvenItem> parsePack(Snapshot s) {
        List<InvenItem> out = new ArrayList<>(MAX_PACK);
        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.INVEN, y);
            if (r.length() < 4 || r.charAt(1) != ')') continue;
            char c = r.charAt(0);
            if (c >= 128 || !Character.isLetter(c)) continue;
            String body = r.substring(3).strip();
            if (body.isEmpty() || body.startsWith("in Quiver:")) continue;
            InvenItem it = parse(body);
            if (it.present) {
                out.add(it);
                if (out.size() >= MAX_PACK) break;
            }
        }
        return out;
    }

    /** Parses inventory slot letters alongside items (parallel to {@link #parsePack(Snapshot)}). */
    public List<PackSlot> parsePackSlots(Snapshot s) {
        List<PackSlot> out = new ArrayList<>(MAX_PACK);
        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.INVEN, y);
            if (r.length() < 4 || r.charAt(1) != ')') continue;
            char c = r.charAt(0);
            if (c >= 128 || !Character.isLetter(c)) continue;
            String body = r.substring(3).strip();
            if (body.isEmpty() || body.startsWith("in Quiver:")) continue;
            InvenItem it = parse(body);
            if (it.present) {
                out.add(new PackSlot(c, it));
                if (out.size() >= MAX_PACK) break;
            }
        }
        return out;
    }

    public record PackSlot(char letter, InvenItem item) {}

    /** Parses quiver ammo counts and entries from {@link Snapshot#EQUIP}. */
    public QuiverSummary parseQuiver(Snapshot s) {
        int arrows = 0, bolts = 0, shots = 0, slotsUsed = 0;
        List<InvenItem> entries = new ArrayList<>();
        boolean inQuiver = false;
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.EQUIP, y);
            if (!inQuiver) {
                if (r.startsWith("In quiver")) inQuiver = true;
                continue;
            }
            if (r.length() < 3 || r.charAt(1) != ')') continue;
            int colon = r.indexOf(": ");
            if (colon < 0) continue;
            String desc = r.substring(colon + 2).strip();
            if (desc.isEmpty()) continue;
            InvenItem it = parse(desc);
            if (!it.present) continue;
            entries.add(it);
            // Each quiver slot holds up to 40 missiles (Angband quiver slot math)
            slotsUsed += Math.max(1, (it.stackCount + 39) / 40);
            switch (it.def.category) {
                case CAT_ARROW -> arrows += it.stackCount;
                case CAT_BOLT -> bolts += it.stackCount;
                case CAT_SHOT -> shots += it.stackCount;
                default -> {}
            }
        }
        return new QuiverSummary(arrows, bolts, shots, slotsUsed, entries);
    }

    /** Summarizes equipment resists, flags, light source, bow ammo type, and enchant/curse needs. */
    public static EquipSummary summarizeEquip(GearItem[] equip12, CharContext ctx) {
        long resMask = CombatCalc.intrinsicResMask(ctx.race(), ctx.cls());
        long immMask = 0L;
        long flagMask = CombatCalc.intrinsicFlagMask(ctx.race(), ctx.cls(), ctx.clvl());
        int lightKind = LIGHT_NONE;
        int lightFuel = 0;
        int bowAmmoBit = 0;
        int bowMult = 0;
        int eqFlags = 0;
        int noFuelBit = GearProps.flagIndex("NO_FUEL");
        int takesFuelBit = GearProps.flagIndex("TAKES_FUEL");
        int burnsOutBit = GearProps.flagIndex("BURNS_OUT");

        if (equip12 != null) {
            for (int i = 0; i < Math.min(equip12.length, GearProps.NUM_EQUIP); i++) {
                GearItem g = equip12[i];
                if (g == null || !g.present) continue;
                for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
                    if (g.resists[e] >= 1) resMask |= 1L << e;
                    if (g.resists[e] >= 3) immMask |= 1L << e;
                }
                flagMask |= g.flags;
                if (g.cursed) eqFlags |= EQF_CURSED_EQUIP;
                if (g.unknown) eqFlags |= EQF_UNID_EQUIP;

                if (i == GearProps.EQ_WEAPON) {
                    if (g.isDigger()) eqFlags |= EQF_WIELDING_DIGGER;
                    if (g.artId == 0 && !g.unknown && g.toHit < 9) eqFlags |= EQF_NEED_ENCH_TOH;
                    if (g.artId == 0 && !g.unknown && g.toDam < 9) eqFlags |= EQF_NEED_ENCH_TOD;
                } else if (i == GearProps.EQ_BOW) {
                    bowAmmoBit = CombatCalc.bowAmmoBit(g);
                    bowMult = g.bowMult;
                } else if (i == GearProps.EQ_LIGHT) {
                    lightFuel = g.fuelTurns;
                    if (((g.flags >>> noFuelBit) & 1L) != 0L || g.artId > 0) {
                        lightKind = LIGHT_PERM;
                    } else if (((g.flags >>> takesFuelBit) & 1L) != 0L
                            || (g.raw != null && g.raw.toLowerCase(Locale.ROOT).contains("lantern"))) {
                        lightKind = LIGHT_LANTERN;
                    } else if (((g.flags >>> burnsOutBit) & 1L) != 0L
                            || (g.raw != null && g.raw.toLowerCase(Locale.ROOT).contains("torch"))) {
                        lightKind = LIGHT_TORCH;
                    }
                } else if (CombatCalc.isArmorSlot(GearProps.EQUIP_TO_SLOT[i])) {
                    if (g.artId == 0 && !g.unknown && g.toAc < 9) eqFlags |= EQF_NEED_ENCH_TOA;
                }
            }
        }
        return new EquipSummary(resMask, immMask, flagMask, lightKind, lightFuel, bowAmmoBit, bowMult, eqFlags);
    }

    /** Extracts low-fail castable spell capabilities from {@link Snapshot#SPELLS}. */
    public static long parseSpellCapMask(Snapshot s) {
        List<SpellPanel.Spell> spells = SpellPanel.parse(s);
        if (spells.isEmpty()) return 0L;
        int msp = Math.max(1, s.stat(Snapshot.MSP));
        return computeSpellCapMask(spells, msp, -1);
    }

    /**
     * Computes castable spell capabilities from a parsed spell list. If {@code excludeBook1Based > 0},
     * spells belonging to that 1-based book slot are excluded (used when stripping the last copy of a book).
     */
    public static long computeSpellCapMask(List<SpellPanel.Spell> spells, int msp, int excludeBook1Based) {
        long mask = 0L;
        for (SpellPanel.Spell sp : spells) {
            if (!sp.learned() || !sp.bookCarried()) continue;
            if (excludeBook1Based > 0 && sp.book() == excludeBook1Based) continue;
            if (sp.fail() > SpellPanel.MAX_SUBSTITUTE_FAIL) continue;
            if (sp.mana() > msp) continue;
            mask |= spellCapBitsForName(sp.name());
        }
        return mask;
    }

    /** Maps a spell name (possibly truncated to 20 chars as in {@link SpellPanel}) to {@code SP_*} bits. */
    public static long spellCapBitsForName(String name) {
        if (name == null || name.isEmpty()) return 0L;
        if (SpellPanel.sameName(name, "Minor Healing")) return spBit(SP_HEAL_LIGHT);
        if (SpellPanel.sameName(name, "Healing")) return spBit(SP_HEAL_BIG) | spBit(SP_CURE_POISON);
        if (SpellPanel.sameName(name, "Herbal Curing")) return spBit(SP_HEAL_BIG) | spBit(SP_CURE_POISON) | spBit(SP_REMOVE_HUNGER);
        if (SpellPanel.sameName(name, "Cure Poison")) return spBit(SP_CURE_POISON);
        if (SpellPanel.sameName(name, "Phase Door")) return spBit(SP_PHASE_DOOR);
        if (SpellPanel.sameName(name, "Portal") || SpellPanel.sameName(name, "Shadow Shift")) {
            return spBit(SP_PHASE_DOOR) | spBit(SP_TELEPORT);
        }
        if (SpellPanel.sameName(name, "Teleport Self") || SpellPanel.sameName(name, "Dimension Door")) {
            return spBit(SP_TELEPORT);
        }
        if (SpellPanel.sameName(name, "Teleport Level")) return spBit(SP_TELEPORT_LEVEL);
        if (SpellPanel.sameName(name, "Teleport Other")) return spBit(SP_TELEPORT_OTHER);
        if (SpellPanel.sameName(name, "Word of Recall")) return spBit(SP_RECALL);
        if (SpellPanel.sameName(name, "Remove Hunger")) return spBit(SP_REMOVE_HUNGER);
        if (SpellPanel.sameName(name, "Haste Self")) return spBit(SP_HASTE);
        if (SpellPanel.sameName(name, "Find Traps, Doors & Stairs")) return spBit(SP_DETECT_TRAP_DOOR);
        if (SpellPanel.sameName(name, "Detection")) return spBit(SP_DETECT_TRAP_DOOR) | spBit(SP_DETECT_MON);
        if (SpellPanel.sameName(name, "Detect Monsters") || SpellPanel.sameName(name, "Reveal Monsters")
                || SpellPanel.sameName(name, "Detect Life") || SpellPanel.sameName(name, "Detect Evil")
                || SpellPanel.sameName(name, "Read Minds") || SpellPanel.sameName(name, "Seek Battle")) {
            return spBit(SP_DETECT_MON);
        }
        if (SpellPanel.sameName(name, "Sense Surroundings") || SpellPanel.sameName(name, "Clairvoyance")) {
            return spBit(SP_MAPPING) | spBit(SP_DETECT_TRAP_DOOR);
        }
        if (SpellPanel.sameName(name, "Call Light") || SpellPanel.sameName(name, "Light Room")) {
            return spBit(SP_LIGHT);
        }
        if (SpellPanel.sameName(name, "Sense Invisible")) return spBit(SP_SEE_INVIS);
        if (SpellPanel.sameName(name, "Identify Rune")) return spBit(SP_IDENTIFY);
        if (SpellPanel.sameName(name, "Recharging")) return spBit(SP_RECHARGE);
        if (SpellPanel.sameName(name, "Remove Curse")) return spBit(SP_REMOVE_CURSE);
        if (SpellPanel.sameName(name, "Protection from Evil")) return spBit(SP_PFE);
        if (SpellPanel.sameName(name, "Glyph of Warding")) return spBit(SP_GLYPH);
        if (SpellPanel.sameName(name, "Banishment") || SpellPanel.sameName(name, "Mass Banishment")) {
            return spBit(SP_BANISH);
        }
        if (SpellPanel.sameName(name, "Word of Destruction")) return spBit(SP_DESTRUCTION);
        if (SpellPanel.sameName(name, "Turn Stone to Mud")) return spBit(SP_STONE_TO_MUD);
        if (SpellPanel.sameName(name, "Enchant Weapon") || SpellPanel.sameName(name, "Enchant Armour")) {
            return spBit(SP_ENCHANT);
        }
        return 0L;
    }

    /** Parses transient hunger / status flags from the bottom status bar and EXP stats of a {@link Snapshot}. */
    public static int parseStatusMask(Snapshot s) {
        int mask = 0;
        String bar = s.row(Snapshot.ROWS - 1);
        if (bar.contains("Hungry")) mask |= ST_HUNGRY;
        if (bar.contains("Weak") || bar.contains("Faint")) mask |= ST_WEAK | ST_HUNGRY;
        if (bar.contains("Poison")) mask |= ST_POISONED;
        if (bar.contains("Cut") || bar.contains("Graze") || bar.contains("Gash") || bar.contains("Wound")) {
            mask |= ST_CUT;
        }
        if (bar.contains("Blind")) mask |= ST_BLIND;
        if (bar.contains("Confused")) mask |= ST_CONFUSED;
        if (s.stat(Snapshot.EXP) < s.stat(Snapshot.MAX_EXP)) mask |= ST_DRAINED_EXP;
        return mask;
    }

    // --- Static metadata table from angband/lib/gamedata/object.txt & class.txt ---

    private static InvenDef buildDef(int id, String key, String type, Set<String> dungeonBooks) {
        int cat = categoryForType(type);
        if (key.startsWith(ItemCatalog.UNKNOWN_PREFIX)) {
            boolean managed = switch (type) {
                case "potion", "scroll", "wand", "staff", "rod", "mushroom" -> true;
                default -> false;
            };
            float wt = switch (type) {
                case "potion" -> 0.4f;
                case "scroll" -> 0.5f;
                case "wand" -> 1.0f;
                case "staff" -> 5.0f;
                case "rod" -> 1.5f;
                case "mushroom" -> 0.1f;
                default -> 0.2f;
            };
            long caps = (type.equals("rod") || type.equals("staff")) ? capBit(CAP_REUSABLE) : 0L;
            return new InvenDef(id, cat, wt, 50, 5, 0f, 0, 0f, 0, false, 0, 0, 0, 0, caps, managed);
        }

        // Spellbooks
        if (cat == CAT_BOOK) {
            boolean isDungeon = dungeonBooks.contains(key);
            int minLvl = BOOK_MIN_LEVEL.getOrDefault(key, isDungeon ? 20 : 1);
            int cost = isDungeon ? 10000 : (minLvl <= 1 ? 25 : minLvl <= 5 ? 100 : 400);
            return new InvenDef(id, cat, 3.0f, cost, minLvl, 0f, 0, 0f, 0, isDungeon, minLvl, 0, 0, 0, 0L, true);
        }

        // Ammo
        if (cat == CAT_ARROW || cat == CAT_BOLT || cat == CAT_SHOT) {
            return switch (key) {
                case "arrow:Arrow" -> new InvenDef(id, cat, 0.2f, 1, 3, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_ARROW, 1, 4, 0L, true);
                case "arrow:Seeker Arrow" -> new InvenDef(id, cat, 0.2f, 20, 55, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_ARROW, 4, 4, 0L, true);
                case "arrow:Mithril Arrow" -> new InvenDef(id, cat, 0.1f, 25, 55, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_ARROW, 3, 4, 0L, true);
                case "bolt:Bolt" -> new InvenDef(id, cat, 0.3f, 2, 3, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_BOLT, 1, 5, 0L, true);
                case "bolt:Seeker Bolt" -> new InvenDef(id, cat, 0.3f, 25, 65, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_BOLT, 4, 5, 0L, true);
                case "bolt:Mithril Bolt" -> new InvenDef(id, cat, 0.2f, 30, 50, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_BOLT, 3, 5, 0L, true);
                case "shot:Rounded Pebble" -> new InvenDef(id, cat, 0.4f, 1, 0, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_SHOT, 1, 2, 0L, true);
                case "shot:Iron Shot" -> new InvenDef(id, cat, 0.5f, 2, 3, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_SHOT, 1, 4, 0L, true);
                case "shot:Mithril Shot" -> new InvenDef(id, cat, 0.2f, 20, 40, 0f, 0, 0f, 0, false, 0, CombatCalc.AMMO_SHOT, 2, 4, 0L, true);
                default -> new InvenDef(id, cat, 0.2f, 2, 3, 0f, 0, 0f, 0, false, 0, 0, 1, 4, 0L, true);
            };
        }

        // Fuel, lights, diggers, chests
        if (key.equals("light:Wooden Torch")) {
            return new InvenDef(id, CAT_LIGHT_FUEL, 2.2f, 2, 1, 0f, 0, 0f, 0, false, 0, 0, 0, 0, capBit(CAP_FUEL_TORCH), true);
        }
        if (key.equals("flask:Flask of oil")) {
            return new InvenDef(id, CAT_FLASK, 2.0f, 3, 1, 0f, 0, 0f, 0, false, 0, 0, 0, 0, capBit(CAP_FUEL_OIL), true);
        }
        if (type.equals("digger")) {
            float wt = key.contains("Mattock") ? 25.0f : key.contains("Pick") ? 15.0f : 6.0f;
            int cost = key.contains("Mattock") ? 250 : key.contains("Pick") ? 50 : 10;
            return new InvenDef(id, CAT_OTHER, wt, cost, 1, 0f, 0, 0f, 0, false, 0, 0, 0, 0, capBit(CAP_DIG_TUNNEL), true);
        }
        if (type.equals("chest")) {
            return new InvenDef(id, CAT_OTHER, 30.0f, 20, 5, 0f, 0, 0f, 0, false, 0, 0, 0, 0, 0L, true);
        }

        // Food & Mushrooms (exact values from object.txt)
        if (cat == CAT_FOOD) {
            return switch (key) {
                case "food:Hard Biscuit" -> defFood(id, cat, 0.2f, 1, 0, 0f, 10, capBit(CAP_HARMFUL)); // EF_CRUNCH
                case "food:Apple" -> defFood(id, cat, 0.4f, 3, 0, 0f, 10, capBit(CAP_FOOD_LO));
                case "food:Handful of Dried Fruits" -> defFood(id, cat, 0.3f, 3, 0, 0f, 15, capBit(CAP_FOOD_LO));
                case "food:Slime Mold" -> defFood(id, cat, 0.2f, 2, 30, 0f, 15, capBit(CAP_FOOD_LO));
                case "food:Ration of Food" -> defFood(id, cat, 0.8f, 3, 0, 0f, 30, capBit(CAP_FOOD_HI));
                case "food:Scrap of Flesh" -> defFood(id, cat, 0.5f, 0, 50, 0f, 10, capBit(CAP_HARMFUL));
                case "food:Slice of Meat" -> defFood(id, cat, 1.0f, 3, 10, 0f, 40, capBit(CAP_FOOD_HI));
                case "food:Honey-cake" -> defFood(id, cat, 1.0f, 10, 20, 0f, 60, capBit(CAP_FOOD_HI));
                case "food:Piece of Elvish Waybread" -> defFood(id, cat, 0.3f, 10, 30, 18f, 75,
                        capBit(CAP_FOOD_HI) | capBit(CAP_CURE_POISON) | capBit(CAP_HEAL));
                case "food:Flask of Whisky" -> defFood(id, cat, 0.5f, 1, 0, 0f, 3, capBit(CAP_HARMFUL));
                case "food:Pint of Fine Wine" -> defFood(id, cat, 1.0f, 2, 0, 0f, 3, capBit(CAP_FOOD_LO) | capBit(CAP_CURE_FEAR));
                case "food:Sip of Miruvor" -> defFood(id, cat, 0.2f, 100, 10, 0f, 3, capBit(CAP_FOOD_LO) | capBit(CAP_RESTORE_STATS));
                case "food:Swig of Orcish Liquor" -> defFood(id, cat, 0.2f, 1, 20, 0f, 5, capBit(CAP_HARMFUL));
                case "food:Draught of the Ents" -> new InvenDef(id, cat, 1.0f, 2000, 60, 0f, 60, 0f,
                        (1 << CombatCalc.STAT_STR) | (1 << CombatCalc.STAT_CON), false, 0, 0, 0, 0,
                        capBit(CAP_FOOD_HI) | capBit(CAP_RESTORE_STATS) | capBit(CAP_STAT_GAIN), true);
                default -> defFood(id, cat, 0.5f, 3, 0, 0f, 15, capBit(CAP_FOOD_LO));
            };
        }

        if (cat == CAT_MUSHROOM) {
            return switch (key) {
                case "mushroom:Second Sight" -> defFood(id, cat, 0.1f, 200, 5, 0f, 5,
                        capBit(CAP_FOOD_LO) | capBit(CAP_CURE_BLIND) | capBit(CAP_DETECT_MONSTER));
                case "mushroom:Fast Recovery" -> defFood(id, cat, 0.1f, 200, 5, 30f, 5,
                        capBit(CAP_FOOD_LO) | capBit(CAP_HEAL) | capBit(CAP_CURE_STUN)
                                | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON) | capBit(CAP_CURE_BLIND));
                case "mushroom:Vigor" -> defFood(id, cat, 0.1f, 200, 20, 0f, 5,
                        capBit(CAP_FOOD_LO) | capBit(CAP_RESTORE_STATS));
                case "mushroom:Clear Mind" -> defFood(id, cat, 0.1f, 200, 5, 0f, 5,
                        capBit(CAP_FOOD_LO) | capBit(CAP_RESTORE_MANA) | capBit(CAP_CURE_CONF) | capBit(CAP_CURE_FEAR));
                case "mushroom:Emergency" -> defFood(id, cat, 0.1f, 60, 5, 200f, 5,
                        capBit(CAP_FOOD_LO) | capBit(CAP_HEAL) | capBit(CAP_TEMP_RES_FIRE) | capBit(CAP_TEMP_RES_COLD));
                case "mushroom:Terror" -> defFood(id, cat, 0.1f, 60, 5, 0f, 5, capBit(CAP_HARMFUL));
                case "mushroom:Stoneskin" -> defFood(id, cat, 0.1f, 60, 10, 0f, 5,
                        capBit(CAP_FOOD_LO) | capBit(CAP_STONESKIN));
                case "mushroom:Turbulence" -> defFood(id, cat, 0.1f, 60, 5, 0f, 0, capBit(CAP_HARMFUL));
                case "mushroom:Debility" -> defFood(id, cat, 0.1f, 20, 10, 0f, 5,
                        capBit(CAP_HARMFUL) | capBit(CAP_RESTORE_MANA));
                case "mushroom:Sprinting" -> defFood(id, cat, 0.1f, 100, 15, 0f, 5,
                        capBit(CAP_FOOD_LO) | capBit(CAP_SPEED));
                case "mushroom:Purging" -> defFood(id, cat, 0.1f, 60, 15, 0f, 0,
                        capBit(CAP_CURE_POISON) | capBit(CAP_RESTORE_STATS));
                case "mushroom:Shadows" -> defFood(id, cat, 0.1f, 300, 50, 0f, 5, capBit(CAP_FOOD_LO));
                default -> defFood(id, cat, 0.1f, 50, 5, 0f, 5, capBit(CAP_FOOD_LO));
            };
        }

        // Potions (exact values from object.txt)
        if (cat == CAT_POTION) {
            return switch (key) {
                case "potion:Strength" -> defStatPot(id, 8000, 30, 1 << CombatCalc.STAT_STR);
                case "potion:Intelligence" -> defStatPot(id, 8000, 30, 1 << CombatCalc.STAT_INT);
                case "potion:Wisdom" -> defStatPot(id, 8000, 30, 1 << CombatCalc.STAT_WIS);
                case "potion:Dexterity" -> defStatPot(id, 8000, 30, 1 << CombatCalc.STAT_DEX);
                case "potion:Constitution" -> defStatPot(id, 8000, 30, 1 << CombatCalc.STAT_CON);
                case "potion:Augmentation" -> defStatPot(id, 40000, 40, 0x1F);
                case "potion:Experience" -> defSimple(id, cat, 0.4f, 25000, 65, 0f, 0, 0f, capBit(CAP_ACQUIRE_EXP));

                case "potion:Cure Light Wounds" -> defSimple(id, cat, 0.4f, 20, 0, 20f, 1, 0f,
                        capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_CONF));
                case "potion:Cure Serious Wounds" -> defSimple(id, cat, 0.4f, 70, 3, 40f, 1, 0f,
                        capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_CONF));
                case "potion:Cure Critical Wounds" -> defSimple(id, cat, 0.4f, 200, 5, 60f, 1, 0f,
                        capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON)
                                | capBit(CAP_CURE_STUN) | capBit(CAP_CURE_CONF));
                case "potion:Healing" -> defSimple(id, cat, 0.4f, 800, 15, 300f, 1, 0f,
                        capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON)
                                | capBit(CAP_CURE_STUN) | capBit(CAP_CURE_CONF));
                case "potion:*Healing*" -> defSimple(id, cat, 0.4f, 1500, 40, 1200f, 0, 0f,
                        capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON)
                                | capBit(CAP_CURE_STUN) | capBit(CAP_CURE_CONF));
                case "potion:Life" -> defSimple(id, cat, 0.4f, 5000, 60, 5000f, 0, 0f,
                        capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON)
                                | capBit(CAP_CURE_STUN) | capBit(CAP_CURE_CONF)
                                | capBit(CAP_RESTORE_LIFE) | capBit(CAP_RESTORE_STATS));

                case "potion:Neutralize Poison" -> defSimple(id, cat, 0.4f, 75, 5, 0f, 0, 0f, capBit(CAP_CURE_POISON));
                case "potion:Restore Mana" -> defSimple(id, cat, 0.4f, 350, 25, 0f, 0, 0f, capBit(CAP_RESTORE_MANA));
                case "potion:Restore Life Levels" -> defSimple(id, cat, 0.4f, 400, 40, 0f, 0, 0f, capBit(CAP_RESTORE_LIFE));

                case "potion:Brawn" -> defBrawnPot(id, 1000, 3, 1 << CombatCalc.STAT_STR);
                case "potion:Intellect" -> defBrawnPot(id, 1000, 20, 1 << CombatCalc.STAT_INT);
                case "potion:Contemplation" -> defBrawnPot(id, 1000, 20, 1 << CombatCalc.STAT_WIS);
                case "potion:Nimbleness" -> defBrawnPot(id, 1000, 5, 1 << CombatCalc.STAT_DEX);
                case "potion:Toughness" -> defBrawnPot(id, 1000, 10, 1 << CombatCalc.STAT_CON);

                case "potion:Enlightenment" -> defSimple(id, cat, 0.4f, 800, 25, 0f, 0, 0f, capBit(CAP_MAGIC_MAPPING));
                case "potion:*Enlightenment*" -> new InvenDef(id, cat, 0.4f, 12000, 70, 0f, 0, 0f,
                        (1 << CombatCalc.STAT_INT) | (1 << CombatCalc.STAT_WIS), false, 0, 0, 0, 0,
                        capBit(CAP_MAGIC_MAPPING) | capBit(CAP_DETECT_OBJECT) | capBit(CAP_DETECT_MONSTER) | capBit(CAP_STAT_GAIN), true);

                case "potion:Speed" -> defSimple(id, cat, 0.4f, 75, 1, 0f, 0, 0f, capBit(CAP_SPEED));
                case "potion:Heroism" -> defSimple(id, cat, 0.4f, 25, 1, 10f, 0, 0f,
                        capBit(CAP_HERO_BERSERK) | capBit(CAP_CURE_FEAR) | capBit(CAP_HEAL));
                case "potion:Berserk Strength" -> defSimple(id, cat, 0.4f, 80, 3, 30f, 0, 0f,
                        capBit(CAP_HERO_BERSERK) | capBit(CAP_CURE_FEAR) | capBit(CAP_HEAL));
                case "potion:Boldness" -> defSimple(id, cat, 0.4f, 8, 1, 0f, 0, 0f, capBit(CAP_CURE_FEAR));
                case "potion:Resist Heat" -> defSimple(id, cat, 0.4f, 30, 30, 0f, 0, 0f, capBit(CAP_TEMP_RES_FIRE));
                case "potion:Resist Cold" -> defSimple(id, cat, 0.4f, 30, 30, 0f, 0, 0f, capBit(CAP_TEMP_RES_COLD));
                case "potion:Resist Poison" -> defSimple(id, cat, 0.4f, 30, 20, 0f, 0, 0f,
                        capBit(CAP_TEMP_RES_POIS) | capBit(CAP_CURE_POISON));
                case "potion:True Seeing" -> defSimple(id, cat, 0.4f, 50, 3, 0f, 0, 0f,
                        capBit(CAP_CURE_BLIND) | capBit(CAP_DETECT_INVIS));
                case "potion:Infravision" -> defSimple(id, cat, 0.4f, 20, 3, 0f, 0, 0f, 0L);
                case "potion:Slime Mold Juice" -> defSimple(id, cat, 0.4f, 2, 0, 0f, 10, 0f, capBit(CAP_FOOD_LO));
                case "potion:Dragon Breath" -> defSimple(id, cat, 0.4f, 100, 40, 0f, 0, 80f, capBit(CAP_ATTACK_DEVICE));

                case "potion:Sleep", "potion:Blindness", "potion:Confusion", "potion:Poison",
                        "potion:Slowness", "potion:Surprise", "potion:Salt Water" ->
                        defSimple(id, cat, 0.4f, 0, 0, 0f, 0, 0f, capBit(CAP_HARMFUL));
                default -> defSimple(id, cat, 0.4f, 20, 5, 0f, 0, 0f, 0L);
            };
        }

        // Scrolls (exact values from object.txt)
        if (cat == CAT_SCROLL) {
            return switch (key) {
                case "scroll:Phase Door" -> defSimple(id, cat, 0.5f, 15, 1, 0f, 0, 0f, capBit(CAP_PHASE_DOOR));
                case "scroll:Teleportation" -> defSimple(id, cat, 0.5f, 40, 10, 0f, 0, 0f, capBit(CAP_TELEPORT));
                case "scroll:Teleport Level" -> defSimple(id, cat, 0.5f, 800, 20, 0f, 0, 0f,
                        capBit(CAP_TELEPORT_LEVEL) | capBit(CAP_TELEPORT));
                case "scroll:Magic Mapping" -> defSimple(id, cat, 0.5f, 65, 5, 0f, 0, 0f, capBit(CAP_MAGIC_MAPPING));
                case "scroll:Treasure Detection" -> defSimple(id, cat, 0.5f, 70, 0, 0f, 0, 0f, capBit(CAP_DETECT_OBJECT));
                case "scroll:Detect Invisible" -> defSimple(id, cat, 0.5f, 15, 1, 0f, 0, 0f, capBit(CAP_DETECT_INVIS));
                case "scroll:Identify Rune" -> defSimple(id, cat, 0.5f, 200, 1, 0f, 0, 0f, capBit(CAP_IDENTIFY));
                case "scroll:Enchant Weapon To-Hit" -> defSimple(id, cat, 0.5f, 125, 15, 0f, 0, 0f, capBit(CAP_ENCHANT_WEP));
                case "scroll:Enchant Weapon To-Dam" -> defSimple(id, cat, 0.5f, 125, 15, 0f, 0, 0f, capBit(CAP_ENCHANT_WEP));
                case "scroll:Enchant Armour" -> defSimple(id, cat, 0.5f, 125, 15, 0f, 0, 0f, capBit(CAP_ENCHANT_ARM));
                case "scroll:*Enchant Weapon*" -> defSimple(id, cat, 0.5f, 500, 50, 0f, 0, 0f, capBit(CAP_ENCHANT_WEP));
                case "scroll:*Enchant Armour*" -> defSimple(id, cat, 0.5f, 500, 50, 0f, 0, 0f, capBit(CAP_ENCHANT_ARM));
                case "scroll:Remove Curse" -> defSimple(id, cat, 0.5f, 100, 10, 0f, 0, 0f, capBit(CAP_REMOVE_CURSE));
                case "scroll:*Remove Curse*" -> defSimple(id, cat, 0.5f, 8000, 50, 0f, 0, 0f,
                        capBit(CAP_REMOVE_CURSE) | capBit(CAP_STAR_REMOVE_CURSE));
                case "scroll:Acquirement" -> defSimple(id, cat, 0.5f, 5000, 20, 0f, 0, 0f, capBit(CAP_ACQUIRE_EXP));
                case "scroll:*Acquirement*" -> defSimple(id, cat, 0.5f, 10000, 60, 0f, 0, 0f, capBit(CAP_ACQUIRE_EXP));
                case "scroll:Dispel Undead" -> defSimple(id, cat, 0.5f, 200, 40, 0f, 0, 60f, capBit(CAP_ATTACK_DEVICE));
                case "scroll:Banishment" -> defSimple(id, cat, 0.5f, 2500, 40, 0f, 0, 0f, capBit(CAP_BANISH));
                case "scroll:Mass Banishment" -> defSimple(id, cat, 0.5f, 3000, 50, 0f, 0, 0f,
                        capBit(CAP_MASS_BANISH) | capBit(CAP_BANISH));
                case "scroll:Remove Hunger" -> defSimple(id, cat, 0.5f, 10, 5, 0f, 50, 0f, capBit(CAP_FOOD_HI));
                case "scroll:Light" -> defSimple(id, cat, 0.5f, 15, 0, 0f, 0, 0f, capBit(CAP_LIGHT_AREA));
                case "scroll:Word of Recall" -> defSimple(id, cat, 0.5f, 125, 5, 0f, 0, 0f, capBit(CAP_RECALL));
                case "scroll:Recharging" -> defSimple(id, cat, 0.5f, 200, 40, 0f, 0, 0f, capBit(CAP_RECHARGE));
                case "scroll:Door Destruction" -> defSimple(id, cat, 0.5f, 50, 10, 0f, 0, 0f, capBit(CAP_DIG_TUNNEL));
                case "scroll:Deep Descent" -> defSimple(id, cat, 0.5f, 250, 10, 0f, 0, 0f, capBit(CAP_TELEPORT_LEVEL));
                case "scroll:Blessing" -> defSimple(id, cat, 0.5f, 15, 1, 0f, 0, 0f, capBit(CAP_BLESS));
                case "scroll:Holy Chant" -> defSimple(id, cat, 0.5f, 40, 10, 0f, 0, 0f, capBit(CAP_BLESS));
                case "scroll:Holy Prayer" -> defSimple(id, cat, 0.5f, 80, 25, 0f, 0, 0f, capBit(CAP_BLESS));
                case "scroll:Protection from Evil" -> defSimple(id, cat, 0.5f, 50, 30, 0f, 0, 0f, capBit(CAP_PROT_EVIL));
                case "scroll:Monster Confusion" -> defSimple(id, cat, 0.5f, 30, 5, 0f, 0, 0f, capBit(CAP_CC_DEVICE));
                case "scroll:Rune of Protection" -> defSimple(id, cat, 0.5f, 500, 60, 0f, 0, 0f, capBit(CAP_GLYPH));
                case "scroll:*Destruction*" -> defSimple(id, cat, 0.5f, 1000, 40, 0f, 0, 0f, capBit(CAP_DESTRUCTION));
                case "scroll:Summon Monster", "scroll:Summon Undead", "scroll:Aggravate Monster",
                        "scroll:Curse Weapon", "scroll:Curse Armour", "scroll:Darkness", "scroll:Trap Creation" ->
                        defSimple(id, cat, 0.5f, 0, 5, 0f, 0, 0f, capBit(CAP_HARMFUL));
                default -> defSimple(id, cat, 0.5f, 20, 5, 0f, 0, 0f, 0L);
            };
        }

        // Wands (exact values from object.txt)
        if (cat == CAT_WAND) {
            return switch (key) {
                case "wand:Magic Missile" -> defSimple(id, cat, 1.0f, 200, 3, 0f, 0, 7.5f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Lightning Bolts" -> defSimple(id, cat, 1.0f, 600, 15, 0f, 0, 21f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Frost Bolts" -> defSimple(id, cat, 1.0f, 800, 20, 0f, 0, 54f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Fire Bolts" -> defSimple(id, cat, 1.0f, 1000, 30, 0f, 0, 54f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Acid Bolts" -> defSimple(id, cat, 1.0f, 950, 30, 0f, 0, 45f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Stinking Cloud" -> defSimple(id, cat, 1.0f, 400, 5, 0f, 0, 12f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Lightning Balls" -> defSimple(id, cat, 1.0f, 1200, 35, 0f, 0, 64f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Cold Balls" -> defSimple(id, cat, 1.0f, 1500, 40, 0f, 0, 100f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Fire Balls" -> defSimple(id, cat, 1.0f, 1800, 55, 0f, 0, 144f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Acid Balls" -> defSimple(id, cat, 1.0f, 1650, 50, 0f, 0, 120f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Slow Monster", "wand:Confuse Monster", "wand:Hold Monster",
                        "wand:Stun Monster", "wand:Scare Monster", "wand:Polymorph" ->
                        defSimple(id, cat, 1.0f, 500, 10, 0f, 0, 0f, capBit(CAP_CC_DEVICE));
                case "wand:Light" -> defSimple(id, cat, 1.0f, 200, 3, 0f, 0, 27f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Stone to Mud" -> defSimple(id, cat, 1.0f, 300, 10, 0f, 0, 0f, capBit(CAP_DIG_TUNNEL));
                case "wand:Teleport Other" -> defSimple(id, cat, 1.0f, 3500, 20, 0f, 0, 0f, capBit(CAP_TELEPORT_OTHER));
                case "wand:Disable Traps" -> defSimple(id, cat, 1.0f, 700, 20, 0f, 0, 0f, capBit(CAP_DISABLE_TRAPS));
                case "wand:Wonder" -> defSimple(id, cat, 1.0f, 250, 3, 0f, 0, 20f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Dragon's Flame" -> defSimple(id, cat, 1.0f, 2400, 55, 0f, 0, 200f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Dragon's Frost" -> defSimple(id, cat, 1.0f, 2400, 50, 0f, 0, 160f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Dragon's Breath" -> defSimple(id, cat, 1.0f, 2400, 60, 0f, 0, 160f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Drain Life" -> defSimple(id, cat, 1.0f, 1200, 50, 0f, 0, 150f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Annihilation" -> defSimple(id, cat, 1.0f, 3000, 60, 0f, 0, 250f, capBit(CAP_ATTACK_DEVICE));
                case "wand:Darkness", "wand:Clone Monster", "wand:Heal Monster", "wand:Haste Monster" ->
                        defSimple(id, cat, 1.0f, 0, 5, 0f, 0, 0f, capBit(CAP_HARMFUL));
                default -> defSimple(id, cat, 1.0f, 300, 10, 0f, 0, 0f, 0L);
            };
        }

        // Staves (exact values from object.txt)
        if (cat == CAT_STAFF) {
            long r = capBit(CAP_REUSABLE);
            return switch (key) {
                case "staff:Summoning", "staff:Haste Monsters", "staff:Darkness" ->
                        defSimple(id, cat, 5.0f, 0, 10, 0f, 0, 0f, capBit(CAP_HARMFUL));
                case "staff:Earthquakes" -> defSimple(id, cat, 5.0f, 350, 40, 0f, 0, 0f, r | capBit(CAP_DIG_TUNNEL));
                case "staff:*Destruction*" -> defSimple(id, cat, 5.0f, 6000, 50, 0f, 0, 0f, r | capBit(CAP_DESTRUCTION));
                case "staff:Confuse Monsters", "staff:Slow Monsters", "staff:Sleep Monsters" ->
                        defSimple(id, cat, 5.0f, 800, 15, 0f, 0, 0f, r | capBit(CAP_CC_DEVICE));
                case "staff:Detect Invisible" -> defSimple(id, cat, 5.0f, 200, 5, 0f, 0, 0f, r | capBit(CAP_DETECT_INVIS));
                case "staff:Detect Evil" -> defSimple(id, cat, 5.0f, 350, 20, 0f, 0, 0f, r | capBit(CAP_DETECT_MONSTER));
                case "staff:Mapping" -> defSimple(id, cat, 5.0f, 600, 20, 0f, 0, 0f, r | capBit(CAP_MAGIC_MAPPING));
                case "staff:Curing" -> defSimple(id, cat, 5.0f, 500, 25, 0f, 0, 0f,
                        r | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON)
                                | capBit(CAP_CURE_STUN) | capBit(CAP_CURE_CONF));
                case "staff:Cure Light Wounds" -> defSimple(id, cat, 5.0f, 350, 5, 20f, 0, 0f,
                        r | capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_CONF));
                case "staff:Healing" -> defSimple(id, cat, 5.0f, 5000, 70, 300f, 0, 0f,
                        r | capBit(CAP_HEAL) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON)
                                | capBit(CAP_CURE_STUN) | capBit(CAP_CURE_CONF));
                case "staff:Dispel Evil" -> defSimple(id, cat, 5.0f, 1200, 50, 0f, 0, 60f, r | capBit(CAP_ATTACK_DEVICE));
                case "staff:Banishment" -> defSimple(id, cat, 5.0f, 5000, 70, 0f, 0, 0f, r | capBit(CAP_BANISH));
                case "staff:Power" -> defSimple(id, cat, 5.0f, 4000, 70, 0f, 0, 120f, r | capBit(CAP_ATTACK_DEVICE));
                case "staff:Holiness" -> defSimple(id, cat, 5.0f, 3500, 70, 50f, 0, 120f,
                        r | capBit(CAP_ATTACK_DEVICE) | capBit(CAP_HEAL) | capBit(CAP_PROT_EVIL)
                                | capBit(CAP_CURE_POISON) | capBit(CAP_CURE_FEAR) | capBit(CAP_CURE_STUN)
                                | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CONF));
                case "staff:Light" -> defSimple(id, cat, 5.0f, 250, 5, 0f, 0, 0f, r | capBit(CAP_LIGHT_AREA));
                case "staff:Starlight" -> defSimple(id, cat, 5.0f, 800, 20, 0f, 0, 27f,
                        r | capBit(CAP_LIGHT_AREA) | capBit(CAP_ATTACK_DEVICE));
                case "staff:Teleportation" -> defSimple(id, cat, 5.0f, 2000, 20, 0f, 0, 0f, r | capBit(CAP_TELEPORT));
                case "staff:Speed" -> defSimple(id, cat, 5.0f, 2000, 40, 0f, 0, 0f, r | capBit(CAP_SPEED));
                case "staff:Remove Curse" -> defSimple(id, cat, 5.0f, 1500, 40, 0f, 0, 0f, r | capBit(CAP_REMOVE_CURSE));
                case "staff:the Magi" -> defSimple(id, cat, 5.0f, 4500, 70, 0f, 0, 0f,
                        r | capBit(CAP_RESTORE_MANA) | capBit(CAP_RESTORE_STATS));
                default -> defSimple(id, cat, 5.0f, 500, 20, 0f, 0, 0f, r);
            };
        }

        // Rods (exact values from object.txt)
        if (cat == CAT_ROD) {
            long r = capBit(CAP_REUSABLE);
            return switch (key) {
                case "rod:Treasure Location" -> defSimple(id, cat, 1.5f, 1000, 10, 0f, 0, 0f, r | capBit(CAP_DETECT_OBJECT));
                case "rod:Detection" -> defSimple(id, cat, 1.5f, 3000, 30, 0f, 0, 0f,
                        r | capBit(CAP_DETECT_TRAP_DOOR) | capBit(CAP_DETECT_INVIS)
                                | capBit(CAP_DETECT_MONSTER) | capBit(CAP_DETECT_OBJECT));
                case "rod:Magic Mapping" -> defSimple(id, cat, 1.5f, 2000, 35, 0f, 0, 0f,
                        r | capBit(CAP_MAGIC_MAPPING) | capBit(CAP_DETECT_TRAP_DOOR));
                case "rod:Probing" -> defSimple(id, cat, 1.5f, 1000, 30, 0f, 0, 0f, r);
                case "rod:Fire Bolts" -> defSimple(id, cat, 1.5f, 3000, 35, 0f, 0, 54f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Frost Bolts" -> defSimple(id, cat, 1.5f, 2500, 25, 0f, 0, 54f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Lightning Bolts" -> defSimple(id, cat, 1.5f, 2000, 20, 0f, 0, 21f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Acid Bolts" -> defSimple(id, cat, 1.5f, 3500, 40, 0f, 0, 54f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Fire Balls" -> defSimple(id, cat, 1.5f, 5000, 75, 0f, 0, 144f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Cold Balls" -> defSimple(id, cat, 1.5f, 4500, 60, 0f, 0, 100f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Lightning Balls" -> defSimple(id, cat, 1.5f, 4000, 55, 0f, 0, 64f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Acid Balls" -> defSimple(id, cat, 1.5f, 5500, 70, 0f, 0, 120f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Slow Monster", "rod:Hold Monster", "rod:Polymorph" ->
                        defSimple(id, cat, 1.5f, 1500, 35, 0f, 0, 0f, r | capBit(CAP_CC_DEVICE));
                case "rod:Curing" -> defSimple(id, cat, 1.5f, 1000, 40, 0f, 0, 0f,
                        r | capBit(CAP_CURE_BLIND) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_POISON)
                                | capBit(CAP_CURE_STUN) | capBit(CAP_CURE_CONF));
                case "rod:Healing" -> defSimple(id, cat, 1.5f, 20000, 80, 500f, 0, 0f,
                        r | capBit(CAP_HEAL) | capBit(CAP_CURE_CUT) | capBit(CAP_CURE_STUN));
                case "rod:Restoration" -> defSimple(id, cat, 1.5f, 25000, 80, 0f, 0, 0f,
                        r | capBit(CAP_RESTORE_STATS) | capBit(CAP_RESTORE_LIFE));
                case "rod:Drain Life" -> defSimple(id, cat, 1.5f, 3600, 75, 0f, 0, 150f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Teleport Other" -> defSimple(id, cat, 1.5f, 5000, 35, 0f, 0, 0f, r | capBit(CAP_TELEPORT_OTHER));
                case "rod:Disable Traps" -> defSimple(id, cat, 1.5f, 2100, 35, 0f, 0, 0f, r | capBit(CAP_DISABLE_TRAPS));
                case "rod:Light" -> defSimple(id, cat, 1.5f, 500, 10, 0f, 0, 27f, r | capBit(CAP_ATTACK_DEVICE));
                case "rod:Illumination" -> defSimple(id, cat, 1.5f, 1000, 20, 0f, 0, 0f, r | capBit(CAP_LIGHT_AREA));
                case "rod:Recall" -> defSimple(id, cat, 1.5f, 4000, 30, 0f, 0, 0f, r | capBit(CAP_RECALL));
                case "rod:Speed" -> defSimple(id, cat, 1.5f, 25000, 55, 0f, 0, 0f, r | capBit(CAP_SPEED));
                default -> defSimple(id, cat, 1.5f, 1000, 30, 0f, 0, 0f, r);
            };
        }

        // Everything else (wearable gear sitting in pack) is NOT managed by InvenScorer
        return new InvenDef(id, cat, 5.0f, 100, 1, 0f, 0, 0f, 0, false, 0, 0, 0, 0, 0L, false);
    }

    private static InvenDef defFood(int id, int cat, float wt, int cost, int lvl, float heal, int nut, long caps) {
        return new InvenDef(id, cat, wt, cost, lvl, heal, nut, 0f, 0, false, 0, 0, 0, 0, caps, true);
    }

    private static InvenDef defSimple(int id, int cat, float wt, int cost, int lvl, float heal, int nut, float dmg, long caps) {
        return new InvenDef(id, cat, wt, cost, lvl, heal, nut, dmg, 0, false, 0, 0, 0, 0, caps, true);
    }

    private static InvenDef defStatPot(int id, int cost, int lvl, int statMask) {
        return new InvenDef(id, CAT_POTION, 0.4f, cost, lvl, 0f, 0, 0f, statMask, false, 0, 0, 0, 0,
                capBit(CAP_STAT_GAIN) | capBit(CAP_RESTORE_STATS), true);
    }

    private static InvenDef defBrawnPot(int id, int cost, int lvl, int statMask) {
        return new InvenDef(id, CAT_POTION, 0.4f, cost, lvl, 0f, 0, 0f, statMask, false, 0, 0, 0, 0,
                capBit(CAP_BRAWN_SWAP), true);
    }
}
