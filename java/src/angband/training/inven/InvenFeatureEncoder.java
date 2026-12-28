package angband.training.inven;

import angband.training.Snapshot;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog.EquipSummary;
import angband.training.inven.InvenCatalog.InvenDef;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenCatalog.QuiverSummary;
import angband.training.items.ItemCatalog;

import java.util.ArrayList;
import java.util.List;

import static angband.training.inven.InvenProps.*;

/**
 * Encodes {@link InvenItem}, the baseline {@link PackState} (pack slots + quiver + equipment
 * summary + castable spell capabilities + character context), and candidate-vs-pack marginal
 * interaction features into flat float/long arrays for {@link InvenScorer}.
 *
 * <p>Marginal symmetry rule: {@link PackState} always represents the character state <em>before</em>
 * adding +1 unit of the candidate item. To evaluate keeping the last unit of an item currently in
 * the pack, strip 1 unit via {@link PackState#withoutOneUnit(int)} first so keep-vs-drop and
 * buy/pickup-vs-ignore share the exact same feature space.
 */
public final class InvenFeatureEncoder {

    private InvenFeatureEncoder() {
    }

    public static final int MAX_PACK = InvenProps.MAX_PACK; // 23

    // Per-item feature layout:
    // 18 scalars + 14 category one-hot + 52 capability bits = 84
    // Index 0 is ALWAYS `present` (1.0 for real item, 0.0 for InvenItem.EMPTY).
    public static final int ITEM_DIM = 18 + NUM_CATS + NUM_CAPS; // 84

    // Baseline pack + quiver + equipment + spell aggregate features:
    // 6 slot/burden + 10 food/fuel/light + 14 heal/cure + 18 escape/buff/detect/id
    // + 14 mana/curse/ench/ranged/ammo/book + 16 equip res/flags + 24 spell caps = 102
    public static final int PACK_AGG_DIM = 6 + 10 + 14 + 18 + 14 + 16 + NUM_SPELL_CAPS; // 102

    // Candidate-vs-pack marginal interaction features:
    // 9 exact-count + 8 same-cap-count + 8 substitution + 6 heal-vs-MHP + 16 domain + 6 slot/burden = 53
    public static final int MARGINAL_DIM = 9 + 8 + 8 + 6 + 16 + 6; // 53

    // Character context continuous features:
    // 13 core stats (no current depth — town vs dungeon invariant!) + 5 stat headroom + 4 class/STR thresholds + 7 transient status bits = 29
    public static final int CHAR_DIM = 13 + 5 + 4 + NUM_STATUS_BITS; // 29

    public static final int RACE_VOCAB = 16;
    public static final int CLASS_VOCAB = 16;

    /** Vocabulary size for {@code itemId + 1} embeddings (0 = EMPTY/unrecognized, 1..N = catalog items). */
    public static int itemIdVocab() {
        return ItemCatalog.get().size() + 2;
    }

    // Cached GearProps indices
    private static final int E_FIRE = GearProps.elemIndex("FIRE");
    private static final int E_COLD = GearProps.elemIndex("COLD");
    private static final int E_POIS = GearProps.elemIndex("POIS");
    private static final int F_SLOW_DIGEST = GearProps.flagIndex("SLOW_DIGEST");
    private static final int F_REGEN = GearProps.flagIndex("REGEN");
    private static final int F_TELEPATHY = GearProps.flagIndex("TELEPATHY");
    private static final int F_SEE_INVIS = GearProps.flagIndex("SEE_INVIS");
    private static final int F_FREE_ACT = GearProps.flagIndex("FREE_ACT");
    private static final int F_HOLD_LIFE = GearProps.flagIndex("HOLD_LIFE");
    private static final int F_PROT_FEAR = GearProps.flagIndex("PROT_FEAR");
    private static final int F_PROT_BLIND = GearProps.flagIndex("PROT_BLIND");
    private static final int F_PROT_CONF = GearProps.flagIndex("PROT_CONF");
    private static final int F_PROT_STUN = GearProps.flagIndex("PROT_STUN");

    /**
     * Immutable baseline inventory/character state BEFORE adding +1 unit of a candidate item.
     * Supports exact symmetry via {@link #withoutOneUnit(int)} and {@link #withoutPackUnits(int, int)}.
     */
    public static final class PackState {
        public final CharContext ctx;
        public final EquipSummary equip;
        public final List<InvenItem> packItems;
        public final int quiverArrows;
        public final int quiverBolts;
        public final int quiverShots;
        public final int quiverSlotsUsed;
        public final long spellCapMask;
        public final int statusMask;

        public PackState(CharContext ctx, EquipSummary equip, List<InvenItem> packItems,
                int quiverArrows, int quiverBolts, int quiverShots, int quiverSlotsUsed,
                long spellCapMask, int statusMask) {
            this.ctx = ctx;
            this.equip = equip;
            this.packItems = packItems;
            this.quiverArrows = Math.max(0, quiverArrows);
            this.quiverBolts = Math.max(0, quiverBolts);
            this.quiverShots = Math.max(0, quiverShots);
            this.quiverSlotsUsed = Math.max(0, quiverSlotsUsed);
            this.spellCapMask = spellCapMask;
            this.statusMask = statusMask;
        }

        public int freePackSlots() {
            return Math.max(0, MAX_PACK - packItems.size());
        }

        /** Builds a {@link PackState} directly from a {@link Snapshot}. */
        public static PackState fromSnapshot(Snapshot s) {
            CharContext ctx = GearCatalog.parseCharContext(s);
            GearItem[] eq = GearCatalog.get().parseEquipment(s);
            return fromSnapshot(s, ctx, eq);
        }

        /** Builds a {@link PackState} from a {@link Snapshot} using pre-parsed context/equipment (e.g. cached sidebar stats). */
        public static PackState fromSnapshot(Snapshot s, CharContext ctx, GearItem[] equip12) {
            InvenCatalog ic = InvenCatalog.get();
            List<InvenItem> pack = ic.parsePack(s);
            QuiverSummary q = ic.parseQuiver(s);
            EquipSummary eqSum = InvenCatalog.summarizeEquip(equip12, ctx);
            long spellMask = InvenCatalog.parseSpellCapMask(s);
            int stMask = InvenCatalog.parseStatusMask(s);
            return new PackState(ctx, eqSum, pack, q.arrows(), q.bolts(), q.shots(), q.slotsUsed(),
                    spellMask, stMask);
        }

        /**
         * Returns a new {@link PackState} with {@code qty} units removed from {@code packItems.get(slotIdx)}
         * (freeing the slot if {@code qty >= stackCount}) and subtracting the removed weight from
         * {@code ctx.burdenLb()}.
         */
        public PackState withoutPackUnits(int slotIdx, int qty) {
            if (slotIdx < 0 || slotIdx >= packItems.size() || qty <= 0) return this;
            InvenItem orig = packItems.get(slotIdx);
            int removed = Math.min(orig.stackCount, qty);
            List<InvenItem> next = new ArrayList<>(packItems.size());
            for (int i = 0; i < packItems.size(); i++) {
                if (i != slotIdx) {
                    next.add(packItems.get(i));
                } else if (orig.stackCount > removed) {
                    next.add(orig.withCount(orig.stackCount - removed));
                }
            }
            float subWeight = removed * orig.unitWeightLb;
            CharContext nextCtx = withBurden(ctx, Math.max(0f, ctx.burdenLb() - subWeight));
            return new PackState(nextCtx, equip, next, quiverArrows, quiverBolts, quiverShots,
                    quiverSlotsUsed, spellCapMask, statusMask);
        }

        /** Symmetry helper: strips exactly 1 unit from {@code packItems.get(slotIdx)}. */
        public PackState withoutOneUnit(int slotIdx) {
            return withoutPackUnits(slotIdx, 1);
        }

        /** Strips {@code qty} ammo units from the quiver and subtracts their weight from {@code ctx.burdenLb()}. */
        public PackState withoutQuiverUnits(int ammoType, int qty, float unitWeightLb, boolean emptiesStack) {
            if (qty <= 0) return this;
            int a = quiverArrows, b = quiverBolts, sh = quiverShots;
            int actual = qty;
            if (ammoType == CombatCalc.AMMO_ARROW) {
                actual = Math.min(a, qty);
                a -= actual;
            } else if (ammoType == CombatCalc.AMMO_BOLT) {
                actual = Math.min(b, qty);
                b -= actual;
            } else if (ammoType == CombatCalc.AMMO_SHOT) {
                actual = Math.min(sh, qty);
                sh -= actual;
            }
            int nextSlots = emptiesStack ? Math.max(0, quiverSlotsUsed - 1) : quiverSlotsUsed;
            CharContext nextCtx = withBurden(ctx, Math.max(0f, ctx.burdenLb() - actual * unitWeightLb));
            return new PackState(nextCtx, equip, packItems, a, b, sh, nextSlots, spellCapMask, statusMask);
        }

        /** Strips 1 unit of the first matching {@code itemId} in pack (or quiver if ammo). */
        public PackState withoutOneOfItem(InvenItem target) {
            if (target == null || !target.present) return this;
            for (int i = 0; i < packItems.size(); i++) {
                if (packItems.get(i).itemId == target.itemId) {
                    return withoutOneUnit(i);
                }
            }
            if (target.def.ammoType() != 0) {
                int have = ammoCount(target.def.ammoType());
                if (have > 0) {
                    return withoutQuiverUnits(target.def.ammoType(), 1, target.unitWeightLb, have == 1);
                }
            }
            return this;
        }

        public int ammoCount(int ammoType) {
            if (ammoType == CombatCalc.AMMO_ARROW) return quiverArrows;
            if (ammoType == CombatCalc.AMMO_BOLT) return quiverBolts;
            if (ammoType == CombatCalc.AMMO_SHOT) return quiverShots;
            return 0;
        }
    }

    /** Reusable scratch summary computed by {@link #encodePackAgg} and consumed by {@link #encodeMarginal}. */
    public static final class PackSummary {
        public PackState state;
        public final int[] exactCounts = new int[ItemCatalog.get().size()];
        public final boolean[] inPackKind = new boolean[ItemCatalog.get().size()];
        public final int[] ownBookCopies = new int[MAX_CLASS_BOOKS];

        public int foodHi, foodLo, foodTotal;
        public int matchingFuel;
        public boolean hasPermLightOrNecro;
        public int clwCount, cswCount, ccwCount, healPotCount, rodHealCount, staffHealChg, fullHealCount;
        public int bigHealCount; // !Healing + 3*rodHeal + staffHealChg + spellHealBig
        public int healsPct15, healsPct35, healsPct60;
        public int rodCuringCount, staffCuringChg;
        public int curePoisonCov, cureConfCov, cureBlindCov, cureFearCov;
        public int phaseCov, teleportCov, teleLevelCov, teleOtherCov, banishCov, massBanishCov;
        public int recallCov;
        public boolean hasRodRecall;
        public int speedCov, heroCount, pfeCov, glyphCov;
        public int detectMapCov, lightAreaCov, detectInvisCov, detectMonCov, detectObjCov;
        public int idCov, unIdCount;
        public int restoreManaCount, removeCurseCount, restoreLifeCount;
        public int attackDevChg, digCov;
        public int matchingAmmo, unmatchedAmmo;
        public int usedSlots, freeSlots;
        public int baseStrInd;
        public int baseWeightTenths, baseWgtLimitTenths, baseSpeedPen;
        public float baseBurdenRatio;
    }

    /**
     * Writes {@link #ITEM_DIM} floats for one {@link InvenItem} into {@code out[off..off+ITEM_DIM)}.
     *
     * @param asUnit {@code true} when encoding a +1 marginal candidate (forces unit stack count = 1
     *               for symmetry between store piles, floor piles, and pack stacks); {@code false}
     *               when encoding a pack slot in context.
     */
    public static void encodeItem(InvenItem it, boolean asUnit, float[] out, int off) {
        if (it == null || !it.present) {
            return; // out[off] == 0.0 -> EMPTY structural zero anchor!
        }
        InvenDef d = it.def;
        int cnt = asUnit ? 1 : Math.max(1, it.stackCount);
        int chg = it.charges;
        if (asUnit && chg >= 0 && it.stackCount > 1) {
            chg = Math.max(0, chg / it.stackCount);
        }
        int p = off;
        out[p++] = 1f; // present (structural zero-anchor mask)
        out[p++] = (float) (Math.log1p(cnt) / 4.0);
        out[p++] = chg >= 0 ? 1f : 0f;
        out[p++] = chg == 0 ? 1f : 0f;
        out[p++] = chg > 0 ? (float) (Math.log1p(chg) / 3.0) : 0f;
        out[p++] = it.chargingCount > 0 ? 1f : 0f;
        out[p++] = Math.min(it.unitWeightLb / 10f, 3f);
        out[p++] = (float) (Math.log1p(Math.max(0, d.baseCost())) / 11.0);
        out[p++] = d.baseLevel() / 60f;
        out[p++] = (float) (Math.log1p(Math.max(0f, d.healHp())) / 9.0);
        out[p++] = d.nutrition() / 75f;
        out[p++] = Math.min(d.attackDmg() / 200f, 2f);
        out[p++] = Math.min(it.fuelTurns / 5000f, 3f);
        boolean isAmmo = isAmmoCategory(d.category());
        out[p++] = isAmmo ? (it.dd * (it.ds + 1f) * 0.5f) / 15f : 0f;
        out[p++] = isAmmo ? clamp((it.toHit + it.toDam) / 20f, -2f, 2f) : 0f;
        out[p++] = it.egoAmmo ? 1f : 0f;
        out[p++] = it.unknown ? 1f : 0f;
        out[p++] = it.cursed ? 1f : 0f;

        if (d.category() >= 0 && d.category() < NUM_CATS) {
            out[p + d.category()] = 1f;
        }
        p += NUM_CATS;

        long caps = d.capFlags();
        for (int c = 0; c < NUM_CAPS; c++) {
            out[p++] = ((caps >>> c) & 1L) != 0L ? 1f : 0f;
        }
    }

    /** Encodes an item's embedding ID ({@code 0} for EMPTY/unrecognized, {@code itemId + 1} for known items). */
    public static long encodeItemId(InvenItem it) {
        if (it == null || !it.present || it.itemId < 0) return 0L;
        return it.itemId + 1L;
    }

    /** Encodes all up to {@link #MAX_PACK} pack slots into {@code slotFeats} and {@code slotIds}. */
    public static void encodePackSlots(PackState ps, float[] slotFeats, int featOff, long[] slotIds, int idOff) {
        int m = Math.min(ps.packItems.size(), MAX_PACK);
        for (int j = 0; j < m; j++) {
            InvenItem it = ps.packItems.get(j);
            encodeItem(it, false, slotFeats, featOff + j * ITEM_DIM);
            slotIds[idOff + j] = encodeItemId(it);
        }
    }

    /**
     * Computes baseline pack + quiver + equipment + spell aggregate features, writes
     * {@link #PACK_AGG_DIM} floats into {@code out[off..off+PACK_AGG_DIM)}, and populates
     * {@code sum} for {@link #encodeMarginal}.
     */
    public static void encodePackAgg(PackState ps, float[] out, int off, PackSummary sum) {
        InvenCatalog ic = InvenCatalog.get();
        ItemCatalog itemCat = ItemCatalog.get();
        CharContext ctx = ps.ctx;
        EquipSummary eq = ps.equip;
        long sp = ps.spellCapMask;

        // Reset reusable summary
        sum.state = ps;
        java.util.Arrays.fill(sum.exactCounts, 0);
        java.util.Arrays.fill(sum.inPackKind, false);
        java.util.Arrays.fill(sum.ownBookCopies, 0);
        sum.foodHi = sum.foodLo = sum.foodTotal = 0;
        sum.matchingFuel = 0;
        sum.clwCount = sum.cswCount = sum.ccwCount = sum.healPotCount = 0;
        sum.rodHealCount = sum.staffHealChg = sum.fullHealCount = sum.bigHealCount = 0;
        sum.healsPct15 = sum.healsPct35 = sum.healsPct60 = 0;
        sum.rodCuringCount = sum.staffCuringChg = 0;
        sum.curePoisonCov = sum.cureConfCov = sum.cureBlindCov = sum.cureFearCov = 0;
        sum.phaseCov = sum.teleportCov = sum.teleLevelCov = sum.teleOtherCov = 0;
        sum.banishCov = sum.massBanishCov = sum.recallCov = 0;
        sum.hasRodRecall = false;
        sum.speedCov = sum.heroCount = sum.pfeCov = sum.glyphCov = 0;
        sum.detectMapCov = sum.lightAreaCov = sum.detectInvisCov = sum.detectMonCov = sum.detectObjCov = 0;
        sum.idCov = sum.unIdCount = 0;
        sum.restoreManaCount = sum.removeCurseCount = sum.restoreLifeCount = 0;
        sum.attackDevChg = sum.digCov = 0;
        sum.matchingAmmo = sum.unmatchedAmmo = 0;

        boolean isNecro = ctx.cls() == CombatCalc.CLASS_NECROMANCER;
        sum.hasPermLightOrNecro = eq.lightKind() == LIGHT_PERM || isNecro;
        if (eq.hasEquipFlag(EQF_UNID_EQUIP)) sum.unIdCount++;

        int mhp = Math.max(15, ctx.mhp());
        int packArrows = 0, packBolts = 0, packShots = 0;
        float packWeightSum = 0f;

        for (InvenItem it : ps.packItems) {
            if (it == null || !it.present) continue;
            int cnt = Math.max(1, it.stackCount);
            packWeightSum += cnt * it.unitWeightLb;
            if (it.unknown) sum.unIdCount++;
            if (it.itemId >= 0 && it.itemId < sum.exactCounts.length) {
                sum.exactCounts[it.itemId] += cnt;
                sum.inPackKind[it.itemId] = true;
            }

            InvenDef d = it.def;
            long caps = d.capFlags();
            int effectiveUses = (d.category() == CAT_WAND || d.category() == CAT_STAFF)
                    ? (it.charges >= 0 ? it.charges : cnt * 4)
                    : cnt;

            // Food
            if (!d.isHarmful()) {
                if (hasCap(caps, CAP_FOOD_HI)) sum.foodHi += cnt;
                else if (hasCap(caps, CAP_FOOD_LO)) sum.foodLo += cnt;
            }

            // Fuel matching equipped light source
            if (hasCap(caps, CAP_FUEL_TORCH) && !it.egoLight && eq.lightKind() == LIGHT_TORCH) {
                sum.matchingFuel += cnt;
            } else if (hasCap(caps, CAP_FUEL_OIL) && eq.lightKind() == LIGHT_LANTERN) {
                sum.matchingFuel += cnt;
            }

            // Healing tiers
            if (it.itemId == ic.idClw || d.itemId() == itemCat.id("staff:Cure Light Wounds")) {
                sum.clwCount += effectiveUses;
            } else if (it.itemId == ic.idCsw) {
                sum.cswCount += cnt;
            } else if (it.itemId == ic.idCcw) {
                sum.ccwCount += cnt;
            } else if (it.itemId == ic.idHealing) {
                sum.healPotCount += cnt;
            } else if (it.itemId == ic.idRodHealing) {
                sum.rodHealCount += cnt;
            } else if (it.itemId == ic.idStaffHealing) {
                sum.staffHealChg += effectiveUses;
            } else if (it.itemId == ic.idStarHealing || it.itemId == ic.idLife) {
                sum.fullHealCount += cnt;
            }
            if (d.isHeal() && !d.isHarmful()) {
                float effHp = effectiveHealHp(it.itemId, d, mhp, ic);
                float ratio = effHp / mhp;
                int units = it.itemId == ic.idRodHealing ? cnt * 3 : effectiveUses;
                if (ratio >= 0.15f) sum.healsPct15 += units;
                if (ratio >= 0.35f) sum.healsPct35 += units;
                if (ratio >= 0.60f) sum.healsPct60 += units;
            }

            // Cures
            if (it.itemId == ic.idRodCuring) {
                sum.rodCuringCount += cnt;
                sum.curePoisonCov += cnt * 4;
                sum.cureConfCov += cnt * 4;
                sum.cureBlindCov += cnt * 4;
            } else if (it.itemId == ic.idStaffCuring) {
                sum.staffCuringChg += effectiveUses;
                sum.curePoisonCov += effectiveUses;
                sum.cureConfCov += effectiveUses;
                sum.cureBlindCov += effectiveUses;
            } else if (!d.isHarmful()) {
                if (hasCap(caps, CAP_CURE_POISON)) sum.curePoisonCov += effectiveUses;
                if (hasCap(caps, CAP_CURE_CONF)) sum.cureConfCov += effectiveUses;
                if (hasCap(caps, CAP_CURE_BLIND)) sum.cureBlindCov += effectiveUses;
                if (hasCap(caps, CAP_CURE_FEAR)) sum.cureFearCov += effectiveUses;
            }

            // Escapes & recall
            if (hasCap(caps, CAP_PHASE_DOOR)) sum.phaseCov += cnt;
            if (hasCap(caps, CAP_TELEPORT)) sum.teleportCov += effectiveUses;
            if (hasCap(caps, CAP_TELEPORT_LEVEL)) sum.teleLevelCov += cnt;
            if (hasCap(caps, CAP_TELEPORT_OTHER)) {
                sum.teleOtherCov += (d.category() == CAT_ROD ? cnt * 10 : effectiveUses);
            }
            if (hasCap(caps, CAP_BANISH)) sum.banishCov += effectiveUses;
            if (hasCap(caps, CAP_MASS_BANISH)) sum.massBanishCov += cnt;
            if (hasCap(caps, CAP_RECALL)) {
                if (it.itemId == ic.idRodRecall) {
                    sum.hasRodRecall = true;
                    sum.recallCov += cnt * 10;
                } else {
                    sum.recallCov += cnt;
                }
            }

            // Speed & buffs
            if (hasCap(caps, CAP_SPEED)) {
                sum.speedCov += (d.category() == CAT_ROD ? cnt * 10 : effectiveUses);
            }
            if (hasCap(caps, CAP_HERO_BERSERK)) sum.heroCount += cnt;
            if (hasCap(caps, CAP_PROT_EVIL)) sum.pfeCov += effectiveUses;
            if (hasCap(caps, CAP_GLYPH)) sum.glyphCov += cnt;

            // Detection & mapping
            if (hasCap(caps, CAP_MAGIC_MAPPING)) sum.detectMapCov += (d.category() == CAT_ROD ? cnt * 10 : effectiveUses);
            if (hasCap(caps, CAP_LIGHT_AREA)) sum.lightAreaCov += (d.category() == CAT_ROD ? cnt * 10 : effectiveUses);
            if (hasCap(caps, CAP_DETECT_INVIS)) sum.detectInvisCov += (d.category() == CAT_ROD ? cnt * 10 : effectiveUses);
            if (hasCap(caps, CAP_DETECT_MONSTER)) sum.detectMonCov += (d.category() == CAT_ROD ? cnt * 10 : effectiveUses);
            if (hasCap(caps, CAP_DETECT_OBJECT)) sum.detectObjCov += (d.category() == CAT_ROD ? cnt * 10 : effectiveUses);

            // Utility
            if (hasCap(caps, CAP_IDENTIFY)) sum.idCov += cnt;
            if (hasCap(caps, CAP_RESTORE_MANA) && !d.isHarmful()) sum.restoreManaCount += effectiveUses;
            if (hasCap(caps, CAP_REMOVE_CURSE) || hasCap(caps, CAP_STAR_REMOVE_CURSE)) {
                sum.removeCurseCount += effectiveUses;
            }
            if (hasCap(caps, CAP_RESTORE_LIFE)) sum.restoreLifeCount += (d.category() == CAT_ROD ? cnt * 10 : cnt);
            if (hasCap(caps, CAP_ATTACK_DEVICE)) sum.attackDevChg += (d.category() == CAT_ROD ? cnt * 8 : effectiveUses);
            if (hasCap(caps, CAP_DIG_TUNNEL)) sum.digCov += effectiveUses;

            // Ammo in pack
            if (d.ammoType() == CombatCalc.AMMO_ARROW) packArrows += cnt;
            else if (d.ammoType() == CombatCalc.AMMO_BOLT) packBolts += cnt;
            else if (d.ammoType() == CombatCalc.AMMO_SHOT) packShots += cnt;
        }

        // Spell & equipment contributions to functional coverage
        if (hasSpellCap(sp, SP_REMOVE_HUNGER)) sum.foodHi += 20;
        sum.foodTotal = sum.foodHi + sum.foodLo;
        if (sum.hasPermLightOrNecro) sum.matchingFuel += 20;

        sum.bigHealCount = sum.healPotCount + sum.rodHealCount * 3 + sum.staffHealChg
                + (hasSpellCap(sp, SP_HEAL_BIG) ? 20 : 0);
        if (hasSpellCap(sp, SP_HEAL_BIG)) {
            sum.healsPct15 += 20;
            sum.healsPct35 += 20;
            sum.healsPct60 += 20;
        }

        if (eq.hasRes(E_POIS) || hasSpellCap(sp, SP_CURE_POISON)) sum.curePoisonCov += 20;
        if (eq.hasFlag(F_PROT_CONF)) sum.cureConfCov += 20;
        if (eq.hasFlag(F_PROT_BLIND)) sum.cureBlindCov += 20;
        if (eq.hasFlag(F_PROT_FEAR)) sum.cureFearCov += 20;

        if (hasSpellCap(sp, SP_PHASE_DOOR)) sum.phaseCov += 20;
        if (hasSpellCap(sp, SP_TELEPORT)) sum.teleportCov += 20;
        if (hasSpellCap(sp, SP_TELEPORT_LEVEL)) sum.teleLevelCov += 20;
        if (hasSpellCap(sp, SP_TELEPORT_OTHER)) sum.teleOtherCov += 20;
        if (hasSpellCap(sp, SP_BANISH)) sum.banishCov += 20;
        if (hasSpellCap(sp, SP_RECALL)) sum.recallCov += 20;
        if (hasSpellCap(sp, SP_HASTE)) sum.speedCov += 20;
        if (hasSpellCap(sp, SP_PFE)) sum.pfeCov += 20;
        if (hasSpellCap(sp, SP_GLYPH)) sum.glyphCov += 20;
        if (hasSpellCap(sp, SP_MAPPING)) sum.detectMapCov += 20;
        if (hasSpellCap(sp, SP_LIGHT) || isNecro) sum.lightAreaCov += 20;
        if (eq.hasFlag(F_SEE_INVIS) || hasSpellCap(sp, SP_SEE_INVIS)) sum.detectInvisCov += 20;
        if (eq.hasFlag(F_TELEPATHY) || hasSpellCap(sp, SP_DETECT_MON)) sum.detectMonCov += 20;
        if (hasSpellCap(sp, SP_IDENTIFY)) sum.idCov += 20;
        if (hasSpellCap(sp, SP_REMOVE_CURSE)) sum.removeCurseCount += 20;
        if (hasSpellCap(sp, SP_STONE_TO_MUD) || eq.hasEquipFlag(EQF_WIELDING_DIGGER)) sum.digCov += 5;

        // Ammo (pack + quiver) matched vs unmatched against equipped bow
        int totArrows = ps.quiverArrows + packArrows;
        int totBolts = ps.quiverBolts + packBolts;
        int totShots = ps.quiverShots + packShots;
        int bowAmmo = eq.bowAmmoBit();
        if (bowAmmo == CombatCalc.AMMO_ARROW) {
            sum.matchingAmmo = totArrows;
            sum.unmatchedAmmo = totBolts + totShots;
        } else if (bowAmmo == CombatCalc.AMMO_BOLT) {
            sum.matchingAmmo = totBolts;
            sum.unmatchedAmmo = totArrows + totShots;
        } else if (bowAmmo == CombatCalc.AMMO_SHOT) {
            sum.matchingAmmo = totShots;
            sum.unmatchedAmmo = totArrows + totBolts;
        } else {
            sum.matchingAmmo = 0;
            sum.unmatchedAmmo = totArrows + totBolts + totShots;
        }

        // Own class book copies
        int totalOwnBooks = 0, distinctOwnBooks = 0;
        for (int b = 0; b < MAX_CLASS_BOOKS; b++) {
            int bid = itemCat.classBook(ctx.cls(), b);
            if (bid >= 0 && bid < sum.exactCounts.length) {
                int c = sum.exactCounts[bid];
                sum.ownBookCopies[b] = c;
                totalOwnBooks += c;
                if (c > 0) distinctOwnBooks++;
            }
        }

        // Slot & burden stats
        sum.usedSlots = Math.min(MAX_PACK, ps.packItems.size());
        sum.freeSlots = ps.freePackSlots();
        sum.baseStrInd = CombatCalc.statIndex(CombatCalc.baseStat(ctx, CombatCalc.STAT_STR));
        float baseBurdenLb = Math.max(ctx.burdenLb(), packWeightSum);
        sum.baseWeightTenths = Math.max(0, Math.round(baseBurdenLb * 10f));
        sum.baseWgtLimitTenths = CombatCalc.weightLimitTenths(sum.baseStrInd);
        sum.baseSpeedPen = CombatCalc.burdenSpeedPenalty(sum.baseWeightTenths, sum.baseStrInd);
        sum.baseBurdenRatio = clamp((float) sum.baseWeightTenths / Math.max(1, sum.baseWgtLimitTenths), 0f, 2.5f);

        // Write PACK_AGG_DIM floats
        int p = off;
        // 6 slot/burden
        out[p++] = sum.usedSlots / (float) MAX_PACK;
        out[p++] = sum.freeSlots / (float) MAX_PACK;
        out[p++] = sum.freeSlots == 0 ? 1f : 0f;
        out[p++] = sum.freeSlots <= 2 ? 1f : 0f;
        out[p++] = sum.baseBurdenRatio;
        out[p++] = clamp(sum.baseSpeedPen / 10f, 0f, 2f);

        // 10 food/fuel/light
        out[p++] = logNorm(sum.foodHi, 3f);
        out[p++] = logNorm(sum.foodLo, 3f);
        out[p++] = logNorm(sum.foodTotal, 3f);
        out[p++] = sum.foodTotal >= 7 ? 1f : 0f;
        out[p++] = sum.foodTotal >= 10 ? 1f : 0f;
        out[p++] = logNorm(sum.matchingFuel, 3f);
        out[p++] = sum.matchingFuel >= 6 ? 1f : 0f;
        out[p++] = sum.matchingFuel >= 10 ? 1f : 0f;
        out[p++] = sum.hasPermLightOrNecro ? 1f : 0f;
        out[p++] = eq.lightKind() == LIGHT_LANTERN ? 1f : 0f;

        // 14 heal/cure
        out[p++] = logNorm(sum.clwCount, 3f);
        out[p++] = logNorm(sum.cswCount, 3f);
        out[p++] = logNorm(sum.ccwCount, 3f);
        out[p++] = logNorm(sum.bigHealCount, 3f);
        out[p++] = logNorm(sum.fullHealCount, 3f);
        out[p++] = logNorm(sum.rodHealCount, 2f);
        out[p++] = logNorm(sum.healsPct15, 3f);
        out[p++] = logNorm(sum.healsPct35, 3f);
        out[p++] = logNorm(sum.healsPct60, 3f);
        out[p++] = logNorm(sum.rodCuringCount, 2f);
        out[p++] = logNorm(sum.staffCuringChg, 3f);
        out[p++] = logNorm(sum.curePoisonCov, 3f);
        out[p++] = logNorm(sum.cureConfCov, 3f);
        out[p++] = logNorm(sum.cureBlindCov, 3f);

        // 18 escape/buff/detect/id
        out[p++] = logNorm(sum.phaseCov, 3f);
        out[p++] = logNorm(sum.teleportCov, 3f);
        out[p++] = logNorm(sum.teleLevelCov, 3f);
        out[p++] = logNorm(sum.teleOtherCov, 3f);
        out[p++] = logNorm(sum.banishCov, 3f);
        out[p++] = logNorm(sum.massBanishCov, 3f);
        out[p++] = logNorm(sum.recallCov, 3f);
        out[p++] = sum.hasRodRecall ? 1f : 0f;
        out[p++] = logNorm(sum.speedCov, 3f);
        out[p++] = logNorm(sum.heroCount, 3f);
        out[p++] = logNorm(sum.pfeCov, 3f);
        out[p++] = logNorm(sum.glyphCov, 3f);
        out[p++] = logNorm(sum.detectMapCov, 3f);
        out[p++] = logNorm(sum.lightAreaCov, 3f);
        out[p++] = logNorm(sum.detectInvisCov, 3f);
        out[p++] = logNorm(sum.detectMonCov, 3f);
        out[p++] = logNorm(sum.idCov, 3f);
        out[p++] = logNorm(sum.unIdCount, 3f);

        // 14 mana/curse/ench/ranged/ammo/book
        out[p++] = logNorm(sum.restoreManaCount, 3f);
        out[p++] = logNorm(sum.removeCurseCount, 3f);
        out[p++] = eq.hasEquipFlag(EQF_CURSED_EQUIP) ? 1f : 0f;
        out[p++] = eq.hasEquipFlag(EQF_NEED_ENCH_TOH) ? 1f : 0f;
        out[p++] = eq.hasEquipFlag(EQF_NEED_ENCH_TOD) ? 1f : 0f;
        out[p++] = eq.hasEquipFlag(EQF_NEED_ENCH_TOA) ? 1f : 0f;
        out[p++] = logNorm(sum.attackDevChg, 4f);
        out[p++] = logNorm(sum.digCov, 2f);
        out[p++] = logNorm(sum.matchingAmmo, 5f);
        out[p++] = logNorm(sum.unmatchedAmmo, 5f);
        out[p++] = Math.min(ps.quiverSlotsUsed / 6f, 2f);
        out[p++] = bowAmmo != 0 ? 1f : 0f;
        out[p++] = logNorm(totalOwnBooks, 3f);
        out[p++] = distinctOwnBooks / (float) MAX_CLASS_BOOKS;

        // 16 equip res/flags
        out[p++] = eq.hasRes(E_FIRE) ? 1f : 0f;
        out[p++] = eq.hasRes(E_COLD) ? 1f : 0f;
        out[p++] = eq.hasRes(E_POIS) ? 1f : 0f;
        out[p++] = eq.hasImm(E_FIRE) ? 1f : 0f;
        out[p++] = eq.hasImm(E_COLD) ? 1f : 0f;
        out[p++] = eq.hasImm(E_POIS) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_SLOW_DIGEST) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_REGEN) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_TELEPATHY) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_SEE_INVIS) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_FREE_ACT) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_HOLD_LIFE) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_PROT_FEAR) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_PROT_BLIND) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_PROT_CONF) ? 1f : 0f;
        out[p++] = eq.hasFlag(F_PROT_STUN) ? 1f : 0f;

        // 24 spell capability bits
        for (int b = 0; b < NUM_SPELL_CAPS; b++) {
            out[p++] = hasSpellCap(sp, b) ? 1f : 0f;
        }
    }

    /**
     * Writes {@link #MARGINAL_DIM} candidate-vs-pack marginal interaction features for adding +1
     * unit of {@code cand} on top of {@code sum}. Writes zeros when {@code cand} is EMPTY.
     */
    public static void encodeMarginal(InvenItem cand, PackSummary sum, float[] out, int off) {
        if (cand == null || !cand.present) return;

        InvenCatalog ic = InvenCatalog.get();
        ItemCatalog itemCat = ItemCatalog.get();
        PackState ps = sum.state;
        CharContext ctx = ps.ctx;
        EquipSummary eq = ps.equip;
        InvenDef d = cand.def;
        long caps = d.capFlags();
        long sp = ps.spellCapMask;
        int cls = ctx.cls();
        int mhp = Math.max(15, ctx.mhp());
        boolean isWarriorOrRanger = cls == CombatCalc.CLASS_WARRIOR || cls == CombatCalc.CLASS_RANGER;
        float str = CombatCalc.baseStat(ctx, CombatCalc.STAT_STR);

        int exactCount = (cand.itemId >= 0 && cand.itemId < sum.exactCounts.length) ? sum.exactCounts[cand.itemId] : 0;
        if (d.ammoType() != 0) {
            // For ammo, include quiver count in exactCount if the same ammo type is carried in quiver
            exactCount += ps.ammoCount(d.ammoType());
        }

        // Compute functional capability bucket pre-count (sameCapCount) and strictly-stronger substitute count (subsumedBy)
        int sameCapCount = exactCount;
        int subsumedBy = 0;
        int strongerHealCount = 0;

        boolean fuelMatchesEquip = false;
        boolean fuelUseless = false;
        boolean ammoMatchesBow = false;
        boolean ammoMismatchesBow = false;
        float ammoTargetRatio = 0f;
        boolean isOwnBook = false;
        boolean isWrongBook = false;

        if (d.isHarmful() || cand.cursed) {
            subsumedBy = 20;
            sameCapCount = 20;
        } else if (d.category() == CAT_BOOK) {
            isOwnBook = cand.itemId >= 0 && itemCat.isClassBook(cls, cand.itemId);
            isWrongBook = !isOwnBook;
            if (isWrongBook) {
                subsumedBy = 20;
                sameCapCount = 20;
            } else {
                sameCapCount = exactCount;
                subsumedBy = exactCount >= 2 ? 20 : 0;
            }
        } else if (d.ammoType() != 0) {
            ammoMatchesBow = eq.bowAmmoBit() != 0 && eq.bowAmmoBit() == d.ammoType();
            ammoMismatchesBow = !ammoMatchesBow;
            if (ammoMismatchesBow) {
                subsumedBy = 20;
                sameCapCount = 20;
            } else {
                sameCapCount = sum.matchingAmmo;
                float target = isWarriorOrRanger ? (str >= 15f ? 80f : 40f) : (str >= 15f ? 50f : 20f);
                ammoTargetRatio = clamp(sum.matchingAmmo / target, 0f, 3f);
            }
        } else if (hasCap(caps, CAP_FUEL_TORCH)) {
            fuelMatchesEquip = !sum.hasPermLightOrNecro && eq.lightKind() == LIGHT_TORCH && !cand.egoLight;
            fuelUseless = !fuelMatchesEquip;
            sameCapCount = sum.matchingFuel;
            subsumedBy = fuelUseless ? 20 : 0;
        } else if (hasCap(caps, CAP_FUEL_OIL)) {
            fuelMatchesEquip = !sum.hasPermLightOrNecro && eq.lightKind() == LIGHT_LANTERN;
            boolean earlyThrowFuel = ctx.clvl() < 15 && !sum.hasPermLightOrNecro && eq.lightKind() == LIGHT_TORCH;
            fuelUseless = !fuelMatchesEquip && !earlyThrowFuel;
            sameCapCount = sum.matchingFuel;
            subsumedBy = fuelUseless ? 20 : 0;
        } else if (cand.itemId == ic.idClw || cand.itemId == itemCat.id("staff:Cure Light Wounds")) {
            strongerHealCount = sum.cswCount + sum.ccwCount + sum.bigHealCount + sum.fullHealCount;
            subsumedBy = strongerHealCount + (hasSpellCap(sp, SP_HEAL_LIGHT) ? 10 : 0);
            sameCapCount = sum.clwCount + strongerHealCount;
        } else if (cand.itemId == ic.idCsw) {
            strongerHealCount = sum.ccwCount + sum.bigHealCount + sum.fullHealCount;
            subsumedBy = strongerHealCount;
            sameCapCount = sum.cswCount + strongerHealCount;
        } else if (cand.itemId == ic.idCcw) {
            strongerHealCount = sum.bigHealCount + sum.fullHealCount;
            subsumedBy = (hasSpellCap(sp, SP_HEAL_BIG) ? 15 : 0) + (sum.fullHealCount >= 10 ? 10 : 0);
            sameCapCount = sum.ccwCount + sum.rodCuringCount * 3;
        } else if (cand.itemId == ic.idHealing || cand.itemId == ic.idStaffHealing) {
            strongerHealCount = sum.fullHealCount;
            subsumedBy = hasSpellCap(sp, SP_HEAL_BIG) ? 15 : 0;
            sameCapCount = sum.bigHealCount;
        } else if (cand.itemId == ic.idRodHealing) {
            strongerHealCount = sum.fullHealCount;
            subsumedBy = hasSpellCap(sp, SP_HEAL_BIG) ? 10 : 0;
            sameCapCount = sum.rodHealCount;
        } else if (cand.itemId == ic.idStarHealing || cand.itemId == ic.idLife) {
            strongerHealCount = 0;
            subsumedBy = 0;
            sameCapCount = sum.fullHealCount;
        } else if (cand.itemId == ic.idNeutralizePoison) {
            // Single-purpose poison cure: strictly subsumed by rPois, Cure Poison/Herbal Curing spell,
            // Rod/Staff of Curing, CCW, !Healing, *Healing*, !Life!
            subsumedBy = (eq.hasRes(E_POIS) ? 20 : 0)
                    + (hasSpellCap(sp, SP_CURE_POISON) ? 20 : 0)
                    + sum.rodCuringCount * 4 + sum.staffCuringChg
                    + sum.ccwCount + sum.healPotCount + sum.fullHealCount;
            sameCapCount = sum.curePoisonCov;
        } else if (cand.itemId == ic.idRodCuring || cand.itemId == ic.idStaffCuring) {
            int covCount = (eq.hasRes(E_POIS) ? 1 : 0) + (eq.hasFlag(F_PROT_BLIND) ? 1 : 0)
                    + (eq.hasFlag(F_PROT_CONF) ? 1 : 0) + (eq.hasFlag(F_PROT_STUN) ? 1 : 0);
            subsumedBy = covCount == 4 ? 10 : 0;
            sameCapCount = sum.rodCuringCount + (sum.staffCuringChg > 0 ? 1 : 0);
        } else if (hasCap(caps, CAP_FOOD_HI) && !hasCap(caps, CAP_STAT_GAIN)) {
            sameCapCount = sum.foodTotal;
            subsumedBy = hasSpellCap(sp, SP_REMOVE_HUNGER) ? 20 : 0;
        } else if (hasCap(caps, CAP_FOOD_LO) && !d.isHeal() && !hasCap(caps, CAP_RESTORE_STATS)
                && !hasCap(caps, CAP_RESTORE_MANA) && !hasCap(caps, CAP_STONESKIN) && !hasCap(caps, CAP_SPEED)) {
            sameCapCount = sum.foodTotal;
            subsumedBy = (hasSpellCap(sp, SP_REMOVE_HUNGER) ? 20 : 0) + sum.foodHi;
        } else if (hasCap(caps, CAP_PHASE_DOOR)) {
            sameCapCount = sum.phaseCov;
            subsumedBy = hasSpellCap(sp, SP_PHASE_DOOR) ? 20 : 0;
        } else if (hasCap(caps, CAP_TELEPORT_LEVEL)) {
            sameCapCount = sum.teleLevelCov;
            subsumedBy = hasSpellCap(sp, SP_TELEPORT_LEVEL) ? 20 : 0;
        } else if (hasCap(caps, CAP_TELEPORT)) {
            sameCapCount = sum.teleportCov;
            subsumedBy = hasSpellCap(sp, SP_TELEPORT) ? 20 : 0;
        } else if (hasCap(caps, CAP_TELEPORT_OTHER)) {
            sameCapCount = sum.teleOtherCov;
            subsumedBy = hasSpellCap(sp, SP_TELEPORT_OTHER) ? 20 : 0;
        } else if (hasCap(caps, CAP_RECALL)) {
            sameCapCount = sum.recallCov;
            if (cand.itemId == ic.idScrollRecall) {
                subsumedBy = (hasSpellCap(sp, SP_RECALL) ? 20 : 0) + (sum.hasRodRecall ? 15 : 0);
            } else {
                subsumedBy = (hasSpellCap(sp, SP_RECALL) ? 15 : 0) + (exactCount >= 1 ? 10 * exactCount : 0);
            }
        } else if (hasCap(caps, CAP_LIGHT_AREA)) {
            sameCapCount = sum.lightAreaCov;
            boolean isRod = d.category() == CAT_ROD;
            subsumedBy = (cls == CombatCalc.CLASS_NECROMANCER ? 20 : 0)
                    + (hasSpellCap(sp, SP_LIGHT) ? 20 : 0)
                    + (!isRod && sum.exactCounts[ic.idRodIllum] > 0 ? 15 : 0);
        } else if (hasCap(caps, CAP_MAGIC_MAPPING)) {
            sameCapCount = sum.detectMapCov;
            boolean isRod = d.category() == CAT_ROD;
            subsumedBy = (hasSpellCap(sp, SP_MAPPING) ? 20 : 0)
                    + (!isRod && sum.exactCounts[ic.idRodMapping] > 0 ? 15 : 0);
        } else if (hasCap(caps, CAP_DETECT_INVIS) && !hasCap(caps, CAP_DETECT_TRAP_DOOR)) {
            sameCapCount = sum.detectInvisCov;
            subsumedBy = (eq.hasFlag(F_SEE_INVIS) ? 20 : 0) + (hasSpellCap(sp, SP_SEE_INVIS) ? 20 : 0)
                    + sum.exactCounts[ic.idRodDetection] * 10;
        } else if (hasCap(caps, CAP_DETECT_MONSTER) && !hasCap(caps, CAP_DETECT_TRAP_DOOR)) {
            sameCapCount = sum.detectMonCov;
            subsumedBy = (eq.hasFlag(F_TELEPATHY) ? 20 : 0) + (hasSpellCap(sp, SP_DETECT_MON) ? 20 : 0)
                    + sum.exactCounts[ic.idRodDetection] * 10;
        } else if (hasCap(caps, CAP_IDENTIFY)) {
            sameCapCount = sum.idCov;
            subsumedBy = hasSpellCap(sp, SP_IDENTIFY) ? 20 : 0;
        } else if (hasCap(caps, CAP_REMOVE_CURSE)) {
            sameCapCount = sum.removeCurseCount;
            subsumedBy = (hasSpellCap(sp, SP_REMOVE_CURSE) ? 20 : 0)
                    + (!eq.hasEquipFlag(EQF_CURSED_EQUIP) ? 10 : 0);
        } else if (hasCap(caps, CAP_SPEED)) {
            sameCapCount = sum.speedCov;
            boolean isRod = d.category() == CAT_ROD;
            subsumedBy = (hasSpellCap(sp, SP_HASTE) ? 20 : 0)
                    + (!isRod && sum.exactCounts[ic.idRodSpeed] > 0 ? 15 : 0);
        } else if (hasCap(caps, CAP_PROT_EVIL)) {
            sameCapCount = sum.pfeCov;
            subsumedBy = hasSpellCap(sp, SP_PFE) ? 20 : 0;
        } else if (hasCap(caps, CAP_GLYPH)) {
            sameCapCount = sum.glyphCov;
            subsumedBy = hasSpellCap(sp, SP_GLYPH) ? 20 : 0;
        } else if (hasCap(caps, CAP_TEMP_RES_FIRE) && !d.isHeal()) {
            subsumedBy = eq.hasImm(E_FIRE) ? 20 : 0;
        } else if (hasCap(caps, CAP_TEMP_RES_COLD) && !d.isHeal()) {
            subsumedBy = eq.hasImm(E_COLD) ? 20 : 0;
        } else if (hasCap(caps, CAP_TEMP_RES_POIS)) {
            subsumedBy = eq.hasImm(E_POIS) ? 20 : (eq.hasRes(E_POIS) ? 5 : 0);
        } else if (hasCap(caps, CAP_RESTORE_MANA)) {
            sameCapCount = sum.restoreManaCount;
            subsumedBy = ctx.msp() <= 20 ? 20 : 0;
        } else if (hasCap(caps, CAP_CURE_FEAR) && !d.isHeal()) {
            sameCapCount = sum.cureFearCov;
            subsumedBy = eq.hasFlag(F_PROT_FEAR) ? 20 : 0;
        } else if (hasCap(caps, CAP_DIG_TUNNEL)) {
            sameCapCount = sum.digCov;
            subsumedBy = (hasSpellCap(sp, SP_STONE_TO_MUD) ? 15 : 0)
                    + (eq.hasEquipFlag(EQF_WIELDING_DIGGER) ? 15 : 0);
        }

        // Heal vs Max-HP scaling
        float effHealHp = d.isHeal() ? effectiveHealHp(cand.itemId, d, mhp, ic) : 0f;
        float healRatio = d.isHeal() ? clamp(effHealHp / mhp, 0f, 2f) : 0f;

        // Stat-gain headroom for THIS potion's stat mask
        boolean statGainUseful = false;
        if (d.statGainMask() != 0) {
            for (int st = 0; st < 5; st++) {
                if (((d.statGainMask() >>> st) & 1) != 0 && CombatCalc.baseStat(ctx, st) < 38f) {
                    statGainUseful = true;
                    break;
                }
            }
            if (!statGainUseful) subsumedBy = Math.max(subsumedBy, 20);
        }

        boolean idUseful = hasCap(caps, CAP_IDENTIFY) && (sum.unIdCount > 0 || ctx.clvl() >= 10);
        boolean curseOrEnchUseful = (hasCap(caps, CAP_REMOVE_CURSE) && eq.hasEquipFlag(EQF_CURSED_EQUIP))
                || (hasCap(caps, CAP_ENCHANT_WEP) && (eq.hasEquipFlag(EQF_NEED_ENCH_TOH) || eq.hasEquipFlag(EQF_NEED_ENCH_TOD)))
                || (hasCap(caps, CAP_ENCHANT_ARM) && eq.hasEquipFlag(EQF_NEED_ENCH_TOA));
        boolean manaPotUseful = hasCap(caps, CAP_RESTORE_MANA) && !d.isHarmful() && ctx.msp() > 50;

        // Slot and weight impact of adding +1 unit
        boolean isAmmo = d.ammoType() != 0;
        boolean stacksWithPack = !isAmmo && cand.itemId >= 0 && cand.itemId < sum.inPackKind.length
                && sum.inPackKind[cand.itemId] && d.category() != CAT_OTHER;
        boolean takesNewSlot = !isAmmo && !stacksWithPack;
        int candWgtTenths = Math.max(0, Math.round(cand.unitWeightLb * 10f));
        int newWeightTenths = sum.baseWeightTenths + candWgtTenths;
        int newSpeedPen = CombatCalc.burdenSpeedPenalty(newWeightTenths, sum.baseStrInd);
        float newBurdenRatio = clamp((float) newWeightTenths / Math.max(1, sum.baseWgtLimitTenths), 0f, 2.5f);
        boolean stacksInQuiver = isAmmo && ps.ammoCount(d.ammoType()) > 0;
        boolean quiverOverloaded = isAmmo && !stacksInQuiver
                && ps.quiverSlotsUsed >= (isWarriorOrRanger ? 4 : 2);

        // Write MARGINAL_DIM floats
        int p = off;
        // 9 exact-count
        out[p++] = logNorm(exactCount, 4f);
        out[p++] = exactCount == 0 ? 1f : 0f;
        out[p++] = exactCount == 1 ? 1f : 0f;
        out[p++] = exactCount == 2 ? 1f : 0f;
        out[p++] = exactCount >= 3 ? 1f : 0f;
        out[p++] = exactCount >= 5 ? 1f : 0f;
        out[p++] = exactCount >= 6 ? 1f : 0f;
        out[p++] = exactCount >= 7 ? 1f : 0f;
        out[p++] = exactCount >= 10 ? 1f : 0f;

        // 8 same-cap-count
        out[p++] = logNorm(sameCapCount, 4f);
        out[p++] = sameCapCount == 0 ? 1f : 0f;
        out[p++] = sameCapCount >= 1 ? 1f : 0f;
        out[p++] = sameCapCount >= 3 ? 1f : 0f;
        out[p++] = sameCapCount >= 5 ? 1f : 0f;
        out[p++] = sameCapCount >= 6 ? 1f : 0f;
        out[p++] = sameCapCount >= 7 ? 1f : 0f;
        out[p++] = sameCapCount >= 10 ? 1f : 0f;

        // 8 substitution
        out[p++] = logNorm(subsumedBy, 4f);
        out[p++] = subsumedBy >= 1 ? 1f : 0f;
        out[p++] = subsumedBy >= 3 ? 1f : 0f;
        out[p++] = subsumedBy >= 5 ? 1f : 0f;
        out[p++] = subsumedBy >= 10 ? 1f : 0f;
        out[p++] = subsumedBy >= 20 ? 1f : 0f;
        out[p++] = (subsumedBy >= 5) ? 1f : 0f;
        out[p++] = (exactCount == 0 && sameCapCount == 0 && subsumedBy == 0 && !d.isHarmful() && !cand.cursed) ? 1f : 0f;

        // 6 heal-vs-MHP
        out[p++] = healRatio;
        out[p++] = (d.isHeal() && healRatio < 0.15f) ? 1f : 0f;
        out[p++] = (d.isHeal() && healRatio >= 0.15f && healRatio < 0.40f) ? 1f : 0f;
        out[p++] = (d.isHeal() && healRatio >= 0.40f) ? 1f : 0f;
        out[p++] = logNorm(strongerHealCount, 3f);
        out[p++] = strongerHealCount >= 5 ? 1f : 0f;

        // 16 domain interactions
        out[p++] = fuelMatchesEquip ? 1f : 0f;
        out[p++] = fuelUseless ? 1f : 0f;
        out[p++] = ammoMatchesBow ? 1f : 0f;
        out[p++] = ammoMismatchesBow ? 1f : 0f;
        out[p++] = ammoTargetRatio;
        out[p++] = isOwnBook ? 1f : 0f;
        out[p++] = isWrongBook ? 1f : 0f;
        out[p++] = d.isDungeonBook() ? 1f : 0f;
        out[p++] = (isOwnBook && exactCount == 0) ? 1f : 0f;
        out[p++] = (isOwnBook && exactCount == 1) ? 1f : 0f;
        out[p++] = (isOwnBook && exactCount >= 2) ? 1f : 0f;
        out[p++] = (isOwnBook && ctx.clvl() + 2 >= d.bookMinLevel()) ? 1f : 0f;
        out[p++] = statGainUseful ? 1f : 0f;
        out[p++] = idUseful ? 1f : 0f;
        out[p++] = curseOrEnchUseful ? 1f : 0f;
        out[p++] = manaPotUseful ? 1f : 0f;

        // 6 slot/burden impact
        out[p++] = takesNewSlot ? 1f : 0f;
        out[p++] = (takesNewSlot && sum.freeSlots == 0) ? 1f : 0f;
        out[p++] = (takesNewSlot && sum.freeSlots <= 2) ? 1f : 0f;
        out[p++] = newBurdenRatio;
        out[p++] = clamp((newSpeedPen - sum.baseSpeedPen) / 5f, 0f, 2f);
        out[p++] = quiverOverloaded ? 1f : 0f;
    }

    /** Writes {@link #CHAR_DIM} character context + transient status features into {@code out[off..off+CHAR_DIM)}. */
    public static void encodeChar(PackState ps, float[] out, int off) {
        CharContext c = ps.ctx;
        int p = off;
        out[p++] = c.clvl() / 50f;
        // Intentionally omit current c.depth() so inventory utility is invariant between town (depth=0)
        // and dungeon (depth>0), matching borg_power_inventory() which depends on maxDepth & clvl.
        out[p++] = c.maxDepth() / 50f;
        out[p++] = (float) (Math.log1p(Math.max(0, c.mhp())) / 8.0);
        out[p++] = (float) (Math.log1p(Math.max(0, c.msp())) / 7.0);
        out[p++] = (float) (Math.log1p(Math.max(0, c.au())) / 12.0);
        out[p++] = c.caster() ? 1f : 0f;
        out[p++] = c.hasSidebarStats() ? 1f : 0f;
        float str = CombatCalc.baseStat(c, CombatCalc.STAT_STR);
        out[p++] = str / 30f;
        out[p++] = CombatCalc.baseStat(c, CombatCalc.STAT_INT) / 30f;
        out[p++] = CombatCalc.baseStat(c, CombatCalc.STAT_WIS) / 30f;
        out[p++] = CombatCalc.baseStat(c, CombatCalc.STAT_DEX) / 30f;
        out[p++] = CombatCalc.baseStat(c, CombatCalc.STAT_CON) / 30f;
        out[p++] = Math.min(c.burdenLb() / 150f, 3f);

        for (int s = 0; s < 5; s++) {
            float st = CombatCalc.baseStat(c, s);
            out[p++] = clamp((CombatCalc.STAT_CAP - st) / 22f, 0f, 1f);
        }

        out[p++] = str >= 15f ? 1f : 0f;
        out[p++] = str >= 18f ? 1f : 0f;
        out[p++] = (c.cls() == CombatCalc.CLASS_WARRIOR || c.cls() == CombatCalc.CLASS_RANGER) ? 1f : 0f;
        out[p++] = c.cls() == CombatCalc.CLASS_NECROMANCER ? 1f : 0f;

        int sm = ps.statusMask;
        for (int b = 0; b < NUM_STATUS_BITS; b++) {
            out[p++] = ((sm >>> b) & 1) != 0 ? 1f : 0f;
        }
    }

    private static float effectiveHealHp(int itemId, InvenDef d, int mhp, InvenCatalog ic) {
        if (itemId == ic.idHealing || itemId == ic.idStaffHealing) {
            return 300f + 0.35f * mhp; // Angband 4.2: 300 + m35
        }
        return d.healHp();
    }

    private static CharContext withBurden(CharContext c, float burdenLb) {
        return new CharContext(c.race(), c.cls(), c.clvl(), c.depth(), c.maxDepth(),
                c.mhp(), c.msp(), c.au(), c.caster(),
                c.str(), c.intel(), c.wis(), c.dex(), c.con(), c.hasSidebarStats(), burdenLb, c.ammoMask());
    }

    public static int clampRace(int r) {
        return r >= 0 && r < RACE_VOCAB ? r : RACE_VOCAB - 1;
    }

    public static int clampClass(int c) {
        return c >= 0 && c < CLASS_VOCAB ? c : CLASS_VOCAB - 1;
    }

    private static float logNorm(int v, float div) {
        return (float) (Math.log1p(Math.max(0, v)) / div);
    }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
