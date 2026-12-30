package angband.training.nav;

import angband.training.Snapshot;
import angband.training.bc.StatusParser;
import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenProps;
import angband.training.items.ItemCatalog;
import angband.training.spells.SpellPanel;
import angband.training.store.StoreScreen;

import java.util.List;
import java.util.Locale;

/**
 * Compact per-frame character, pack, light, spell, and status snapshot used by {@link NavExecutor}
 * (for 1-tick self-care interrupts) and {@link NavPlanner} implementations (Phase 2 rules &amp; Phase 3 policy).
 */
public record PackInfo(
        int usedPackSlots,
        int freePackSlots,
        int foodItems,
        boolean hasFoodSpell,
        boolean canCastFoodSpellNow,
        boolean isNecromancer,
        boolean permLight,
        int equippedLightKind,
        int equippedLightTurns,
        int packTorches,
        int packOil,
        int totalLightTurns,
        boolean hasMatchingFuelInPack,
        boolean needsTownSupplies,
        boolean hasHealItem,
        boolean canCastHealSpellNow,
        boolean hasCurePoisonItem,
        boolean canCastCurePoisonNow,
        boolean hasCureBlindItem,
        boolean hasCureConfItem,
        boolean hasCureFearItem,
        boolean hasCureCutItem,
        boolean hasCureHallucItem,
        int sellableStoreMask,
        boolean hasSellableGeneralClutter,
        boolean hungryOrWorse,
        boolean poisoned,
        boolean blind,
        boolean confused,
        boolean afraid,
        boolean halluc,
        boolean stun,
        boolean cut,
        boolean paralyzed,
        int healItems,
        boolean hasHealSpell,
        int curePoisonItems,
        boolean hasCurePoisonSpell,
        int phaseItems,
        int teleportItems,
        boolean hasEscapeSpell,
        int recallItems,
        boolean hasRecallSpell,
        int sellableItems,
        int totalPackWeightTenths,
        boolean isRecalling,
        boolean lfKnown,
        float lfDanger,
        float lfStuff,
        float sidebarAc,
        int learnedSpellCount,
        boolean hasAttackSpell,
        boolean hasDetectSpell) {

    private static final long NO_FUEL_MASK = 1L << GearProps.flagIndex("NO_FUEL");

    public boolean anyBadStatus() {
        return poisoned || blind || confused || afraid || halluc || stun || cut || paralyzed;
    }

    public boolean hasSellableForStore(int storeType) {
        return storeType >= 0 && storeType < StoreScreen.NUM_STORES
                && ((sellableStoreMask >>> storeType) & 1) != 0;
    }

    public boolean hasAnySellable() {
        return sellableStoreMask != 0;
    }

    /** Parses pack, equipment, castable spells, and Row-23 status flags in one pass. */
    public static PackInfo fromSnapshot(Snapshot s) {
        InvenCatalog ic = InvenCatalog.get();
        GearCatalog gc = GearCatalog.get();
        ItemCatalog itemCat = ItemCatalog.get();

        int cls = s.stat(Snapshot.CLASS);
        boolean isNecro = cls == CombatCalc.CLASS_NECROMANCER;
        List<InvenItem> pack = ic.parsePack(s);
        int usedSlots = pack.size();
        int freeSlots = Math.max(0, InvenProps.MAX_PACK - usedSlots);

        List<SpellPanel.Spell> spells = SpellPanel.parse(s);
        long knownSpellMask = spells.isEmpty() ? 0L
                : InvenCatalog.computeSpellCapMask(spells, Math.max(1, s.stat(Snapshot.MSP)), -1);
        long nowSpellMask = spells.isEmpty() ? 0L
                : InvenCatalog.computeSpellCapMask(spells, Math.max(0, s.stat(Snapshot.CSP)), -1);

        boolean hasFoodSpell = InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_REMOVE_HUNGER);
        boolean canCastFoodSpellNow = InvenProps.hasSpellCap(nowSpellMask, InvenProps.SP_REMOVE_HUNGER);
        boolean hasHealSpell = InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_HEAL_LIGHT)
                || InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_HEAL_BIG);
        boolean canCastHealSpellNow = InvenProps.hasSpellCap(nowSpellMask, InvenProps.SP_HEAL_LIGHT)
                || InvenProps.hasSpellCap(nowSpellMask, InvenProps.SP_HEAL_BIG);
        boolean hasCurePoisonSpell = InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_CURE_POISON);
        boolean canCastCurePoisonNow = InvenProps.hasSpellCap(nowSpellMask, InvenProps.SP_CURE_POISON);
        boolean hasEscapeSpell = InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_PHASE_DOOR)
                || InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_TELEPORT)
                || InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_TELEPORT_LEVEL);
        boolean hasRecallSpell = InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_RECALL);
        int maxManaForSp = Math.max(1, s.stat(Snapshot.MSP));
        int learnedSpellCount = 0;
        boolean hasAttackSpell = false;
        boolean hasDetectSpell = InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_DETECT_MON)
                || InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_DETECT_TRAP_DOOR)
                || InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_MAPPING)
                || InvenProps.hasSpellCap(knownSpellMask, InvenProps.SP_SEE_INVIS);
        for (SpellPanel.Spell sp : spells) {
            if (!sp.learned() || !sp.bookCarried()) continue;
            learnedSpellCount++;
            if (sp.mana() <= maxManaForSp) {
                if (!hasAttackSpell && sp.fail() <= 45 && SpellPanel.isAttackSpell(sp.name())) {
                    hasAttackSpell = true;
                }
                if (!hasDetectSpell && sp.fail() <= SpellPanel.MAX_SUBSTITUTE_FAIL
                        && SpellPanel.isDetectSpell(sp.name())) {
                    hasDetectSpell = true;
                }
            }
        }

        GearItem[] eq = gc.parseEquipment(s);
        GearItem light = eq[GearProps.EQ_LIGHT];
        int equippedLightKind = InvenProps.LIGHT_NONE;
        int equippedLightTurns = 0;
        boolean permLight = isNecro;
        if (light != null && light.present) {
            equippedLightTurns = Math.max(0, light.fuelTurns);
            boolean noFuel = (light.flags & NO_FUEL_MASK) != 0L || light.artId > 0;
            if (noFuel) {
                equippedLightKind = InvenProps.LIGHT_PERM;
                permLight = true;
            } else {
                String low = light.raw != null ? light.raw.toLowerCase(Locale.ROOT) : "";
                if (low.contains("lantern")) {
                    equippedLightKind = InvenProps.LIGHT_LANTERN;
                } else {
                    equippedLightKind = InvenProps.LIGHT_TORCH;
                }
            }
        }

        // Track copies of class books so we never count the last copy as sellable.
        int[] bookCopies = new int[itemCat.size()];
        for (InvenItem it : pack) {
            if (it.present && it.itemId >= 0 && itemCat.isClassBook(cls, it.itemId)) {
                bookCopies[it.itemId] += it.stackCount;
            }
        }

        int foodItems = 0;
        int packTorches = 0;
        int packOil = 0;
        int healItems = 0;
        int curePoisonItems = 0;
        int phaseItems = 0;
        int teleportItems = 0;
        int recallItems = 0;
        int sellableItems = 0;
        int totalPackWeightTenths = 0;
        boolean hasHealItem = false;
        boolean hasCurePoisonItem = false;
        boolean hasCureBlindItem = false;
        boolean hasCureConfItem = false;
        boolean hasCureFearItem = false;
        boolean hasCureCutItem = false;
        boolean hasCureHallucItem = false;
        int sellableStoreMask = 0;
        boolean generalClutter = false;

        for (InvenItem it : pack) {
            if (!it.present) continue;
            totalPackWeightTenths += Math.max(0, Math.round(it.unitWeightLb * it.stackCount * 10f));
            if (!it.def.isHarmful()) {
                if (it.def.hasCap(InvenProps.CAP_FOOD_HI) || it.def.hasCap(InvenProps.CAP_FOOD_LO)) {
                    foodItems += it.stackCount;
                }
                if (it.itemId == ic.idTorch && !it.egoLight) {
                    packTorches += it.stackCount;
                }
                if (it.itemId == ic.idFlaskOil) {
                    packOil += it.stackCount;
                }
                if (it.def.hasCap(InvenProps.CAP_HEAL)) {
                    hasHealItem = true;
                    healItems += it.stackCount;
                }
                if (it.def.hasCap(InvenProps.CAP_CURE_POISON)) {
                    hasCurePoisonItem = true;
                    curePoisonItems += it.stackCount;
                }
                if (it.def.hasCap(InvenProps.CAP_PHASE_DOOR)) {
                    phaseItems += it.stackCount;
                }
                if (it.def.hasCap(InvenProps.CAP_TELEPORT) || it.def.hasCap(InvenProps.CAP_TELEPORT_LEVEL)) {
                    teleportItems += it.stackCount;
                }
                if (it.def.hasCap(InvenProps.CAP_RECALL)) {
                    recallItems += it.stackCount;
                }
                if (it.def.hasCap(InvenProps.CAP_CURE_BLIND)) hasCureBlindItem = true;
                if (it.def.hasCap(InvenProps.CAP_CURE_CONF)) {
                    hasCureConfItem = true;
                    hasCureHallucItem = true;
                }
                if (it.def.hasCap(InvenProps.CAP_CURE_FEAR)) hasCureFearItem = true;
                if (it.def.hasCap(InvenProps.CAP_CURE_CUT)) hasCureCutItem = true;
                if (it.itemId == ic.idCcw || it.itemId == ic.idHealing || it.itemId == ic.idStarHealing
                        || it.itemId == ic.idLife || it.itemId == ic.idStaffCuring || it.itemId == ic.idRodCuring) {
                    hasCureHallucItem = true;
                }
            }

            // Determine sellable stores for this pack item
            if (it.cursed) continue;
            if (it.itemId >= 0 && itemCat.isClassBook(cls, it.itemId) && bookCopies[it.itemId] <= 1) {
                continue;
            }
            GearItem gi = gc.parse(it.raw);
            String tval = StoreScreen.itemType(it.itemId, gi, itemCat);
            if (tval == null) continue;

            boolean isNeededFuel = (it.itemId == ic.idTorch && !it.egoLight && !permLight && equippedLightKind != InvenProps.LIGHT_LANTERN)
                    || (it.itemId == ic.idFlaskOil && !permLight && equippedLightKind == InvenProps.LIGHT_LANTERN);
            boolean isGoodFood = !it.def.isHarmful()
                    && (it.def.hasCap(InvenProps.CAP_FOOD_HI) || it.def.hasCap(InvenProps.CAP_FOOD_LO));

            if (!isNeededFuel && !isGoodFood) {
                boolean anyStoreBuys = false;
                for (int st = 0; st < StoreScreen.NUM_STORES; st++) {
                    if (StoreScreen.storeBuysType(st, tval)) {
                        sellableStoreMask |= (1 << st);
                        anyStoreBuys = true;
                    }
                }
                if (anyStoreBuys) {
                    sellableItems++;
                }
                if (StoreScreen.storeBuysType(StoreScreen.STORE_GENERAL, tval)) {
                    generalClutter = true;
                }
            }
        }

        if (foodItems > 6) {
            generalClutter = true;
            sellableStoreMask |= (1 << StoreScreen.STORE_GENERAL);
        }

        int totalLightTurns;
        boolean hasMatchingFuelInPack;
        if (permLight) {
            totalLightTurns = Integer.MAX_VALUE;
            hasMatchingFuelInPack = false;
        } else if (equippedLightKind == InvenProps.LIGHT_LANTERN) {
            totalLightTurns = equippedLightTurns + packOil * 7500;
            hasMatchingFuelInPack = packOil > 0;
        } else if (equippedLightKind == InvenProps.LIGHT_TORCH) {
            totalLightTurns = equippedLightTurns + packTorches * 5000;
            hasMatchingFuelInPack = packTorches > 0;
        } else {
            totalLightTurns = packTorches * 5000;
            hasMatchingFuelInPack = packTorches > 0;
        }

        boolean needsTownSupplies = (!hasFoodSpell && foodItems == 0) || (!permLight && totalLightTurns <= 0);

        float[] st = new float[StatusParser.COUNT];
        StatusParser.parse(s, st, 0);
        String bar = s.row(Snapshot.ROWS - 1);
        int foodStat = s.stat(Snapshot.FOOD);
        boolean hungryOrWorse = (foodStat > 0 && foodStat < 2000)
                || bar.contains("Hungry") || bar.contains("Weak")
                || bar.contains("Faint") || bar.contains("Starving");

        return new PackInfo(
                usedSlots,
                freeSlots,
                foodItems,
                hasFoodSpell,
                canCastFoodSpellNow,
                isNecro,
                permLight,
                equippedLightKind,
                equippedLightTurns,
                packTorches,
                packOil,
                totalLightTurns,
                hasMatchingFuelInPack,
                needsTownSupplies,
                hasHealItem,
                canCastHealSpellNow,
                hasCurePoisonItem,
                canCastCurePoisonNow,
                hasCureBlindItem,
                hasCureConfItem,
                hasCureFearItem,
                hasCureCutItem,
                hasCureHallucItem,
                sellableStoreMask,
                generalClutter,
                hungryOrWorse,
                st[StatusParser.IDX_POISONED] > 0f,
                st[StatusParser.IDX_BLIND] > 0f,
                st[StatusParser.IDX_CONFUSED] > 0f,
                st[StatusParser.IDX_AFRAID] > 0f,
                st[StatusParser.IDX_HALLUC] > 0f,
                st[StatusParser.IDX_STUN] > 0f,
                st[StatusParser.IDX_CUT] > 0f,
                st[StatusParser.IDX_PARALYZED] > 0f,
                healItems,
                hasHealSpell,
                curePoisonItems,
                hasCurePoisonSpell,
                phaseItems,
                teleportItems,
                hasEscapeSpell,
                recallItems,
                hasRecallSpell,
                sellableItems,
                totalPackWeightTenths,
                st[StatusParser.IDX_RECALL] > 0f,
                st[StatusParser.IDX_LF_KNOWN] > 0f,
                st[StatusParser.IDX_LF_DANGER],
                st[StatusParser.IDX_LF_STUFF],
                st[StatusParser.IDX_AC] * 100f,
                learnedSpellCount,
                hasAttackSpell,
                hasDetectSpell);
    }
}
