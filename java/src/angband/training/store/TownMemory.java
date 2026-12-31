package angband.training.store;

import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog;
import angband.training.inven.InvenProps;
import angband.training.items.ItemCatalog;
import angband.training.store.StoreFeatureEncoder.StockSummary;
import angband.training.store.StoreScreen.Ware;

import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Per-game town shopping memory shared across store visits in a single town trip:
 * <ul>
 *   <li>caches last-observed {@link Ware} lists and visit turns for each of the 7 town stores;</li>
 *   <li>computes cross-store {@link #survivalGoldReserve} so non-essential purchases in Armoury /
 *       Weapon Smiths / Magic Shop / Black Market cannot bankrupt food, light/fuel, escapes, or
 *       midgame Recall;</li>
 *   <li>tracks {@code boughtInTown} and {@code soldInTown} item IDs (reset on dungeon entry) to
 *       prevent same-trip buy&lt;-&gt;sell ping-pong across visits.</li>
 * </ul>
 */
public final class TownMemory {

    /** Minimum {@code maxDepth} at which Word of Recall stocking and gold reservation activate. */
    public static final int MIN_RECALL_DEPTH = 2;
    /** Default per-scroll gold reserve when Alchemy Shop's Word of Recall price is not yet observed. */
    public static final int DEFAULT_RECALL_RESERVE_PRICE = 150;

    private static final long MAJOR_SURVIVAL_FLAGS =
            (1L << GearProps.flagIndex("FREE_ACT"))
            | (1L << GearProps.flagIndex("SEE_INVIS"));

    @SuppressWarnings("unchecked")
    private final List<Ware>[] storeWares = new List[StoreScreen.NUM_STORES];
    private final int[] lastVisitedTurn = new int[StoreScreen.NUM_STORES];
    private final Set<Integer> boughtInTown = new HashSet<>();
    private final Set<Integer> soldInTown = new HashSet<>();
    private final Map<Integer, Integer> boughtCountInTown = new HashMap<>();
    private final int[] boughtWearableSlots = new int[GearProps.NUM_SLOTS];

    public TownMemory() {
        Arrays.fill(lastVisitedTurn, Integer.MIN_VALUE);
    }

    /** Resets per-town-trip transaction memory whenever the player enters the dungeon ({@code depth > 0}). */
    public void onDepth(int depth) {
        if (depth > 0 && (!boughtInTown.isEmpty() || !soldInTown.isEmpty() || !boughtCountInTown.isEmpty())) {
            boughtInTown.clear();
            soldInTown.clear();
            boughtCountInTown.clear();
            Arrays.fill(boughtWearableSlots, 0);
        }
    }

    /** Records the latest observed wares and game turn for a visited store. */
    public void recordStoreObservation(StoreScreen sc, int turn) {
        if (sc == null || sc.storeType < 0 || sc.storeType >= StoreScreen.NUM_STORES) return;
        storeWares[sc.storeType] = List.copyOf(sc.wares);
        lastVisitedTurn[sc.storeType] = turn;
    }

    /** Returns the cached wares for {@code storeType} (0..6), or empty list if never visited. */
    public List<Ware> rememberedWares(int storeType) {
        if (storeType < 0 || storeType >= StoreScreen.NUM_STORES || storeWares[storeType] == null) {
            return Collections.emptyList();
        }
        return storeWares[storeType];
    }

    public int lastVisitedTurn(int storeType) {
        return storeType >= 0 && storeType < StoreScreen.NUM_STORES
                ? lastVisitedTurn[storeType]
                : Integer.MIN_VALUE;
    }

    public void recordBuy(int itemId) {
        recordBuy(itemId, null);
    }

    public void recordBuy(int itemId, GearItem gear) {
        if (itemId >= 0) {
            boughtInTown.add(itemId);
            boughtCountInTown.merge(itemId, 1, Integer::sum);
        }
        if (gear != null && gear.present && gear.slot >= 0 && gear.slot < boughtWearableSlots.length
                && gear.slot != GearProps.SLOT_LIGHT) {
            boughtWearableSlots[gear.slot]++;
        }
    }

    public int boughtWearableSlotCount(int slot) {
        return slot >= 0 && slot < boughtWearableSlots.length ? boughtWearableSlots[slot] : 0;
    }

    public void recordSell(int itemId) {
        if (itemId >= 0) {
            soldInTown.add(itemId);
        }
    }

    public boolean wasBoughtInTown(int itemId) {
        return itemId >= 0 && boughtInTown.contains(itemId);
    }

    public boolean wasSoldInTown(int itemId) {
        return itemId >= 0 && soldInTown.contains(itemId);
    }

    public int boughtCountInTown(int itemId) {
        return itemId >= 0 ? boughtCountInTown.getOrDefault(itemId, 0) : 0;
    }

    /**
     * Gold reserved for unmet mandatory survival minimums sold in <em>other</em> town stores,
     * so Armoury / Weapon Smiths / Magic Shop / Black Market cannot bankrupt the character out of
     * food, fuel, early escapes, or midgame Recall.
     */
    public int survivalGoldReserve(int currentStoreType, StockSummary st, CharContext ctx, long spellCapMask) {
        int au = Math.max(0, ctx.au());
        int strictReserve = 0;

        // 1. Food deficit (< 3 rations, no Remove Hunger spell, outside General Store): strict ~15 AU
        boolean hasSpellFood = InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_REMOVE_HUNGER);
        if (!hasSpellFood && st.foodCnt < 3 && currentStoreType != StoreScreen.STORE_GENERAL) {
            int needFood = 3 - st.foodCnt;
            strictReserve += needFood * 5;
        }

        // 2. Light/fuel deficit (needs fuel, < 3000 total light turns, outside General Store): strict ~18 AU
        if (st.lightNeedsFuel && st.totalLightTurns < 3000f && currentStoreType != StoreScreen.STORE_GENERAL) {
            int needFuel = Math.min(3, Math.max(1, (int) Math.ceil((3000f - st.totalLightTurns) / 1500f)));
            strictReserve += needFuel * 6;
        }

        int softReserve = 0;

        // 3. Early escape deficit (clvl >= 2 or maxDepth >= 1, 0 phase/tele, outside Alchemy): ~30 AU
        boolean hasSpellEscape = InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_PHASE_DOOR)
                || InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_TELEPORT);
        if ((ctx.clvl() >= 2 || ctx.maxDepth() >= 1)
                && (st.phaseCnt + st.teleCnt) == 0 && !hasSpellEscape
                && currentStoreType != StoreScreen.STORE_ALCHEMY) {
            softReserve += 30;
        }

        // 4. Round-trip Recall deficit (maxDepth >= 2, < 2 recalls, no Rod/Spell of Recall):
        // reserve gold for up to 2 Scrolls of Word of Recall so non-mandatory purchases never
        // spend Recall gold (mandatory survival wares—including Recall itself—bypass this reserve).
        boolean hasSpellRecall = InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_RECALL);
        if (ctx.maxDepth() >= MIN_RECALL_DEPTH && st.recallCnt < 2 && !st.hasRodRecall && !hasSpellRecall) {
            int neededRecalls = 2 - st.recallCnt;
            int seenRecall = cheapestRememberedItemPrice(-1, InvenCatalog.get().idScrollRecall, Integer.MAX_VALUE);
            int unitPrice = seenRecall > 0 ? Math.min(200, seenRecall) : DEFAULT_RECALL_RESERVE_PRICE;
            strictReserve += neededRecalls * unitPrice;
        }

        // Food, light, and round-trip Recall reserves are strict; early escape reserve is capped
        // at 60% of AU so shopping never completely freezes when poor.
        int cappedSoft = Math.min(softReserve, (au * 3) / 5);
        return strictReserve + cappedSoft;
    }

    /**
     * Additional gold reserve if another already-visited town store currently stocks an affordable
     * major survival gear item (missing {@code FREE_ACT} or {@code SEE_INVIS} at {@code maxDepth >= 6}).
     * Applied only to minor non-essential tweaks so a minor purchase doesn't block a major upgrade.
     */
    public int rememberedMajorGearReserve(int currentStoreType, StockSummary st, CharContext ctx) {
        if (ctx.maxDepth() < 6) return 0;
        long missingFlags = MAJOR_SURVIVAL_FLAGS & ~st.kitFlagMask;
        if (missingFlags == 0L) return 0;
        int au = Math.max(0, ctx.au());
        int bestPrice = 0;
        for (int s = 0; s < StoreScreen.NUM_STORES; s++) {
            if (s == currentStoreType || storeWares[s] == null) continue;
            for (Ware w : storeWares[s]) {
                GearItem g = w.gear();
                if (g == null || !g.present || g.unknown || g.cursed) continue;
                if (w.price() <= 0 || w.price() > au) continue;
                if ((g.flags & missingFlags) != 0L) {
                    if (bestPrice == 0 || w.price() < bestPrice) {
                        bestPrice = w.price();
                    }
                }
            }
        }
        return bestPrice;
    }

    private int cheapestRememberedItemPrice(int excludeStore, int itemId, int maxPrice) {
        if (itemId < 0) return 0;
        int best = 0;
        for (int s = 0; s < StoreScreen.NUM_STORES; s++) {
            if (s == excludeStore || storeWares[s] == null) continue;
            for (Ware w : storeWares[s]) {
                if (w.itemId() == itemId && w.price() > 0 && w.price() <= maxPrice) {
                    if (best == 0 || w.price() < best) best = w.price();
                }
            }
        }
        return best;
    }

    /**
     * True if {@code w} directly fills an unmet mandatory survival deficit (food, needed light/fuel,
     * essential early heal/cure, escape, Recall, or own starter spellbook 1). Such wares are
     * exempt from {@link #survivalGoldReserve} blocking.
     */
    public static boolean isMandatorySurvivalWare(Ware w, StockSummary st, CharContext ctx, long spellCapMask) {
        if (w == null || w.itemId() < 0) return false;
        ItemCatalog ic = ItemCatalog.get();
        InvenCatalog invCat = InvenCatalog.get();
        int id = w.itemId();
        InvenCatalog.InvenDef def = invCat.def(id);
        if (def.isHarmful()) return false;

        // 1. Food when holding < 3 rations and no Remove Hunger spell
        if (!InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_REMOVE_HUNGER)
                && st.foodCnt < 3
                && (def.hasCap(InvenProps.CAP_FOOD_HI) || def.hasCap(InvenProps.CAP_FOOD_LO))) {
            return true;
        }
        // 2. Matching light/fuel when needing fuel and < 3000 total light turns
        if (st.lightNeedsFuel && st.totalLightTurns < 3000f) {
            if (id == invCat.idTorch && (st.lightIsTorch || !st.hasLight)) return true;
            if (id == invCat.idFlaskOil && st.lightIsLantern) return true;
        }
        // 3. Essential heal when holding < 2 effective heals and no big heal spell
        if (!InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_HEAL_BIG)
                && st.effectiveHealCnt < 2 && def.isHeal()) {
            int mhp = Math.max(15, ctx.mhp());
            float effHp = id == invCat.idHealing ? (300f + 0.35f * mhp) : def.healHp();
            if (effHp / mhp >= 0.15f) return true;
        }
        // 4. Neutralize Poison / poison cure when holding 0 cures, no rPois, no Cure Poison spell
        int poisIdx = GearProps.elemIndex("POIS");
        boolean hasRPois = poisIdx >= 0 && ((st.kitResMask >>> poisIdx) & 1L) != 0L;
        if (!hasRPois && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_CURE_POISON)
                && st.curePoisonCnt == 0 && def.hasCap(InvenProps.CAP_CURE_POISON)) {
            return true;
        }
        // 5. Escape when holding < 2 Phase/Tele and no escape spell
        boolean hasSpellEscape = InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_PHASE_DOOR)
                || InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_TELEPORT);
        if (!hasSpellEscape && (st.phaseCnt + st.teleCnt) < 2
                && (def.hasCap(InvenProps.CAP_PHASE_DOOR) || def.hasCap(InvenProps.CAP_TELEPORT))) {
            return true;
        }
        // 6. Recall when maxDepth >= 2 and holding < 2 Recalls and no Rod/Spell of Recall
        if (ctx.maxDepth() >= MIN_RECALL_DEPTH && st.recallCnt < 2 && !st.hasRodRecall
                && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_RECALL)
                && def.hasCap(InvenProps.CAP_RECALL)) {
            return true;
        }
        // 7. Starter class spellbook #1 when holding 0 copies
        int starterBook = ic.classBook(ctx.cls(), 0);
        if (starterBook >= 0 && id == starterBook && st.exactCounts[id] == 0) {
            return true;
        }
        return false;
    }
}
