package angband.training.store;

import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearFeatureEncoder;
import angband.training.gear.GearProps;
import angband.training.items.ItemCatalog;
import angband.training.items.ItemGroups;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import java.util.List;

/**
 * Encodes a {@link StoreScreen} + character/equipment state (+ optional Module A {@link GearEvaluator}
 * scores) into fixed-width feature tensors for {@link StorePolicy}.
 */
public final class StoreFeatureEncoder {

    private StoreFeatureEncoder() {
    }

    public static final int MAX_WARES = StoreScreen.MAX_WARES; // 24
    public static final int MAX_INVEN = StoreScreen.MAX_INVEN; // 23
    public static final int LEAVE_ACTION = MAX_WARES + MAX_INVEN; // 47
    public static final int NUM_ACTIONS = LEAVE_ACTION + 1; // 48

    // Context features:
    // 14 char stats + 4 pack/quiver + 5 launcher + 5 light + 2 equip fill + 10 essential stocks = 40
    public static final int CTX_DIM = 40;

    // Per-ware features:
    // 5 price/stack/wt + 6 holding/group + 12 type/relevance + 11 gear slot + 5 gear eval + 8 raw gear = 47
    public static final int WARE_DIM = 5 + 6 + 12 + GearProps.NUM_SLOTS + 5 + 8;

    // Per-sellable inventory features:
    // 4 stack/wt/copies + 11 type/relevance + 11 gear slot + 5 gear eval + 8 raw gear = 39
    public static final int SELL_DIM = 4 + 11 + GearProps.NUM_SLOTS + 5 + 8;

    public static final int ITEM_VOCAB = ItemCatalog.get().size() + 1; // 0 = unknown/none, 1..size

    /** Precomputed summary of player's inventory & equipment for fast per-option encoding. */
    public static final class StockSummary {
        final int[] exactCounts;
        final boolean hasBow, shootsArrows, shootsBolts, shootsShots;
        final float bowMult;
        final boolean hasLight, lightNeedsFuel, lightIsTorch, lightIsLantern;
        final float lightFuelTurns;
        final int filledEquip, emptyArmor;
        final int foodCnt, healCnt, phaseCnt, teleCnt, recallCnt, rmCurseCnt, idCnt, torchCnt, oilCnt, ownBookCnt;
        final long kitResMask, kitFlagMask;

        StockSummary(StoreScreen sc, GearItem[] eq, int cls) {
            ItemCatalog ic = ItemCatalog.get();
            exactCounts = new int[ic.size()];
            int food = 0, heal = 0, phase = 0, tele = 0, recall = 0, rmCurse = 0, id = 0, torch = 0, oil = 0, ownBooks = 0;
            for (InvEntry e : sc.inven) {
                if (e.itemId() < 0) continue;
                exactCounts[e.itemId()] += e.stackCount();
                String t = ic.type(e.itemId());
                String name = ic.name(e.itemId());
                if (t.equals("food")) food += e.stackCount();
                else if (name.contains("Cure Light") || name.contains("Cure Serious")
                        || name.contains("Cure Critical") || name.contains("Healing")) heal += e.stackCount();
                else if (name.equals("Scroll of Phase Door")) phase += e.stackCount();
                else if (name.equals("Scroll of Teleportation") || name.equals("Staff of Teleportation")) tele += e.stackCount();
                else if (name.equals("Scroll of Word of Recall") || name.equals("Rod of Recall")) recall += e.stackCount();
                else if (name.contains("Remove Curse")) rmCurse += e.stackCount();
                else if (name.equals("Scroll of Identify Rune")) id += e.stackCount();
                else if (name.equals("Wooden Torch")) torch += e.stackCount();
                else if (t.equals("flask")) oil += e.stackCount();
                if (ic.isClassBook(cls, e.itemId())) ownBooks++;
            }
            foodCnt = food; healCnt = heal; phaseCnt = phase; teleCnt = tele; recallCnt = recall;
            rmCurseCnt = rmCurse; idCnt = id; torchCnt = torch; oilCnt = oil; ownBookCnt = ownBooks;

            GearItem bow = eq[GearProps.EQ_BOW];
            hasBow = bow != null && bow.present;
            bowMult = hasBow ? bow.bowMult : 0f;
            String bowRaw = hasBow ? bow.raw.toLowerCase() : "";
            shootsArrows = hasBow && bowRaw.contains("bow") && !bowRaw.contains("crossbow");
            shootsBolts = hasBow && bowRaw.contains("crossbow");
            shootsShots = hasBow && bowRaw.contains("sling");

            GearItem light = eq[GearProps.EQ_LIGHT];
            hasLight = light != null && light.present;
            int noFuelBit = GearProps.flagIndex("NO_FUEL");
            lightNeedsFuel = hasLight && ((light.flags >>> noFuelBit) & 1L) == 0;
            String lightRaw = hasLight ? light.raw.toLowerCase() : "";
            lightIsTorch = hasLight && lightRaw.contains("torch");
            lightIsLantern = hasLight && lightRaw.contains("lantern");
            lightFuelTurns = hasLight ? light.fuelTurns : 0f;

            int filled = 0, emptyArm = 0;
            long rMask = 0, fMask = 0;
            for (int i = 0; i < GearProps.NUM_EQUIP; i++) {
                GearItem g = eq[i];
                if (g != null && g.present) {
                    filled++;
                    for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) if (g.resists[e] >= 1) rMask |= 1L << e;
                    fMask |= g.flags;
                } else if (i >= GearProps.EQ_BODY) {
                    emptyArm++;
                }
            }
            filledEquip = filled;
            emptyArmor = emptyArm;
            kitResMask = rMask;
            kitFlagMask = fMask;
        }

        int groupCount(int itemId) {
            if (itemId < 0) return 0;
            int sum = exactCounts[itemId];
            for (int alt : ItemGroups.get().alternatives(itemId)) {
                if (alt >= 0 && alt < exactCounts.length) sum += exactCounts[alt];
            }
            return sum;
        }
    }

    /** Encodes store + character + stock summary into {@code out[off..off+CTX_DIM)}. */
    public static StockSummary encodeContext(StoreScreen sc, GearItem[] eq, CharContext c, float[] out, int off) {
        StockSummary st = new StockSummary(sc, eq, c.cls());
        int p = off;
        out[p++] = c.clvl() / 50f;
        out[p++] = c.depth() / 50f;
        out[p++] = c.maxDepth() / 50f;
        out[p++] = (float) (Math.log1p(Math.max(0, c.mhp())) / 8.0);
        out[p++] = (float) (Math.log1p(Math.max(0, c.msp())) / 7.0);
        out[p++] = (float) (Math.log1p(Math.max(0, c.au())) / 12.0);
        out[p++] = c.au() <= 0 ? 1f : 0f;
        out[p++] = c.caster() ? 1f : 0f;
        out[p++] = c.hasSidebarStats() ? 1f : 0f;
        out[p++] = c.str() / 30f;
        out[p++] = c.intel() / 30f;
        out[p++] = c.wis() / 30f;
        out[p++] = c.dex() / 30f;
        out[p++] = c.con() / 30f;

        out[p++] = Math.min(c.burdenLb() / 150f, 3f);
        out[p++] = sc.inven.size() / (float) StoreScreen.PACK_SLOTS;
        out[p++] = Math.min(sc.quiverArrows / 40f, 3f);
        out[p++] = Math.min((sc.quiverBolts + sc.quiverShots) / 40f, 3f);

        out[p++] = st.hasBow ? 1f : 0f;
        out[p++] = st.shootsArrows ? 1f : 0f;
        out[p++] = st.shootsBolts ? 1f : 0f;
        out[p++] = st.shootsShots ? 1f : 0f;
        out[p++] = st.bowMult / 5f;

        out[p++] = st.hasLight ? 1f : 0f;
        out[p++] = st.lightNeedsFuel ? 1f : 0f;
        out[p++] = st.lightIsTorch ? 1f : 0f;
        out[p++] = st.lightIsLantern ? 1f : 0f;
        out[p++] = Math.min(st.lightFuelTurns / 5000f, 3f);

        out[p++] = st.filledEquip / 12f;
        out[p++] = st.emptyArmor / 6f;

        out[p++] = Math.min(st.foodCnt / 10f, 3f);
        out[p++] = Math.min(st.healCnt / 15f, 3f);
        out[p++] = Math.min(st.phaseCnt / 15f, 3f);
        out[p++] = Math.min(st.teleCnt / 10f, 3f);
        out[p++] = Math.min(st.recallCnt / 5f, 3f);
        out[p++] = Math.min(st.rmCurseCnt / 5f, 3f);
        out[p++] = Math.min(st.idCnt / 10f, 3f);
        out[p++] = Math.min(st.torchCnt / 10f, 3f);
        out[p++] = Math.min(st.oilCnt / 10f, 3f);
        out[p++] = Math.min(st.ownBookCnt / 5f, 2f);
        return st;
    }

    /**
     * Encodes one store ware into {@code feats[fOff..fOff+WARE_DIM)} and 4 IDs
     * {@code (itemId+1, gearKindId, gearEgoId, gearArtId)} into {@code ids[idOff..idOff+4)}.
     * {@code gearEval} may be null (in which case Module A scores are zeroed, falling back to raw gear stats).
     */
    public static void encodeWare(Ware w, StoreScreen sc, GearItem[] eq, CharContext c, StockSummary st,
            float[] gearScores, float[] feats, int fOff, long[] ids, int idOff) {
        ItemCatalog ic = ItemCatalog.get();
        int p = fOff;
        int gold = Math.max(0, c.au());
        feats[p++] = (float) (Math.log1p(Math.max(0, w.price())) / 12.0);
        feats[p++] = gold > 0 ? Math.min(w.price() / (float) gold, 2f) : 2f;
        feats[p++] = (float) (Math.log1p(Math.max(0, gold - w.price())) / 12.0);
        feats[p++] = Math.min(w.stackCount() / 40f, 2f);
        feats[p++] = Math.min(w.weightLb() / 30f, 3f);

        // Current holdings of this exact kind & its ItemGroups substitutes
        int exact = exactHolding(w.itemId(), sc, st);
        int grp = w.itemId() >= 0 ? Math.max(exact, st.groupCount(w.itemId())) : 0;
        feats[p++] = Math.min(exact / 20f, 3f);
        feats[p++] = exact == 0 ? 1f : 0f;
        feats[p++] = exact >= 5 ? 1f : 0f;
        feats[p++] = exact >= 10 ? 1f : 0f;
        feats[p++] = exact >= 20 ? 1f : 0f;
        feats[p++] = Math.min(grp / 20f, 3f);

        String type = StoreScreen.itemType(w.itemId(), w.gear(), ic);
        boolean isWearable = w.gear() != null;
        boolean isBook = type != null && type.endsWith(" book");
        boolean isOwnBook = w.itemId() >= 0 && ic.isClassBook(c.cls(), w.itemId());
        boolean isAmmo = "arrow".equals(type) || "bolt".equals(type) || "shot".equals(type);
        boolean matchBow = ("arrow".equals(type) && st.shootsArrows)
                || ("bolt".equals(type) && st.shootsBolts)
                || ("shot".equals(type) && st.shootsShots);
        boolean isTorch = w.itemId() >= 0 && ic.name(w.itemId()).equals("Wooden Torch");
        boolean isOil = "flask".equals(type);
        boolean matchLight = (isTorch && (st.lightIsTorch || !st.hasLight))
                || (isOil && st.lightIsLantern && st.lightNeedsFuel);

        feats[p++] = isWearable ? 1f : 0f;
        feats[p++] = (w.itemId() >= 0 && ic.useCommand(w.itemId()) != 0) ? 1f : 0f;
        feats[p++] = isBook ? 1f : 0f;
        feats[p++] = isOwnBook ? 1f : 0f;
        feats[p++] = (isBook && !isOwnBook) ? 1f : 0f;
        feats[p++] = (w.rawDesc().contains("{??}") || (w.gear() != null && w.gear().unknown)) ? 1f : 0f;
        feats[p++] = (w.gear() != null && w.gear().cursed) ? 1f : 0f;
        feats[p++] = isAmmo ? 1f : 0f;
        feats[p++] = matchBow ? 1f : 0f;
        feats[p++] = isTorch ? 1f : 0f;
        feats[p++] = isOil ? 1f : 0f;
        feats[p++] = matchLight ? 1f : 0f;

        encodeGearBlock(w.gear(), eq, st, gearScores, feats, p, true);

        ids[idOff] = w.itemId() >= 0 ? w.itemId() + 1 : 0;
        ids[idOff + 1] = w.gear() != null ? w.gear().kindId : 0;
        ids[idOff + 2] = w.gear() != null ? w.gear().egoId : 0;
        ids[idOff + 3] = w.gear() != null ? w.gear().artId : 0;
    }

    /** Encodes one inventory item for SELL into {@code feats[fOff..fOff+SELL_DIM)} and 4 IDs. */
    public static void encodeSell(InvEntry e, StoreScreen sc, GearItem[] eq, CharContext c, StockSummary st,
            float[] gearScores, float[] feats, int fOff, long[] ids, int idOff) {
        ItemCatalog ic = ItemCatalog.get();
        int p = fOff;
        int totalCopies = e.itemId() >= 0 ? st.exactCounts[e.itemId()] : e.stackCount();
        feats[p++] = Math.min(e.stackCount() / 20f, 3f);
        feats[p++] = Math.min(e.weightLb() / 30f, 3f);
        feats[p++] = Math.min(totalCopies / 20f, 3f);
        feats[p++] = totalCopies > 1 ? 1f : 0f;

        String type = StoreScreen.itemType(e.itemId(), e.gear(), ic);
        boolean isWearable = e.gear() != null;
        boolean isBook = type != null && type.endsWith(" book");
        boolean isOwnBook = e.itemId() >= 0 && ic.isClassBook(c.cls(), e.itemId());
        boolean isAmmo = "arrow".equals(type) || "bolt".equals(type) || "shot".equals(type);
        boolean matchBow = ("arrow".equals(type) && st.shootsArrows)
                || ("bolt".equals(type) && st.shootsBolts)
                || ("shot".equals(type) && st.shootsShots);
        boolean isTorch = e.itemId() >= 0 && ic.name(e.itemId()).equals("Wooden Torch");
        boolean isOil = "flask".equals(type);
        boolean matchLight = (isTorch && st.lightIsTorch) || (isOil && st.lightIsLantern && st.lightNeedsFuel);

        feats[p++] = isWearable ? 1f : 0f;
        feats[p++] = (e.itemId() >= 0 && ic.useCommand(e.itemId()) != 0) ? 1f : 0f;
        feats[p++] = isBook ? 1f : 0f;
        feats[p++] = isOwnBook ? 1f : 0f;
        feats[p++] = (isBook && !isOwnBook) ? 1f : 0f;
        feats[p++] = (e.rawDesc().contains("{??}") || (e.gear() != null && e.gear().unknown)
                || (e.itemId() >= 0 && ic.isUnknown(e.itemId()))) ? 1f : 0f;
        feats[p++] = (e.gear() != null && e.gear().cursed) ? 1f : 0f;
        feats[p++] = isAmmo ? 1f : 0f;
        feats[p++] = matchBow ? 1f : 0f;
        feats[p++] = matchLight ? 1f : 0f;
        feats[p++] = (e.gear() != null && e.gear().isDigger()) ? 1f : 0f;

        encodeGearBlock(e.gear(), eq, st, gearScores, feats, p, false);

        ids[idOff] = e.itemId() >= 0 ? e.itemId() + 1 : 0;
        ids[idOff + 1] = e.gear() != null ? e.gear().kindId : 0;
        ids[idOff + 2] = e.gear() != null ? e.gear().egoId : 0;
        ids[idOff + 3] = e.gear() != null ? e.gear().artId : 0;
    }

    /** Writes 11 slot one-hot + 5 GearEvaluator scores + 8 raw gear features = 24 floats. */
    private static void encodeGearBlock(GearItem g, GearItem[] eq, StockSummary st, float[] gearScores,
            float[] feats, int off, boolean isBuy) {
        if (g == null || !g.present) return;
        int p = off;
        if (g.slot >= 0 && g.slot < GearProps.NUM_SLOTS) feats[p + g.slot] = 1f;
        p += GearProps.NUM_SLOTS;

        boolean emptyTarget;
        if (g.slot == GearProps.SLOT_RING) {
            emptyTarget = !eq[GearProps.EQ_RIGHT].present || !eq[GearProps.EQ_LEFT].present;
        } else {
            emptyTarget = !eq[GearProps.primaryEquipSlot(g.slot)].present;
        }
        feats[p++] = emptyTarget ? 1f : 0f;
        if (gearScores != null) {
            float ns = gearScores[0], os = gearScores[1], delta = gearScores[2];
            feats[p++] = clamp(ns / 10f, -3f, 3f);
            feats[p++] = clamp(os / 10f, -3f, 3f);
            feats[p++] = clamp(delta / 10f, -3f, 3f);
            feats[p++] = isBuy ? (delta > 0.25f ? 1f : 0f) : (delta < -0.25f ? 1f : 0f);
        } else {
            p += 4;
        }

        // 8 raw gear features (always available even without Module A)
        boolean hasNewRes = false, hasNewFlag = false;
        for (int e = 0; e < GearProps.NUM_ELEMENTS; e++) {
            if (g.resists[e] >= 1 && ((st.kitResMask >>> e) & 1L) == 0) { hasNewRes = true; break; }
        }
        if ((g.flags & ~st.kitFlagMask) != 0) hasNewFlag = true;
        feats[p++] = (g.dd * (g.ds + 1f) * 0.5f) / 20f;
        feats[p++] = clamp(g.toHit / 20f, -2f, 2f);
        feats[p++] = clamp(g.toDam / 20f, -2f, 2f);
        feats[p++] = clamp((g.baseAc + g.toAc) / 50f, -1f, 2f);
        feats[p++] = hasNewRes ? 1f : 0f;
        feats[p++] = hasNewFlag ? 1f : 0f;
        feats[p++] = g.egoId > 0 ? 1f : 0f;
        feats[p++] = g.artId > 0 ? 1f : 0f;
    }

    /** Computes Module A scores {@code [newScore, oldScore, delta]} for all wearable entries in a single batched GPU call. */
    public static float[][] scoreGearEntries(List<? extends Object> entries, GearItem[] eq, CharContext ctx,
            GearEvaluator gearEval, boolean isWare) {
        float[][] out = new float[entries.size()][];
        if (gearEval == null || entries.isEmpty()) return out;
        java.util.ArrayList<GearItem> cands = new java.util.ArrayList<>(entries.size());
        boolean any = false;
        for (int i = 0; i < entries.size(); i++) {
            GearItem g = isWare ? ((Ware) entries.get(i)).gear() : ((InvEntry) entries.get(i)).gear();
            if (g != null && g.present && !g.unknown && !g.isDigger()) {
                cands.add(g);
                any = true;
            } else {
                cands.add(null);
            }
        }
        if (!any) return out;
        GearEvaluator.UpgradeResult[] res = gearEval.evaluateUpgradesBatch(ctx, eq, cands, !isWare);
        for (int i = 0; i < res.length; i++) {
            if (res[i] != null) out[i] = new float[] {res[i].newScore(), res[i].oldScore(), res[i].delta()};
        }
        return out;
    }

    private static int exactHolding(int itemId, StoreScreen sc, StockSummary st) {
        if (itemId < 0) return 0;
        ItemCatalog ic = ItemCatalog.get();
        String t = ic.type(itemId);
        int inv = st.exactCounts[itemId];
        if ("arrow".equals(t)) return inv + sc.quiverArrows;
        if ("bolt".equals(t)) return inv + sc.quiverBolts;
        if ("shot".equals(t)) return inv + sc.quiverShots;
        return inv;
    }

    public static int clampRace(int r) { return GearFeatureEncoder.clampRace(r); }
    public static int clampClass(int c) { return GearFeatureEncoder.clampClass(c); }

    private static float clamp(float v, float lo, float hi) {
        return Math.max(lo, Math.min(hi, v));
    }
}
