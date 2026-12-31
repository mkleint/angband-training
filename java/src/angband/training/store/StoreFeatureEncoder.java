package angband.training.store;

import angband.training.gear.CombatCalc;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearFeatureEncoder;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog;
import angband.training.inven.InvenCatalog.EquipSummary;
import angband.training.inven.InvenCatalog.InvenItem;
import angband.training.inven.InvenEvaluator;
import angband.training.inven.InvenFeatureEncoder.PackState;
import angband.training.inven.InvenProps;
import angband.training.items.ItemCatalog;
import angband.training.items.ItemGroups;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Encodes a {@link StoreScreen} + character/equipment state (+ optional Module A {@link GearEvaluator}
 * and Module C {@link InvenEvaluator} scores) into fixed-width feature tensors for {@link StorePolicy}.
 */
public final class StoreFeatureEncoder {

    private StoreFeatureEncoder() {
    }

    public static final int MAX_WARES = StoreScreen.MAX_WARES; // 24
    public static final int MAX_INVEN = StoreScreen.MAX_INVEN; // 23
    public static final int LEAVE_ACTION = MAX_WARES + MAX_INVEN; // 47
    public static final int NUM_ACTIONS = LEAVE_ACTION + 1; // 48

    // Legacy v1 dimensions (for transparent backward-compatible loading of runs/store-20261219-091824)
    public static final int LEGACY_CTX_DIM_40 = 40;
    public static final int LEGACY_WARE_DIM_47 = 5 + 6 + 12 + GearProps.NUM_SLOTS + 5 + 8; // 47
    public static final int LEGACY_SELL_DIM_39 = 4 + 11 + GearProps.NUM_SLOTS + 5 + 8; // 39

    // Context features:
    // 14 char stats + 4 pack/quiver + 5 launcher + 5 light + 2 equip fill + 10 essential stocks
    // + 10 v2 tiered survival/pack features = 50
    public static final int CTX_DIM = LEGACY_CTX_DIM_40 + 10;

    // Per-ware features:
    // 47 legacy features + 6 Module C InvenEvaluator marginal-add features = 53
    public static final int WARE_DIM = LEGACY_WARE_DIM_47 + 6;

    // Per-sellable inventory features:
    // 39 legacy features + 6 Module C InvenEvaluator marginal-keep features = 45
    public static final int SELL_DIM = LEGACY_SELL_DIM_39 + 6;

    public static final int ITEM_VOCAB = ItemCatalog.get().size() + 1; // 0 = unknown/none, 1..size

    /** Precomputed summary of player's inventory & equipment for fast per-option encoding & guardrails. */
    public static final class StockSummary {
        final int[] exactCounts;
        final boolean hasBow, shootsArrows, shootsBolts, shootsShots;
        final float bowMult;
        final boolean hasLight, lightNeedsFuel, lightIsTorch, lightIsLantern, hasPermLight, isNecro;
        final float lightFuelTurns, totalLightTurns;
        final int filledEquip, emptyArmor, freeSlots;
        final int foodCnt, foodHiCnt, foodLoCnt;
        final int healCnt, lowTierHealCnt, midHighHealCnt, effectiveHealCnt, curePoisonCnt;
        final int phaseCnt, teleCnt, recallCnt, rmCurseCnt, idCnt, torchCnt, oilCnt, ownBookCnt;
        final boolean hasRodRecall;
        final long kitResMask, kitFlagMask;

        StockSummary(StoreScreen sc, GearItem[] eq, int race, int cls, int mhp) {
            ItemCatalog ic = ItemCatalog.get();
            InvenCatalog invCat = InvenCatalog.get();
            exactCounts = new int[ic.size()];
            int safeMhp = Math.max(15, mhp);
            int food = 0, foodHi = 0, foodLo = 0;
            int heal = 0, lowHeal = 0, midHighHeal = 0, effHeal = 0, curePois = 0;
            int phase = 0, tele = 0, recall = 0, rmCurse = 0, id = 0, torch = 0, oil = 0, ownBooks = 0;
            boolean rodRecall = false;
            for (InvEntry e : sc.inven) {
                if (e.itemId() < 0) continue;
                int cnt = e.stackCount();
                exactCounts[e.itemId()] += cnt;
                String t = ic.type(e.itemId());
                String name = ic.name(e.itemId());
                InvenCatalog.InvenDef def = invCat.def(e.itemId());
                if (t.equals("food") && !def.isHarmful()) {
                    food += cnt;
                    if (def.hasCap(InvenProps.CAP_FOOD_HI)) foodHi += cnt;
                    else foodLo += cnt;
                } else if (name.contains("Cure Light") || name.contains("Cure Serious")
                        || name.contains("Cure Critical") || name.contains("Healing")
                        || e.itemId() == invCat.idLife) {
                    heal += cnt;
                    if (e.itemId() == invCat.idClw || e.itemId() == invCat.idCsw) {
                        lowHeal += cnt;
                    } else {
                        midHighHeal += cnt;
                    }
                    float effHp = e.itemId() == invCat.idHealing ? (300f + 0.35f * safeMhp) : def.healHp();
                    if (effHp / safeMhp >= 0.15f) effHeal += cnt;
                } else if (name.equals("Scroll of Phase Door")) {
                    phase += cnt;
                } else if (name.equals("Scroll of Teleportation") || name.equals("Staff of Teleportation")) {
                    tele += cnt;
                } else if (name.equals("Scroll of Word of Recall") || name.equals("Rod of Recall")) {
                    recall += cnt;
                    if (e.itemId() == invCat.idRodRecall) {
                        rodRecall = true;
                    }
                } else if (name.contains("Remove Curse")) {
                    rmCurse += cnt;
                } else if (name.equals("Scroll of Identify Rune")) {
                    id += cnt;
                } else if (name.equals("Wooden Torch")) {
                    torch += cnt;
                } else if (t.equals("flask")) {
                    oil += cnt;
                }
                if (!def.isHarmful() && def.hasCap(InvenProps.CAP_CURE_POISON)) {
                    curePois += cnt;
                }
                if (ic.isClassBook(cls, e.itemId())) ownBooks++;
            }
            foodCnt = food;
            foodHiCnt = foodHi;
            foodLoCnt = foodLo;
            healCnt = heal;
            lowTierHealCnt = lowHeal;
            midHighHealCnt = midHighHeal;
            effectiveHealCnt = effHeal;
            curePoisonCnt = curePois;
            phaseCnt = phase;
            teleCnt = tele;
            recallCnt = recall;
            hasRodRecall = rodRecall;
            rmCurseCnt = rmCurse;
            idCnt = id;
            torchCnt = torch;
            oilCnt = oil;
            ownBookCnt = ownBooks;
            freeSlots = Math.max(0, StoreScreen.PACK_SLOTS - sc.inven.size());
            isNecro = cls == CombatCalc.CLASS_NECROMANCER;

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
            hasPermLight = hasLight && (((light.flags >>> noFuelBit) & 1L) != 0 || light.artId > 0);
            lightNeedsFuel = !isNecro && !hasPermLight;
            String lightRaw = hasLight ? light.raw.toLowerCase() : "";
            lightIsTorch = hasLight && lightRaw.contains("torch");
            lightIsLantern = hasLight && lightRaw.contains("lantern");
            lightFuelTurns = hasLight ? light.fuelTurns : 0f;
            if (hasPermLight) {
                totalLightTurns = 100_000f;
            } else if (lightIsLantern) {
                totalLightTurns = lightFuelTurns + oilCnt * 7500f;
            } else {
                totalLightTurns = lightFuelTurns + torchCnt * 5000f;
            }

            int filled = 0, emptyArm = 0;
            long rMask = CombatCalc.intrinsicResMask(race, cls);
            long fMask = CombatCalc.intrinsicFlagMask(race, cls, 1);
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

        StockSummary(StoreScreen sc, GearItem[] eq, int cls) {
            this(sc, eq, 0, cls, 50);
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
        StockSummary st = new StockSummary(sc, eq, c.race(), c.cls(), c.mhp());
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
        out[p++] = (st.hasLight && !st.hasPermLight) ? 1f : 0f; // preserve legacy col 24 semantics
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

        // 10 v2 tiered survival / pack features (appended after legacy 40)
        out[p++] = st.freeSlots / (float) StoreScreen.PACK_SLOTS;
        out[p++] = st.freeSlots == 0 ? 1f : 0f;
        out[p++] = Math.min(st.totalLightTurns / 15000f, 3f);
        out[p++] = Math.min(st.lowTierHealCnt / 10f, 3f);
        out[p++] = Math.min(st.midHighHealCnt / 10f, 3f);
        out[p++] = Math.min(st.curePoisonCnt / 5f, 3f);
        out[p++] = st.isNecro ? 1f : 0f;
        out[p++] = st.hasPermLight ? 1f : 0f;
        out[p++] = st.foodCnt == 0 ? 1f : 0f;
        out[p++] = (st.lightNeedsFuel && st.totalLightTurns < 3000f) ? 1f : 0f;
        return st;
    }

    /** Convenience overload without Module C score (sets inven score features to 0). */
    public static void encodeWare(Ware w, StoreScreen sc, GearItem[] eq, CharContext c, StockSummary st,
            float[] gearScores, float[] feats, int fOff, long[] ids, int idOff) {
        encodeWare(w, sc, eq, c, st, gearScores, Float.NaN, feats, fOff, ids, idOff);
    }

    /**
     * Encodes one store ware into {@code feats[fOff..fOff+WARE_DIM)} and 4 IDs
     * {@code (itemId+1, gearKindId, gearEgoId, gearArtId)} into {@code ids[idOff..idOff+4)}.
     * {@code gearScores} may be null and {@code invenMarginAdd} may be {@link Float#NaN}.
     */
    public static void encodeWare(Ware w, StoreScreen sc, GearItem[] eq, CharContext c, StockSummary st,
            float[] gearScores, float invenMarginAdd, float[] feats, int fOff, long[] ids, int idOff) {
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
        boolean matchLight = (isTorch && (st.lightIsTorch || !st.hasLight) && !st.isNecro && !st.hasPermLight)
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
        p += GearProps.NUM_SLOTS + 5 + 8;

        // 6 Module C InvenEvaluator marginal-add features (appended after legacy 47)
        if (!Float.isNaN(invenMarginAdd)) {
            feats[p++] = 1f;
            feats[p++] = clamp(invenMarginAdd / 6f, -3f, 3f);
            feats[p++] = invenMarginAdd > 0.0f ? 1f : 0f;
            feats[p++] = invenMarginAdd > 1.0f ? 1f : 0f;
            feats[p++] = invenMarginAdd < -0.5f ? 1f : 0f;
            feats[p++] = invenMarginAdd < -2.0f ? 1f : 0f;
        }

        ids[idOff] = w.itemId() >= 0 ? w.itemId() + 1 : 0;
        ids[idOff + 1] = w.gear() != null ? w.gear().kindId : 0;
        ids[idOff + 2] = w.gear() != null ? w.gear().egoId : 0;
        ids[idOff + 3] = w.gear() != null ? w.gear().artId : 0;
    }

    /** Convenience overload without Module C score (sets inven score features to 0). */
    public static void encodeSell(InvEntry e, StoreScreen sc, GearItem[] eq, CharContext c, StockSummary st,
            float[] gearScores, float[] feats, int fOff, long[] ids, int idOff) {
        encodeSell(e, sc, eq, c, st, gearScores, Float.NaN, feats, fOff, ids, idOff);
    }

    /** Encodes one inventory item for SELL into {@code feats[fOff..fOff+SELL_DIM)} and 4 IDs. */
    public static void encodeSell(InvEntry e, StoreScreen sc, GearItem[] eq, CharContext c, StockSummary st,
            float[] gearScores, float invenMarginKeep, float[] feats, int fOff, long[] ids, int idOff) {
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
        boolean matchLight = (isTorch && st.lightIsTorch && !st.isNecro && !st.hasPermLight)
                || (isOil && st.lightIsLantern && st.lightNeedsFuel);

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
        p += GearProps.NUM_SLOTS + 5 + 8;

        // 6 Module C InvenEvaluator marginal-keep features (appended after legacy 39)
        if (!Float.isNaN(invenMarginKeep)) {
            feats[p++] = 1f;
            feats[p++] = clamp(invenMarginKeep / 6f, -3f, 3f);
            feats[p++] = invenMarginKeep > 0.35f ? 1f : 0f;
            feats[p++] = invenMarginKeep > 1.5f ? 1f : 0f;
            feats[p++] = invenMarginKeep < -0.5f ? 1f : 0f;
            feats[p++] = invenMarginKeep < -2.0f ? 1f : 0f;
        }

        ids[idOff] = e.itemId() >= 0 ? e.itemId() + 1 : 0;
        ids[idOff + 1] = e.gear() != null ? e.gear().kindId : 0;
        ids[idOff + 2] = e.gear() != null ? e.gear().egoId : 0;
        ids[idOff + 3] = e.gear() != null ? e.gear().artId : 0;
    }

    /** Builds a {@link PackState} from a parsed {@link StoreScreen}, equipment, and character context. */
    public static PackState buildPackState(StoreScreen sc, GearItem[] eq, CharContext ctx,
            long spellCapMask, int statusMask) {
        InvenCatalog ic = InvenCatalog.get();
        List<InvenItem> pack = new ArrayList<>(sc.inven.size());
        for (InvEntry e : sc.inven) {
            InvenItem it = ic.parse(e.rawDesc());
            if (it.present) {
                pack.add(it);
            } else {
                pack.add(InvenItem.EMPTY);
            }
        }
        int qSlots = (sc.quiverArrows > 0 ? (sc.quiverArrows + 39) / 40 : 0)
                + (sc.quiverBolts > 0 ? (sc.quiverBolts + 39) / 40 : 0)
                + (sc.quiverShots > 0 ? (sc.quiverShots + 39) / 40 : 0);
        EquipSummary eqSum = InvenCatalog.summarizeEquip(eq, ctx);
        return new PackState(ctx, eqSum, pack, sc.quiverArrows, sc.quiverBolts, sc.quiverShots, qSlots,
                spellCapMask, statusMask);
    }

    /**
     * Computes Module C {@link InvenEvaluator} marginal-add scores {@code U(+1 unit | packState)}
     * for all managed wares in a single batched forward pass. Non-managed entries receive {@link Float#NaN}.
     */
    public static float[] scoreInvenWares(List<Ware> wares, PackState packState, InvenEvaluator invenEval) {
        float[] out = new float[wares.size()];
        Arrays.fill(out, Float.NaN);
        if (invenEval == null || wares.isEmpty()) return out;
        InvenCatalog ic = InvenCatalog.get();
        List<InvenItem> cands = new ArrayList<>(wares.size());
        int[] idxMap = new int[wares.size()];
        int n = 0;
        for (int i = 0; i < wares.size(); i++) {
            InvenItem it = ic.parse(wares.get(i).rawDesc());
            if (it.isManagedCandidate()) {
                cands.add(it.singleUnit());
                idxMap[n++] = i;
            }
        }
        if (n == 0) return out;
        float[] scores = invenEval.scoreMarginalAdd(packState, cands);
        for (int j = 0; j < n; j++) {
            out[idxMap[j]] = scores[j];
        }
        return out;
    }

    /**
     * Computes Module C {@link InvenEvaluator} marginal-keep scores {@code U(keep last 1 unit | Pack_{-1})}
     * for all managed inventory entries in a single batched forward pass. Non-managed entries receive {@link Float#NaN}.
     */
    public static float[] scoreInvenSells(List<InvEntry> inven, PackState packState, InvenEvaluator invenEval) {
        float[] out = new float[inven.size()];
        Arrays.fill(out, Float.NaN);
        if (invenEval == null || inven.isEmpty() || packState.packItems.isEmpty()) return out;
        boolean any = false;
        for (InvenItem it : packState.packItems) {
            if (it.isManagedCandidate()) {
                any = true;
                break;
            }
        }
        if (!any) return out;
        float[] scores = invenEval.scorePackKeep(packState);
        int lim = Math.min(inven.size(), Math.min(scores.length, packState.packItems.size()));
        for (int i = 0; i < lim; i++) {
            if (packState.packItems.get(i).isManagedCandidate()) {
                out[i] = scores[i];
            }
        }
        return out;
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
