package angband.training.store;

import angband.training.MpsAutoreleasePool;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;
import angband.training.gear.GearEvaluator;
import angband.training.gear.GearProps;
import angband.training.inven.InvenCatalog;
import angband.training.inven.InvenEvaluator;
import angband.training.inven.InvenFeatureEncoder.PackState;
import angband.training.inven.InvenProps;
import angband.training.store.StoreFeatureEncoder.StockSummary;
import angband.training.store.StoreScreen.InvEntry;
import angband.training.store.StoreScreen.Ware;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Runtime wrapper around a trained {@link StorePolicy} (Module B) for deciding {@code BUY(ware)},
 * {@code SELL(inven)}, or {@code LEAVE} inside Angband stores, with optional Module C
 * ({@link InvenEvaluator}) pack equilibrium &amp; {@link TownMemory} cross-store survival guards.
 */
public final class StoreController implements AutoCloseable {

    public enum Action { BUY, SELL, LEAVE }

    public record Decision(Action action, int index, char letter, String desc, int price, float prob) {
        @Override
        public String toString() {
            return switch (action) {
                case BUY -> String.format("BUY (%c) %s [%d AU] (p=%.2f)", letter, desc, price, prob);
                case SELL -> String.format("SELL (%c) %s (p=%.2f)", letter, desc, prob);
                case LEAVE -> String.format("LEAVE (p=%.2f)", prob);
            };
        }
    }

    /** Marginal keep-utility threshold above which an inventory item is protected from being sold. */
    public static final float PROTECT_SELL_KEEP_SCORE = 0.35f;

    private final Model model;
    private final StorePolicy policy;
    private final ParameterStore ps;
    private final Device dev;

    public StoreController(Model model, Device dev) {
        this.model = model;
        this.policy = (StorePolicy) model.getBlock();
        this.dev = dev;
        this.ps = new ParameterStore(model.getNDManager(), false);
    }

    public Device device() {
        return dev;
    }

    public StorePolicy policy() {
        return policy;
    }

    /** Loads a store-model run dir's latest checkpoint or a specific {@code store-NNNN.params} file. */
    public static StoreController load(Path path, Device dev) throws Exception {
        Model model = Model.newInstance("store", dev);
        model.setBlock(new StorePolicy());
        if (Files.isDirectory(path)) {
            long epoch = latestEpoch(path);
            model.load(path, "store", Map.of("epoch", String.valueOf(epoch)));
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) throw new IllegalArgumentException("expected a run dir or store-NNNN.params: " + path);
            model.load(path.toAbsolutePath().getParent(), m.group(1), Map.of("epoch", m.group(2)));
        }
        return new StoreController(model, dev);
    }

    public static long latestEpoch(Path dir) throws IOException {
        Pattern p = Pattern.compile("store-(\\d+)\\.params");
        try (Stream<Path> s = Files.list(dir)) {
            return s.map(f -> p.matcher(f.getFileName().toString()))
                    .filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1)))
                    .max()
                    .orElseThrow(() -> new IllegalArgumentException("no store-*.params in " + dir));
        }
    }

    /** Picks the highest-probability legal action ({@code BUY}, {@code SELL}, or {@code LEAVE}). */
    public Decision choose(StoreScreen sc, GearItem[] eq, CharContext ctx, GearEvaluator gearEval) {
        return choose(sc, eq, ctx, gearEval, null, null, 0L, 0, 0f);
    }

    /**
     * Picks the best legal store action; {@code leaveBias} adds to the {@code LEAVE} logit
     * (positive = leave more readily, negative = buy/sell more readily).
     */
    public Decision choose(StoreScreen sc, GearItem[] eq, CharContext ctx,
            GearEvaluator gearEval, float leaveBias) {
        return choose(sc, eq, ctx, gearEval, null, null, 0L, 0, leaveBias);
    }

    /**
     * Full v2 store decision using Module A ({@link GearEvaluator}), Module C ({@link InvenEvaluator}),
     * and {@link TownMemory} cross-store gold reserves / anti-ping-pong / equilibrium guardrails.
     */
    public synchronized Decision choose(StoreScreen sc, GearItem[] eq, CharContext ctx,
            GearEvaluator gearEval, InvenEvaluator invenEval, TownMemory townMem,
            long spellCapMask, int statusMask, float leaveBias) {
        int CD = StoreFeatureEncoder.CTX_DIM;
        int W = StoreFeatureEncoder.MAX_WARES, WD = StoreFeatureEncoder.WARE_DIM;
        int M = StoreFeatureEncoder.MAX_INVEN, SD = StoreFeatureEncoder.SELL_DIM;

        boolean[] legalBuy = sc.legalBuys(ctx.au());
        boolean[] legalSell = sc.legalSells(ctx.cls());

        float[] ctxF = new float[CD];
        StockSummary st = StoreFeatureEncoder.encodeContext(sc, eq, ctx, ctxF, 0);

        float[][] wGear = StoreFeatureEncoder.scoreGearEntries(sc.wares, eq, ctx, gearEval, true);
        float[][] sGear = StoreFeatureEncoder.scoreGearEntries(sc.inven, eq, ctx, gearEval, false);

        PackState packState = invenEval != null
                ? StoreFeatureEncoder.buildPackState(sc, eq, ctx, spellCapMask, statusMask)
                : null;
        float[] wInven = StoreFeatureEncoder.scoreInvenWares(sc.wares, packState, invenEval);
        float[] sInven = StoreFeatureEncoder.scoreInvenSells(sc.inven, packState, invenEval);

        boolean useGuards = invenEval != null || townMem != null;
        if (useGuards) {
            applyEquilibriumGuards(sc, ctx, st, wGear, sGear, wInven, sInven,
                    townMem, spellCapMask, statusMask, legalBuy, legalSell);
        }

        boolean anyLegal = false;
        for (boolean b : legalBuy) anyLegal |= b;
        for (boolean b : legalSell) anyLegal |= b;
        if (!anyLegal) return new Decision(Action.LEAVE, -1, (char) 0, "", 0, 1.0f);

        float[] wareF = new float[W * WD], wareMask = new float[W];
        long[] wareIds = new long[W * 4];
        for (int w = 0; w < sc.wares.size(); w++) {
            StoreFeatureEncoder.encodeWare(sc.wares.get(w), sc, eq, ctx, st, wGear[w], wInven[w],
                    wareF, w * WD, wareIds, w * 4);
            wareMask[w] = legalBuy[w] ? 1f : 0f;
        }

        float[] sellF = new float[M * SD], sellMask = new float[M];
        long[] sellIds = new long[M * 4];
        for (int s = 0; s < sc.inven.size(); s++) {
            StoreFeatureEncoder.encodeSell(sc.inven.get(s), sc, eq, ctx, st, sGear[s], sInven[s],
                    sellF, s * SD, sellIds, s * 4);
            sellMask[s] = legalSell[s] ? 1f : 0f;
        }

        float[] logits;
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDList in = new NDList(
                    sub.create(ctxF, new Shape(1, CD)),
                    sub.create(new long[] {sc.storeType}, new Shape(1)),
                    sub.create(new long[] {StoreFeatureEncoder.clampRace(ctx.race())}, new Shape(1)),
                    sub.create(new long[] {StoreFeatureEncoder.clampClass(ctx.cls())}, new Shape(1)),
                    sub.create(wareF, new Shape(1, W, WD)),
                    sub.create(wareIds, new Shape(1, W, 4)),
                    sub.create(wareMask, new Shape(1, W)),
                    sub.create(sellF, new Shape(1, M, SD)),
                    sub.create(sellIds, new Shape(1, M, 4)),
                    sub.create(sellMask, new Shape(1, M)));
            NDArray out = policy.forward(ps, in, false).singletonOrThrow().squeeze(0);
            logits = out.toFloatArray();
        }
        logits[StoreFeatureEncoder.LEAVE_ACTION] += leaveBias;

        // Re-enforce strict legality on the CPU side and compute softmax probability
        int best = StoreFeatureEncoder.LEAVE_ACTION;
        float max = logits[best];
        for (int w = 0; w < sc.wares.size(); w++) {
            if (!legalBuy[w]) { logits[w] = Float.NEGATIVE_INFINITY; continue; }
            if (logits[w] > max) { max = logits[w]; best = w; }
        }
        for (int w = sc.wares.size(); w < W; w++) logits[w] = Float.NEGATIVE_INFINITY;
        for (int s = 0; s < sc.inven.size(); s++) {
            int idx = W + s;
            if (!legalSell[s]) { logits[idx] = Float.NEGATIVE_INFINITY; continue; }
            if (logits[idx] > max) { max = logits[idx]; best = idx; }
        }
        for (int s = sc.inven.size(); s < M; s++) logits[W + s] = Float.NEGATIVE_INFINITY;

        // Mandatory survival override: never LEAVE General Store / Alchemy empty-handed on core survival deficits
        if (useGuards && best == StoreFeatureEncoder.LEAVE_ACTION) {
            int forcedWare = mandatorySurvivalBuyOverride(sc, ctx, st, legalBuy, spellCapMask);
            if (forcedWare >= 0) {
                Ware w = sc.wares.get(forcedWare);
                return new Decision(Action.BUY, forcedWare, w.letter(), w.rawDesc(), w.price(), 1.0f);
            }
        }

        double sum = 0;
        for (float l : logits) if (l > -1e3f) sum += Math.exp(l - max);
        float prob = (float) (1.0 / Math.max(1e-9, sum));

        if (best == StoreFeatureEncoder.LEAVE_ACTION) {
            return new Decision(Action.LEAVE, -1, (char) 0, "", 0, prob);
        } else if (best < W) {
            Ware w = sc.wares.get(best);
            return new Decision(Action.BUY, best, w.letter(), w.rawDesc(), w.price(), prob);
        } else {
            int sIdx = best - W;
            InvEntry e = sc.inven.get(sIdx);
            return new Decision(Action.SELL, sIdx, e.letter(), e.rawDesc(), 0, prob);
        }
    }

    /**
     * Applies deterministic pack-equilibrium, cross-store gold reserve, essential-stock protection,
     * and anti-ping-pong guards to {@code legalBuy} and {@code legalSell}.
     */
    static void applyEquilibriumGuards(
            StoreScreen sc,
            CharContext ctx,
            StockSummary st,
            float[][] wGear,
            float[][] sGear,
            float[] wInven,
            float[] sInven,
            TownMemory townMem,
            long spellCapMask,
            int statusMask,
            boolean[] legalBuy,
            boolean[] legalSell) {
        int goldReserve = townMem != null
                ? townMem.survivalGoldReserve(sc.storeType, st, ctx, spellCapMask)
                : 0;
        int majorReserve = townMem != null
                ? townMem.rememberedMajorGearReserve(sc.storeType, st, ctx)
                : 0;

        InvenCatalog invCat = InvenCatalog.get();
        for (int i = 0; i < sc.wares.size(); i++) {
            if (!legalBuy[i]) continue;
            Ware w = sc.wares.get(i);
            // 1. Never buy back an item just sold in the same town trip
            if (townMem != null && townMem.wasSoldInTown(w.itemId())) {
                legalBuy[i] = false;
                continue;
            }
            boolean mandatory = TownMemory.isMandatorySurvivalWare(w, st, ctx, spellCapMask);
            boolean isManagedInven = wInven != null && i < wInven.length && !Float.isNaN(wInven[i]);
            InvenCatalog.InvenDef wDef = w.itemId() >= 0 ? invCat.def(w.itemId()) : null;
            boolean isAmmo = wDef != null && wDef.ammoType() != 0;

            // 2. Hard practical ceilings against repeated identical buys (torches, oil, food, duplicate wearables)
            if (w.itemId() == invCat.idTorch && st.torchCnt >= 5) {
                legalBuy[i] = false;
                continue;
            }
            if (w.itemId() == invCat.idFlaskOil && st.oilCnt >= 5) {
                legalBuy[i] = false;
                continue;
            }
            if (wDef != null && !wDef.isHarmful() && !wDef.hasCap(InvenProps.CAP_STAT_GAIN)
                    && (wDef.hasCap(InvenProps.CAP_FOOD_HI) || wDef.hasCap(InvenProps.CAP_FOOD_LO))
                    && st.foodCnt >= 6) {
                legalBuy[i] = false;
                continue;
            }
            if (townMem != null && !isAmmo && townMem.boughtCountInTown(w.itemId()) >= 4) {
                legalBuy[i] = false;
                continue;
            }

            // 3. Pack equilibrium saturation guard (Module C) and wearable anti-duplicate guard (Module A)
            if (isManagedInven) {
                if (wInven[i] <= 0.0f && !mandatory) {
                    legalBuy[i] = false;
                    continue;
                }
            } else if (w.gear() != null) {
                GearItem wg = w.gear();
                int maxPerSlot = wg.slot == GearProps.SLOT_RING ? 2 : 1;
                if (townMem != null && townMem.boughtWearableSlotCount(wg.slot) >= maxPerSlot) {
                    legalBuy[i] = false;
                    continue;
                }
                if (wGear != null && i < wGear.length && wGear[i] != null) {
                    // Never buy a known wearable that does not beat what is currently equipped
                    if (wGear[i][2] <= 0.0f) {
                        legalBuy[i] = false;
                        continue;
                    }
                    // Never buy a second wearable for a non-ring slot if pack already holds an equal/better one
                    if (wg.slot != GearProps.SLOT_RING && sGear != null) {
                        boolean packHasBetter = false;
                        for (int k = 0; k < sc.inven.size() && k < sGear.length; k++) {
                            GearItem pg = sc.inven.get(k).gear();
                            if (pg != null && pg.present && pg.slot == wg.slot
                                    && sGear[k] != null && sGear[k][0] >= wGear[i][0] - 0.25f) {
                                packHasBetter = true;
                                break;
                            }
                        }
                        if (packHasBetter) {
                            legalBuy[i] = false;
                            continue;
                        }
                    }
                }
            }
            // 4. Cross-store survival gold reserve guard
            if (!mandatory && goldReserve > 0 && ctx.au() - w.price() < goldReserve) {
                legalBuy[i] = false;
                continue;
            }
            // 5. Remembered major survival gear reserve (do not spend last gold on minor tweaks)
            if (!mandatory && majorReserve > 0 && ctx.au() - w.price() < majorReserve) {
                boolean isMajorSelf = wGear != null && i < wGear.length && wGear[i] != null && wGear[i][2] >= 3.0f;
                if (!isMajorSelf) {
                    legalBuy[i] = false;
                }
            }
        }

        // Starving & broke exception: allow liquidating stock to afford a 3 AU ration if 0 food & < 5 AU
        boolean starvingBroke = st.foodCnt == 0
                && ctx.au() < 5
                && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_REMOVE_HUNGER)
                && (statusMask & InvenProps.ST_HUNGRY) != 0;

        for (int i = 0; i < sc.inven.size(); i++) {
            if (!legalSell[i]) continue;
            InvEntry e = sc.inven.get(i);
            // 1. Never sell an item just bought in the same town trip
            if (townMem != null && townMem.wasBoughtInTown(e.itemId())) {
                legalSell[i] = false;
                continue;
            }
            if (starvingBroke) continue;
            // 2. Never sell an item whose marginal keep utility is clearly positive (Module C)
            if (sInven != null && i < sInven.length && !Float.isNaN(sInven[i])
                    && sInven[i] > PROTECT_SELL_KEEP_SCORE) {
                legalSell[i] = false;
                continue;
            }
            // 3. Never sell a known wearable in pack that is an upgrade over currently equipped gear
            if (e.gear() != null && sGear != null && i < sGear.length && sGear[i] != null && sGear[i][2] > 0.25f) {
                legalSell[i] = false;
                continue;
            }
            // 4. Deterministic essential-survival sell floor
            if (isEssentialToKeep(e, st, ctx, spellCapMask)) {
                legalSell[i] = false;
            }
        }
    }

    /** Deterministic survival floor protecting core consumables/fuel from being sold below minimums. */
    static boolean isEssentialToKeep(InvEntry e, StockSummary st, CharContext ctx, long spellCapMask) {
        if (e == null || e.itemId() < 0) return false;
        InvenCatalog ic = InvenCatalog.get();
        int id = e.itemId();
        InvenCatalog.InvenDef def = ic.def(id);
        if (def.isHarmful()) return false;

        if (!InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_REMOVE_HUNGER)
                && st.foodCnt <= 3 && (def.hasCap(InvenProps.CAP_FOOD_HI) || def.hasCap(InvenProps.CAP_FOOD_LO))) {
            return true;
        }
        if (st.lightNeedsFuel && st.totalLightTurns <= 5000f) {
            if (id == ic.idTorch && (st.lightIsTorch || !st.hasLight)) return true;
            if (id == ic.idFlaskOil && st.lightIsLantern) return true;
        }
        if (!InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_HEAL_BIG) && def.isHeal()) {
            int mhp = Math.max(15, ctx.mhp());
            float effHp = id == ic.idHealing ? (300f + 0.35f * mhp) : def.healHp();
            if (effHp / mhp >= 0.15f && st.effectiveHealCnt <= 5) {
                return true;
            }
        }
        int poisIdx = GearProps.elemIndex("POIS");
        boolean hasRPois = poisIdx >= 0 && ((st.kitResMask >>> poisIdx) & 1L) != 0L;
        if (!hasRPois && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_CURE_POISON)
                && st.curePoisonCnt <= 2 && def.hasCap(InvenProps.CAP_CURE_POISON)) {
            return true;
        }
        boolean hasSpellEscape = InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_PHASE_DOOR)
                || InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_TELEPORT);
        if (!hasSpellEscape && (st.phaseCnt + st.teleCnt) <= 4
                && (def.hasCap(InvenProps.CAP_PHASE_DOOR) || def.hasCap(InvenProps.CAP_TELEPORT))) {
            return true;
        }
        if (ctx.maxDepth() >= TownMemory.MIN_RECALL_DEPTH && !st.hasRodRecall
                && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_RECALL)
                && st.recallCnt <= 2 && def.hasCap(InvenProps.CAP_RECALL)) {
            return true;
        }
        return false;
    }

    /**
     * When inside General Store or Alchemy Shop and {@link StorePolicy} chose {@code LEAVE}, returns
     * the ware index of an affordable mandatory survival item if the player is below minimum stock;
     * otherwise returns {@code -1}.
     */
    static int mandatorySurvivalBuyOverride(StoreScreen sc, CharContext ctx, StockSummary st,
            boolean[] legalBuy, long spellCapMask) {
        InvenCatalog ic = InvenCatalog.get();
        if (sc.storeType == StoreScreen.STORE_GENERAL) {
            // 1. Food minimum: >= 3 rations (unless Remove Hunger spell)
            if (!InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_REMOVE_HUNGER) && st.foodCnt < 3) {
                int best = -1;
                for (int i = 0; i < sc.wares.size(); i++) {
                    if (!legalBuy[i]) continue;
                    Ware w = sc.wares.get(i);
                    if (w.itemId() < 0) continue;
                    InvenCatalog.InvenDef def = ic.def(w.itemId());
                    if (!def.isHarmful() && def.hasCap(InvenProps.CAP_FOOD_HI)) {
                        if (best < 0 || w.price() < sc.wares.get(best).price()) best = i;
                    }
                }
                if (best >= 0) return best;
            }
            // 2. Fuel minimum: >= 3000 light turns when needing fuel
            if (st.lightNeedsFuel && st.totalLightTurns < 3000f) {
                int targetId = st.lightIsLantern ? ic.idFlaskOil : ic.idTorch;
                for (int i = 0; i < sc.wares.size(); i++) {
                    if (legalBuy[i] && sc.wares.get(i).itemId() == targetId) {
                        return i;
                    }
                }
            }
        } else if (sc.storeType == StoreScreen.STORE_ALCHEMY) {
            // 1. Round-trip Recall pair at maxDepth >= 2 while holding < 2 recalls and no Rod/Spell of Recall
            if (ctx.maxDepth() >= TownMemory.MIN_RECALL_DEPTH && st.recallCnt < 2 && !st.hasRodRecall
                    && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_RECALL)) {
                for (int i = 0; i < sc.wares.size(); i++) {
                    if (legalBuy[i] && sc.wares.get(i).itemId() == ic.idScrollRecall) return i;
                }
            }
            // 2. Phase Door / Teleport when holding 0 escapes
            boolean hasSpellEscape = InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_PHASE_DOOR)
                    || InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_TELEPORT);
            if ((ctx.clvl() >= 2 || ctx.maxDepth() >= 1) && (st.phaseCnt + st.teleCnt) == 0 && !hasSpellEscape) {
                int phaseIdx = -1, teleIdx = -1;
                for (int i = 0; i < sc.wares.size(); i++) {
                    if (!legalBuy[i]) continue;
                    int id = sc.wares.get(i).itemId();
                    if (id == ic.idScrollPhase && phaseIdx < 0) phaseIdx = i;
                    else if (id == ic.idScrollTeleport && teleIdx < 0) teleIdx = i;
                }
                if (phaseIdx >= 0) return phaseIdx;
                if (teleIdx >= 0) return teleIdx;
            }
            // 3. Effective heal when holding 0 effective heals
            if (st.effectiveHealCnt == 0 && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_HEAL_BIG)) {
                int mhp = Math.max(15, ctx.mhp());
                int bestHeal = -1;
                float bestHp = 0f;
                for (int i = 0; i < sc.wares.size(); i++) {
                    if (!legalBuy[i]) continue;
                    Ware w = sc.wares.get(i);
                    if (w.itemId() < 0) continue;
                    InvenCatalog.InvenDef def = ic.def(w.itemId());
                    if (!def.isHeal() || def.isHarmful()) continue;
                    float effHp = w.itemId() == ic.idHealing ? (300f + 0.35f * mhp) : def.healHp();
                    if (effHp / mhp >= 0.15f && w.price() <= Math.max(25, ctx.au() / 2)) {
                        if (bestHeal < 0 || effHp > bestHp) {
                            bestHeal = i;
                            bestHp = effHp;
                        }
                    }
                }
                if (bestHeal >= 0) return bestHeal;
            }
            // 4. Poison cure when holding 0 cures, no rPois, and no Cure Poison spell
            // (mirrors TownMemory.isMandatorySurvivalWare #4; closes the ~84% NO_POISON_CURE leak)
            int poisIdx = GearProps.elemIndex("POIS");
            boolean hasRPois = poisIdx >= 0 && ((st.kitResMask >>> poisIdx) & 1L) != 0L;
            if (!hasRPois && !InvenProps.hasSpellCap(spellCapMask, InvenProps.SP_CURE_POISON)
                    && st.curePoisonCnt == 0) {
                int best = -1;
                for (int i = 0; i < sc.wares.size(); i++) {
                    if (!legalBuy[i]) continue;
                    Ware w = sc.wares.get(i);
                    if (w.itemId() < 0) continue;
                    InvenCatalog.InvenDef def = ic.def(w.itemId());
                    boolean affordableCure = w.itemId() == ic.idNeutralizePoison
                            || w.price() <= Math.max(100, ctx.au() / 2);
                    if (!def.isHarmful() && def.hasCap(InvenProps.CAP_CURE_POISON) && affordableCure
                            && (best < 0 || w.price() < sc.wares.get(best).price())) {
                        best = i;
                    }
                }
                if (best >= 0) return best;
            }
        }
        return -1;
    }

    @Override
    public void close() {
        model.close();
    }
}
