package angband.training.gear;

import angband.training.Snapshot;
import angband.training.gear.GearCatalog.CharContext;
import angband.training.gear.GearCatalog.GearItem;

import ai.djl.Device;
import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.training.ParameterStore;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Runtime wrapper around a trained {@link GearScorer} for scoring candidate wearable items
 * against a character's current {@link Snapshot} (or explicit equipment + character context).
 * Thread-safe via synchronization around DJL inference.
 */
public final class GearEvaluator implements AutoCloseable {

    private final Model model;
    private final GearScorer scorer;
    private final ParameterStore ps;
    private final Device dev;

    public GearEvaluator(Model model, Device dev) {
        this.model = model;
        this.scorer = (GearScorer) model.getBlock();
        this.dev = dev;
        this.ps = new ParameterStore(model.getNDManager(), false);
    }

    /** Loads a gear-model run directory's latest checkpoint, or a specific {@code gear-NNNN.params} file. */
    public static GearEvaluator load(Path path, Device dev) throws Exception {
        Model model = Model.newInstance("gear", dev);
        model.setBlock(new GearScorer());
        if (Files.isDirectory(path)) {
            long epoch = latestEpoch(path);
            model.load(path, "gear", Map.of("epoch", String.valueOf(epoch)));
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) throw new IllegalArgumentException("expected a run dir or gear-NNNN.params: " + path);
            model.load(path.toAbsolutePath().getParent(), m.group(1), Map.of("epoch", m.group(2)));
        }
        return new GearEvaluator(model, dev);
    }

    public static long latestEpoch(Path dir) throws IOException {
        Pattern p = Pattern.compile("gear-(\\d+)\\.params");
        try (Stream<Path> s = Files.list(dir)) {
            return s.map(f -> p.matcher(f.getFileName().toString()))
                    .filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1)))
                    .max()
                    .orElseThrow(() -> new IllegalArgumentException("no gear-*.params in " + dir));
        }
    }

    /**
     * Scores a list of candidate items for physical equipment slot {@code eqSlot} (0..11) in the
     * context of the character and the other 11 equipped items in {@code equip12}.
     */
    public synchronized float[] scoreSlot(CharContext ctx, GearItem[] equip12, int eqSlot, List<GearItem> candidates) {
        int n = candidates.size();
        if (n == 0) return new float[0];
        int slot = GearProps.EQUIP_TO_SLOT[eqSlot];
        GearItem[] other = GearFeatureEncoder.otherEquip(equip12, eqSlot);

        float[] otherFeats = new float[GearFeatureEncoder.NUM_OTHER * GearFeatureEncoder.ITEM_DIM];
        long[] otherIds = new long[GearFeatureEncoder.NUM_OTHER * 3];
        for (int j = 0; j < GearFeatureEncoder.NUM_OTHER; j++) {
            GearFeatureEncoder.encodeItem(other[j], otherFeats, j * GearFeatureEncoder.ITEM_DIM);
            GearFeatureEncoder.encodeItemIds(other[j], otherIds, j * 3);
        }
        float[] kitAgg = new float[GearFeatureEncoder.KIT_AGG_DIM];
        long[] kitState = new long[3];
        GearFeatureEncoder.encodeKitAgg(other, kitAgg, 0, kitState);

        float[] charFeats = new float[GearFeatureEncoder.CHAR_DIM];
        GearFeatureEncoder.encodeChar(ctx, slot, charFeats, 0);

        float[] candFeats = new float[n * GearFeatureEncoder.ITEM_DIM];
        long[] candIds = new long[n * 3];
        float[] candInteract = new float[n * GearFeatureEncoder.INTERACT_DIM];
        for (int i = 0; i < n; i++) {
            GearItem c = candidates.get(i);
            GearFeatureEncoder.encodeItem(c, candFeats, i * GearFeatureEncoder.ITEM_DIM);
            GearFeatureEncoder.encodeItemIds(c, candIds, i * 3);
            GearFeatureEncoder.encodeInteract(c, kitState, candInteract, i * GearFeatureEncoder.INTERACT_DIM);
        }

        try (NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDArray ctxEmb = scorer.encodeContext(ps,
                    sub.create(otherFeats, new Shape(1, GearFeatureEncoder.NUM_OTHER, GearFeatureEncoder.ITEM_DIM)),
                    sub.create(otherIds, new Shape(1, GearFeatureEncoder.NUM_OTHER, 3)),
                    sub.create(kitAgg, new Shape(1, GearFeatureEncoder.KIT_AGG_DIM)),
                    sub.create(charFeats, new Shape(1, GearFeatureEncoder.CHAR_DIM)),
                    sub.create(new long[] {GearFeatureEncoder.clampRace(ctx.race())}, new Shape(1)),
                    sub.create(new long[] {GearFeatureEncoder.clampClass(ctx.cls())}, new Shape(1)),
                    false);
            NDArray ctxRep = n == 1 ? ctxEmb : ctxEmb.repeat(0, n);
            NDArray scores = scorer.scoreCandidates(ps,
                    sub.create(candFeats, new Shape(n, GearFeatureEncoder.ITEM_DIM)),
                    sub.create(candIds, new Shape(n, 3)),
                    sub.create(candInteract, new Shape(n, GearFeatureEncoder.INTERACT_DIM)),
                    ctxRep, false);
            return scores.toFloatArray();
        }
    }

    /** Convenience overload reading equipment and character context directly from {@code s}. */
    public float[] scoreSlot(Snapshot s, int eqSlot, List<GearItem> candidates) {
        return scoreSlot(GearCatalog.parseCharContext(s), GearCatalog.get().parseEquipment(s), eqSlot, candidates);
    }

    /**
     * Evaluates {@code candidate} against what is currently worn in its slot. For rings, checks
     * both ring slots (right & left) and returns the best upgrade slot and score delta
     * {@code V(candidate) - V(currentlyEquipped)}.
     */
    public UpgradeResult evaluateUpgrade(Snapshot s, GearItem candidate) {
        CharContext ctx = GearCatalog.parseCharContext(s);
        GearItem[] eq = GearCatalog.get().parseEquipment(s);
        return evaluateUpgrade(ctx, eq, candidate);
    }

    public UpgradeResult evaluateUpgrade(CharContext ctx, GearItem[] eq, GearItem candidate) {
        if (candidate.slot != GearProps.SLOT_RING) {
            int eqSlot = GearProps.primaryEquipSlot(candidate.slot);
            float[] sc = scoreSlot(ctx, eq, eqSlot, List.of(candidate, eq[eqSlot]));
            return new UpgradeResult(eqSlot, sc[0], sc[1], sc[0] - sc[1]);
        }
        float[] scR = scoreSlot(ctx, eq, GearProps.EQ_RIGHT, List.of(candidate, eq[GearProps.EQ_RIGHT]));
        float[] scL = scoreSlot(ctx, eq, GearProps.EQ_LEFT, List.of(candidate, eq[GearProps.EQ_LEFT]));
        float dR = scR[0] - scR[1], dL = scL[0] - scL[1];
        return dR >= dL
                ? new UpgradeResult(GearProps.EQ_RIGHT, scR[0], scR[1], dR)
                : new UpgradeResult(GearProps.EQ_LEFT, scL[0], scL[1], dL);
    }

    public record UpgradeResult(int eqSlot, float newScore, float oldScore, float delta) {}

    @Override
    public void close() {
        model.close();
    }
}
