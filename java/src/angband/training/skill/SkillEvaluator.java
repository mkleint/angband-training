package angband.training.skill;

import angband.training.MpsAutoreleasePool;
import angband.training.nav.NavSkill;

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
import java.util.Arrays;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Thread-safe CPU/MPS runtime wrapper around a trained {@link SkillPolicy} checkpoint.
 */
public final class SkillEvaluator implements AutoCloseable {

    private final Model model;
    private final SkillPolicy policy;
    private final ParameterStore ps;
    private final Device dev;

    public SkillEvaluator(Model model, Device dev) {
        this.model = model;
        this.policy = (SkillPolicy) model.getBlock();
        this.dev = dev;
        this.ps = new ParameterStore(model.getNDManager(), false);
    }

    public Device device() {
        return dev;
    }

    public SkillPolicy policy() {
        return policy;
    }

    /** Loads a skill-model run directory's latest/best checkpoint, or a specific {@code skill-NNNN.params} file. */
    public static SkillEvaluator load(Path path, Device dev) throws Exception {
        Model model = Model.newInstance("skill", dev);
        model.setBlock(new SkillPolicy());
        if (Files.isDirectory(path)) {
            long epoch = latestEpoch(path);
            model.load(path, "skill", Map.of("epoch", String.valueOf(epoch)));
        } else {
            Matcher m = Pattern.compile("(.+)-(\\d+)\\.params").matcher(path.getFileName().toString());
            if (!m.matches()) {
                throw new IllegalArgumentException("expected a run dir or skill-NNNN.params: " + path);
            }
            model.load(path.toAbsolutePath().getParent(), m.group(1), Map.of("epoch", m.group(2)));
        }
        return new SkillEvaluator(model, dev);
    }

    public static long latestEpoch(Path dir) throws IOException {
        Pattern p = Pattern.compile("skill-(\\d+)\\.params");
        try (Stream<Path> s = Files.list(dir)) {
            return s.map(f -> p.matcher(f.getFileName().toString()))
                    .filter(Matcher::matches)
                    .mapToLong(m -> Long.parseLong(m.group(1)))
                    .max()
                    .orElseThrow(() -> new IllegalArgumentException("no skill-*.params in " + dir));
        }
    }

    /** Returns masked logits {@code float[NavSkill.NUM_SKILLS]} for a single encoded decision. */
    public synchronized float[] predictLogits(float[] feats, int raceId, int classId, boolean[] legalMask) {
        int expectedDim = policy.featDim();
        if (feats == null || feats.length < expectedDim) {
            throw new IllegalArgumentException("expected feats length >= " + expectedDim
                    + ", got " + (feats == null ? "null" : feats.length));
        }
        float[] inputFeats = (feats.length == expectedDim) ? feats : Arrays.copyOf(feats, expectedDim);
        float[] maskF = new float[NavSkill.NUM_SKILLS];
        if (legalMask != null) {
            for (int i = 0; i < NavSkill.NUM_SKILLS && i < legalMask.length; i++) {
                maskF[i] = legalMask[i] ? 1f : 0f;
            }
        }
        try (MpsAutoreleasePool arp = MpsAutoreleasePool.enter(dev);
             NDManager sub = model.getNDManager().newSubManager(dev)) {
            NDList in = new NDList(
                    sub.create(inputFeats, new Shape(1, expectedDim)),
                    sub.create(new long[] {SkillFeatureEncoder.clampRace(raceId)}, new Shape(1)),
                    sub.create(new long[] {SkillFeatureEncoder.clampClass(classId)}, new Shape(1)),
                    sub.create(maskF, new Shape(1, NavSkill.NUM_SKILLS)));
            NDArray logits = policy.forward(ps, in, false).singletonOrThrow();
            return logits.toFloatArray();
        }
    }

    /** Computes masked softmax probabilities over legal skills ({@code 0f} for illegal skills). */
    public float[] predictProbs(float[] feats, int raceId, int classId, boolean[] legalMask) {
        float[] logits = predictLogits(feats, raceId, classId, legalMask);
        return maskedSoftmax(logits, legalMask, 1.0);
    }

    /** Stable masked softmax with temperature {@code temp > 0}. */
    public static float[] maskedSoftmax(float[] logits, boolean[] legalMask, double temp) {
        float[] probs = new float[NavSkill.NUM_SKILLS];
        double t = Math.max(1e-6, temp);
        double max = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
            if (legalMask[i] && Float.isFinite(logits[i])) {
                double v = logits[i] / t;
                if (v > max) max = v;
            }
        }
        if (max == Double.NEGATIVE_INFINITY) return probs;
        double sum = 0.0;
        double[] exps = new double[NavSkill.NUM_SKILLS];
        for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
            if (legalMask[i] && Float.isFinite(logits[i])) {
                exps[i] = Math.exp(logits[i] / t - max);
                sum += exps[i];
            }
        }
        if (sum <= 0.0) return probs;
        for (int i = 0; i < NavSkill.NUM_SKILLS; i++) {
            probs[i] = (float) (exps[i] / sum);
        }
        return probs;
    }

    @Override
    public void close() {
        model.close();
    }
}
