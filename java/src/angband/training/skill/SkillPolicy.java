package angband.training.skill;

import angband.training.bc.IdEmbedding;
import angband.training.nav.NavSkill;

import ai.djl.MalformedModelException;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDArrays;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.Parameter;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.nn.norm.Dropout;
import ai.djl.nn.norm.LayerNorm;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

import java.io.DataInputStream;
import java.io.IOException;

/**
 * Lightweight, CPU-portable strategic navigation skill selector ({@code SkillPolicy}) trained via
 * Borg-agnostic hindsight trajectory segmentation.
 *
 * <p>Inputs:
 * <ol>
 *   <li>0: {@code feats [B, FEAT_DIM]} ({@code float32})</li>
 *   <li>1: {@code race [B]} ({@code int64})</li>
 *   <li>2: {@code cls [B]} ({@code int64})</li>
 *   <li>3: {@code legalMask [B, NavSkill.NUM_SKILLS]} ({@code float32}, 1 = legal, 0 = illegal)</li>
 * </ol>
 * Output: masked logits {@code [B, NavSkill.NUM_SKILLS]} with illegal skills masked to
 * {@value #MASK_NEG}.
 */
public final class SkillPolicy extends AbstractBlock {

    public static final int CAT_DIM = 8;
    public static final int HIDDEN = 256;
    public static final float DROPOUT = 0.10f;
    public static final float MASK_NEG = -1e4f;

    private int featDim;
    private final IdEmbedding raceEmb;
    private final IdEmbedding classEmb;
    private final Block inProj;
    private final Block res1;
    private final Block res1Norm;
    private final Block res2;
    private final Block res2Norm;
    private final Block head;

    public SkillPolicy() {
        this(SkillFeatureEncoder.FEAT_DIM);
    }

    public SkillPolicy(int featDim) {
        if (featDim <= 0) {
            throw new IllegalArgumentException("featDim must be positive: " + featDim);
        }
        this.featDim = featDim;
        raceEmb = addChildBlock("raceEmb", new IdEmbedding(SkillFeatureEncoder.RACE_VOCAB, CAT_DIM));
        classEmb = addChildBlock("classEmb", new IdEmbedding(SkillFeatureEncoder.CLASS_VOCAB, CAT_DIM));

        inProj = addChildBlock("inProj", new SequentialBlock()
                .add(Linear.builder().setUnits(HIDDEN).build())
                .add(LayerNorm.builder().build())
                .add(Activation::relu));

        res1 = addChildBlock("res1", resSubBlock());
        res1Norm = addChildBlock("res1Norm", LayerNorm.builder().build());

        res2 = addChildBlock("res2", resSubBlock());
        res2Norm = addChildBlock("res2Norm", LayerNorm.builder().build());

        head = addChildBlock("head", Linear.builder().setUnits(NavSkill.NUM_SKILLS).build());
    }

    /** Expected input feature width (e.g. 98 for v1 checkpoints, {@value SkillFeatureEncoder#FEAT_DIM} for v2). */
    public int featDim() {
        return featDim;
    }

    private static SequentialBlock resSubBlock() {
        return new SequentialBlock()
                .add(Linear.builder().setUnits(HIDDEN).build())
                .add(LayerNorm.builder().build())
                .add(Activation::relu)
                .add(Dropout.builder().optRate(DROPOUT).build())
                .add(Linear.builder().setUnits(HIDDEN).build())
                .add(Dropout.builder().optRate(DROPOUT).build());
    }

    private static NDArray fwd(Block b, ParameterStore ps, NDArray x, boolean training) {
        return b.forward(ps, new NDList(x), training).singletonOrThrow();
    }

    @Override
    protected NDList forwardInternal(ParameterStore ps, NDList in, boolean training, PairList<String, Object> params) {
        NDArray feats = in.get(0);
        NDArray race = in.get(1);
        NDArray cls = in.get(2);
        NDArray legalMask = in.get(3);

        NDArray rEmb = fwd(raceEmb, ps, race, training);
        NDArray cEmb = fwd(classEmb, ps, cls, training);
        NDArray x = NDArrays.concat(new NDList(feats, rEmb, cEmb), 1);

        x = fwd(inProj, ps, x, training);
        x = Activation.relu(fwd(res1Norm, ps, x.add(fwd(res1, ps, x, training)), training));
        x = Activation.relu(fwd(res2Norm, ps, x.add(fwd(res2, ps, x, training)), training));

        NDArray rawLogits = fwd(head, ps, x, training);
        NDArray maskedLogits = rawLogits.mul(legalMask)
                .add(legalMask.mul(-1f).add(1f).mul(MASK_NEG));
        return new NDList(maskedLogits);
    }

    @Override
    public Shape[] getOutputShapes(Shape[] inputs) {
        return new Shape[] {new Shape(inputs[0].get(0), NavSkill.NUM_SKILLS)};
    }

    @Override
    protected void initializeChildBlocks(NDManager m, DataType dt, Shape... inputShapes) {
        raceEmb.initialize(m, dt, new Shape(1));
        classEmb.initialize(m, dt, new Shape(1));
        inProj.initialize(m, dt, new Shape(1, featDim + 2 * CAT_DIM));
        res1.initialize(m, dt, new Shape(1, HIDDEN));
        res1Norm.initialize(m, dt, new Shape(1, HIDDEN));
        res2.initialize(m, dt, new Shape(1, HIDDEN));
        res2Norm.initialize(m, dt, new Shape(1, HIDDEN));
        head.initialize(m, dt, new Shape(1, HIDDEN));
    }

    @Override
    public void loadParameters(NDManager manager, DataInputStream is)
            throws IOException, MalformedModelException {
        super.loadParameters(manager, is);
        Block firstLinear = inProj.getChildren().valueAt(0);
        Parameter weightParam = firstLinear.getDirectParameters().get("weight");
        if (weightParam != null && weightParam.isInitialized()) {
            Shape shape = weightParam.getArray().getShape();
            if (shape.dimension() == 2) {
                int inferred = Math.toIntExact(shape.get(1)) - 2 * CAT_DIM;
                if (inferred > 0) {
                    this.featDim = inferred;
                }
            }
        }
    }
}
