package angband.training.rl;

import angband.training.bc.BcPolicyV2;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.nn.norm.LayerNorm;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;

/**
 * Lightweight scalar value head {@code V(s)} attached on top of {@link BcPolicyV2#core()}'s
 * 768-dim LSTM context ({@code 768 -> 256 -> 1}, ~197k params).
 *
 * <p>Kept as a separate block saved alongside {@code bc-NNNN.params} as {@code val-NNNN.params}
 * so existing BC checkpoints remain 100% binary-compatible and the critic can train at its own
 * learning rate without perturbing {@code BcPolicyV2.core()} during early warmup.
 */
public final class ValueHead extends AbstractBlock {

    public static final int HIDDEN = 256;
    private final Block net;

    public ValueHead() {
        net = addChildBlock("net", new SequentialBlock()
                .add(Linear.builder().setUnits(HIDDEN).build())
                .add(LayerNorm.builder().build())
                .add(Activation::relu)
                .add(Linear.builder().setUnits(1).build()));
    }

    public static Shape[] initShapes() {
        return new Shape[] {new Shape(1, BcPolicyV2.HIDDEN)};
    }

    @Override
    protected NDList forwardInternal(ParameterStore ps, NDList inputs, boolean training,
            PairList<String, Object> params) {
        NDArray y = net.forward(ps, new NDList(inputs.singletonOrThrow()), training).singletonOrThrow();
        return new NDList(y.squeeze(-1));
    }

    @Override
    public Shape[] getOutputShapes(Shape[] inputShapes) {
        return new Shape[] {new Shape(inputShapes[0].get(0))};
    }

    @Override
    protected void initializeChildBlocks(NDManager manager, DataType dataType, Shape... inputShapes) {
        net.initialize(manager, dataType, new Shape(1, BcPolicyV2.HIDDEN));
    }

    /**
     * Masked Huber (smooth-L1) critic loss against Monte-Carlo returns {@code target}.
     *
     * @return {@code {lossScalar, stats[2]}} where {@code stats = [huberSum, validCount]}
     */
    public static NDArray[] huberLoss(NDArray pred, NDArray target, NDArray mask, float delta) {
        NDArray diff = pred.sub(target).abs();
        NDArray quad = diff.minimum(delta);
        NDArray lin = diff.sub(quad);
        NDArray perStep = quad.mul(quad).mul(0.5f).add(lin.mul(delta));
        NDArray masked = perStep.mul(mask);
        NDArray count = mask.sum();
        NDArray loss = masked.sum().div(count.maximum(1f));
        NDArray stats = masked.stopGradient().sum().stack(count.stopGradient());
        return new NDArray[] {loss, stats};
    }
}
