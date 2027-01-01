package angband.training.bc;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class BcTrainTest {

    private static List<Path> createDummyTraces(Path dir, int count) throws Exception {
        Files.createDirectories(dir);
        List<Path> files = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            Path p = dir.resolve(String.format("worker-%03d.btr.zst", i));
            Files.write(p, new byte[] {0});
            files.add(p);
        }
        return files;
    }

    @Test
    void defaultSplitUsesBatchLoaderSplitWhenValDirOmitted(@TempDir Path tmp) throws Exception {
        Path data = tmp.resolve("data");
        List<Path> all = createDummyTraces(data, 40);

        BcTrain.SplitFiles splits = BcTrain.resolveFiles(
                List.of(data), List.of(), 10, List.of(), 5, List.of(), 10);

        assertEquals(BatchLoader.split(all, false, 10), splits.trainFiles());
        assertEquals(BatchLoader.split(all, true, 10), splits.valFiles());
        assertTrue(splits.extraValFiles().isEmpty());
        assertEquals(all.size(), splits.trainFiles().size() + splits.valFiles().size());
    }

    @Test
    void explicitValDirDisablesResplittingAndSupportsRepeatableDirs(@TempDir Path tmp) throws Exception {
        Path trainDir = tmp.resolve("train");
        Path valDir1 = tmp.resolve("val1");
        Path valDir2 = tmp.resolve("val2");
        List<Path> trainAll = createDummyTraces(trainDir, 12);
        List<Path> val1 = createDummyTraces(valDir1, 3);
        List<Path> val2 = createDummyTraces(valDir2, 2);

        BcTrain.SplitFiles splits = BcTrain.resolveFiles(
                List.of(trainDir), List.of(valDir1, valDir2), 10,
                List.of(), 5, List.of(), 10);

        assertEquals(trainAll, splits.trainFiles(),
                "all files under train roots must be kept without BatchLoader.split()");
        List<Path> expectedVal = new ArrayList<>();
        expectedVal.addAll(val1);
        expectedVal.addAll(val2);
        expectedVal.sort(Path::compareTo);
        assertEquals(expectedVal, splits.valFiles());
    }

    @Test
    void explicitValDirRejectsOverlapIncludingCanonicalAndSymlinkPaths(@TempDir Path tmp) throws Exception {
        Path trainDir = tmp.resolve("train");
        List<Path> trainAll = createDummyTraces(trainDir, 4);

        // Direct overlap on the same directory
        assertThrows(IllegalArgumentException.class, () -> BcTrain.resolveFiles(
                List.of(trainDir), List.of(trainDir), 5, List.of(), 5, List.of(), 10));

        // Non-normalized relative overlap (train/../train/worker-000.btr.zst)
        Path nonNormalized = trainDir.resolve("..").resolve("train").resolve("worker-000.btr.zst");
        assertThrows(IllegalArgumentException.class, () -> BcTrain.resolveFiles(
                List.of(trainDir), List.of(nonNormalized), 5, List.of(), 5, List.of(), 10));

        // Symlinked validation file pointing at a training file
        Path valDir = tmp.resolve("val-link");
        Files.createDirectories(valDir);
        Files.createSymbolicLink(valDir.resolve("alias.btr.zst"), trainAll.get(0));
        assertThrows(IllegalArgumentException.class, () -> BcTrain.resolveFiles(
                List.of(trainDir), List.of(valDir), 5, List.of(), 5, List.of(), 10));
    }

    @Test
    void extraValDirRespectsPercentAndZeroMeansAllAndIsDisjointFrom10PercentExtractorTrain(@TempDir Path tmp)
            throws Exception {
        Path rawCorpus = tmp.resolve("raw");
        List<Path> allRaw = createDummyTraces(rawCorpus, 100);
        Path tacTrain = tmp.resolve("tac/train");
        Path tacVal = tmp.resolve("tac/val");
        createDummyTraces(tacTrain, 6);
        createDummyTraces(tacVal, 2);

        // --extra-val-percent 5: subset of 10% TacticalTraceExtractor val split -> zero overlap with 90% train.
        BcTrain.SplitFiles splits5 = BcTrain.resolveFiles(
                List.of(tacTrain), List.of(tacVal), 5,
                List.of(rawCorpus), 5, List.of(), 10);
        List<Path> expected5 = BatchLoader.split(allRaw, true, 5);
        assertEquals(expected5, splits5.extraValFiles());
        assertFalse(splits5.extraValFiles().isEmpty());

        Set<Path> extractorTrain = new HashSet<>(BatchLoader.split(allRaw, false, 10));
        for (Path ev : splits5.extraValFiles()) {
            assertFalse(extractorTrain.contains(ev),
                    "5% extra-val file must never be in 10%-val TacticalTraceExtractor train split: " + ev);
        }

        // --extra-val-percent 0: uses ALL files in --extra-val-dir.
        BcTrain.SplitFiles splitsAll = BcTrain.resolveFiles(
                List.of(tacTrain), List.of(tacVal), 5,
                List.of(rawCorpus), 0, List.of(), 10);
        assertEquals(allRaw, splitsAll.extraValFiles());

        // Negative --extra-val-percent is rejected.
        assertThrows(IllegalArgumentException.class, () -> BcTrain.resolveFiles(
                List.of(tacTrain), List.of(tacVal), 5,
                List.of(rawCorpus), -1, List.of(), 10));
    }

    @Test
    void geometricPanelBucketingCapsDistinctShapes() {
        // Standard 32x64 training batch: maxFull = 6144, maxSpell = 2048 -> at most 8 buckets each.
        Set<Integer> fullShapes = new HashSet<>();
        for (int c = 0; c <= 6144; c++) {
            int b = BatchTensors.bucketSize(c, BatchTensors.FULL_PANEL_BUCKET, 6144);
            assertTrue(b >= Math.max(1, c), "bucket must cover count " + c + ": " + b);
            assertTrue(b <= 6144, "bucket must not exceed maxCount: " + b);
            fullShapes.add(b);
        }
        assertEquals(Set.of(64, 128, 256, 512, 1024, 2048, 4096, 6144), fullShapes);

        Set<Integer> spellShapes = new HashSet<>();
        for (int c = 0; c <= 2048; c++) {
            int b = BatchTensors.bucketSize(c, BatchTensors.SPELL_PANEL_BUCKET, 2048);
            assertTrue(b >= Math.max(1, c));
            assertTrue(b <= 2048);
            spellShapes.add(b);
        }
        assertEquals(Set.of(16, 32, 64, 128, 256, 512, 1024, 2048), spellShapes);

        // Inference-sized batch (BcPlay parallel=24, steps=1 -> maxFull=72, maxSpell=24).
        assertEquals(64, BatchTensors.bucketSize(1, BatchTensors.FULL_PANEL_BUCKET, 72));
        assertEquals(64, BatchTensors.bucketSize(64, BatchTensors.FULL_PANEL_BUCKET, 72));
        assertEquals(72, BatchTensors.bucketSize(65, BatchTensors.FULL_PANEL_BUCKET, 72));
        assertEquals(16, BatchTensors.bucketSize(16, BatchTensors.SPELL_PANEL_BUCKET, 24));
        assertEquals(24, BatchTensors.bucketSize(17, BatchTensors.SPELL_PANEL_BUCKET, 24));

        // Tiny test batch where maxCount < minBucket clamps cleanly.
        assertEquals(3, BatchTensors.bucketSize(1, BatchTensors.FULL_PANEL_BUCKET, 3));
        assertEquals(0, BatchTensors.bucketSize(0, BatchTensors.FULL_PANEL_BUCKET, 0));
    }

    @Test
    void actionLengthBucketingCapsDecoderShapes() {
        Set<Integer> shapes = new HashSet<>();
        for (int raw = 1; raw <= ActionCodec.MAX_LEN; raw++) {
            int b = BcTrain.bucketActionLength(raw);
            assertTrue(b >= raw && b <= ActionCodec.MAX_LEN);
            shapes.add(b);
        }
        assertEquals(Set.of(2, 4, 8, 16, ActionCodec.MAX_LEN), shapes);
        assertEquals(2, BcTrain.bucketActionLength(1));
        assertEquals(2, BcTrain.bucketActionLength(2));
        assertEquals(4, BcTrain.bucketActionLength(3));
        assertEquals(8, BcTrain.bucketActionLength(5));
        assertEquals(16, BcTrain.bucketActionLength(9));
        assertEquals(ActionCodec.MAX_LEN, BcTrain.bucketActionLength(17));
    }
}
