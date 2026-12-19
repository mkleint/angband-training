package angband.training.gear;

import angband.training.Snapshot;
import angband.training.items.ItemCatalog;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Loads Angband's compiled wearable gear data ({@code gear-data.txt}) and parses 1-line item
 * descriptions (from inventory, equipment, or store screens) into {@link GearItem} records with
 * both parsed instance bonuses and static gamedata properties (flags, resists, modifiers, brands,
 * slays, activations, cost, level).
 */
public final class GearCatalog {

    private static final GearCatalog DEFAULT = load();

    public static GearCatalog get() {
        return DEFAULT;
    }

    /** Definition of a wearable base object kind from object.txt / artifact.txt. */
    public record KindDef(int id, String tval, int tvalIdx, int slot, String singular, String plural,
            int level, int weightTenths, int cost, int dd, int ds, int ac, int toh, int tod, int toa,
            long flags, int[] resists, float[] mods, boolean[] hasMod, int[] brands, int[] slays,
            boolean hasAct, boolean cursed) {}

    /** Definition of a wearable ego type from ego_item.txt. */
    public record EgoDef(int id, String name, Set<String> tvals, Set<String> items, int cost, int rating,
            long flags, long flagsOff, int[] resists, float[] mods, boolean[] hasMod, int[] brands, int[] slays,
            boolean hasAct, boolean cursed) {}

    /** Definition of a wearable artifact from artifact.txt. */
    public record ArtDef(int id, String tval, int tvalIdx, int slot, String baseName, String artName,
            int level, int weightTenths, int cost, int dd, int ds, int ac, int toh, int tod, int toa,
            long flags, int[] resists, float[] mods, boolean[] hasMod, int[] brands, int[] slays,
            boolean hasAct, boolean cursed) {}

    /**
     * A parsed wearable item instance (or an empty equipment slot with {@code present == false}).
     * Combines instance values read from the screen with static gamedata properties.
     */
    public static final class GearItem {
        public final boolean present;
        public final int slot;       // 0..10 (GearProps.SLOT_*)
        public final int tvalIdx;    // 0..16 or -1 if empty
        public final int kindId;     // 0 = none/unknown, 1..numKinds
        public final int egoId;      // 0 = none, 1..numEgos
        public final int artId;      // 0 = none, 1..numArts
        public final boolean unknown;
        public final boolean cursed;
        public final boolean charging;
        public final boolean hasAct;
        public final int dd, ds, bowMult;
        public final int toHit, toDam, baseAc, toAc;
        public final float weightLb;
        public final int fuelTurns;
        public final int cost, level;
        public final float pvalFirst, pvalMax, pvalMin;
        public final long flags;
        public final int[] resists;  // [NUM_ELEMENTS]: -1, 0, 1, 3
        public final float[] mods;   // [NUM_MODS]
        public final int[] brands;   // [NUM_BRANDS]: 0, 2, 3
        public final int[] slays;    // [NUM_SLAYS]: 0, 2, 3, 5
        public final String raw;

        public GearItem(boolean present, int slot, int tvalIdx, int kindId, int egoId, int artId,
                boolean unknown, boolean cursed, boolean charging, boolean hasAct,
                int dd, int ds, int bowMult, int toHit, int toDam, int baseAc, int toAc,
                float weightLb, int fuelTurns, int cost, int level,
                float pvalFirst, float pvalMax, float pvalMin,
                long flags, int[] resists, float[] mods, int[] brands, int[] slays, String raw) {
            this.present = present;
            this.slot = slot;
            this.tvalIdx = tvalIdx;
            this.kindId = kindId;
            this.egoId = egoId;
            this.artId = artId;
            this.unknown = unknown;
            this.cursed = cursed;
            this.charging = charging;
            this.hasAct = hasAct;
            this.dd = dd;
            this.ds = ds;
            this.bowMult = bowMult;
            this.toHit = toHit;
            this.toDam = toDam;
            this.baseAc = baseAc;
            this.toAc = toAc;
            this.weightLb = weightLb;
            this.fuelTurns = fuelTurns;
            this.cost = cost;
            this.level = level;
            this.pvalFirst = pvalFirst;
            this.pvalMax = pvalMax;
            this.pvalMin = pvalMin;
            this.flags = flags;
            this.resists = resists;
            this.mods = mods;
            this.brands = brands;
            this.slays = slays;
            this.raw = raw;
        }

        public static GearItem empty(int slot) {
            return EMPTY_BY_SLOT[slot];
        }

        private static final GearItem[] EMPTY_BY_SLOT = new GearItem[GearProps.NUM_SLOTS];
        static {
            for (int s = 0; s < GearProps.NUM_SLOTS; s++) {
                EMPTY_BY_SLOT[s] = new GearItem(false, s, -1, 0, 0, 0,
                        false, false, false, false, 0, 0, 0, 0, 0, 0, 0,
                        0f, 0, 0, 0, 0f, 0f, 0f, 0L,
                        new int[GearProps.NUM_ELEMENTS], new float[GearProps.NUM_MODS],
                        new int[GearProps.NUM_BRANDS], new int[GearProps.NUM_SLAYS], "(nothing)");
            }
        }

        public boolean isDigger() {
            return tvalIdx == GearProps.tvalIndex("digger");
        }
    }

    /** Character stats context parsed from Snapshot stats + sidebar (when visible). */
    public record CharContext(int race, int cls, int clvl, int depth, int maxDepth,
            int mhp, int msp, int au, boolean caster,
            float str, float intel, float wis, float dex, float con, boolean hasSidebarStats,
            float burdenLb, int ammoMask) {
        public CharContext(int race, int cls, int clvl, int depth, int maxDepth,
                int mhp, int msp, int au, boolean caster,
                float str, float intel, float wis, float dex, float con, boolean hasSidebarStats,
                float burdenLb) {
            this(race, cls, clvl, depth, maxDepth, mhp, msp, au, caster,
                    str, intel, wis, dex, con, hasSidebarStats, burdenLb, 0);
        }
    }

    private final List<KindDef> kinds = new ArrayList<>(); // index 0 is null, 1..N
    private final List<EgoDef> egos = new ArrayList<>();   // index 0 is null, 1..N
    private final List<ArtDef> arts = new ArrayList<>();   // index 0 is null, 1..N

    /** Normalized name -> KindDef. */
    private final Map<String, KindDef> kindByName = new HashMap<>();
    /** Normalized "base art" -> ArtDef. */
    private final Map<String, ArtDef> artByFull = new HashMap<>();
    /** Normalized ego name -> list of EgoDef (different tvals may share an ego name). */
    private final Map<String, List<EgoDef>> egosByName = new HashMap<>();
    /** Normalized ego names sorted longest-first for suffix matching. */
    private final List<String> egoNamesDesc = new ArrayList<>();
    /** Normalized artifact full names sorted longest-first for truncation prefix fallback. */
    private final List<String> artNamesDesc = new ArrayList<>();
    /** Cache of raw description -> parsed GearItem (null sentinel for non-wearable). */
    private final Map<String, Object> parseCache = new ConcurrentHashMap<>();
    private static final Object NON_WEARABLE = new Object();

    private GearCatalog(List<String> lines) {
        kinds.add(null);
        egos.add(null);
        arts.add(null);
        for (String line : lines) {
            if (line.isBlank() || line.startsWith("#")) continue;
            String[] f = line.split("\t", -1);
            switch (f[0]) {
                case "KIND" -> {
                    int id = Integer.parseInt(f[1]);
                    String tval = f[2];
                    float[] mods = new float[GearProps.NUM_MODS];
                    boolean[] hasMod = new boolean[GearProps.NUM_MODS];
                    decodeMods(f[16], mods, hasMod);
                    KindDef k = new KindDef(id, tval, GearProps.tvalIndex(tval), GearProps.slotForTval(tval),
                            f[3], f[4], Integer.parseInt(f[5]), Integer.parseInt(f[6]), Integer.parseInt(f[7]),
                            Integer.parseInt(f[8]), Integer.parseInt(f[9]), Integer.parseInt(f[10]),
                            Integer.parseInt(f[11]), Integer.parseInt(f[12]), Integer.parseInt(f[13]),
                            Long.parseUnsignedLong(f[14], 16), decodeIntArray(f[15], GearProps.NUM_ELEMENTS),
                            mods, hasMod, decodeIntArray(f[17], GearProps.NUM_BRANDS),
                            decodeIntArray(f[18], GearProps.NUM_SLAYS), "1".equals(f[19]), "1".equals(f[20]));
                    while (kinds.size() <= id) kinds.add(null);
                    kinds.set(id, k);
                    kindByName.putIfAbsent(norm(k.singular), k);
                    kindByName.putIfAbsent(norm(k.plural), k);
                }
                case "EGO" -> {
                    int id = Integer.parseInt(f[1]);
                    Set<String> tvals = splitSet(f[3]);
                    Set<String> items = new HashSet<>();
                    for (String it : splitSet(f[4])) {
                        int c = it.indexOf(':');
                        if (c > 0) items.add(it.substring(0, c) + ":" + norm(it.substring(c + 1)));
                    }
                    float[] mods = new float[GearProps.NUM_MODS];
                    boolean[] hasMod = new boolean[GearProps.NUM_MODS];
                    decodeMods(f[10], mods, hasMod);
                    EgoDef e = new EgoDef(id, f[2], tvals, items, Integer.parseInt(f[5]), Integer.parseInt(f[6]),
                            Long.parseUnsignedLong(f[7], 16), Long.parseUnsignedLong(f[8], 16),
                            decodeIntArray(f[9], GearProps.NUM_ELEMENTS), mods, hasMod,
                            decodeIntArray(f[11], GearProps.NUM_BRANDS), decodeIntArray(f[12], GearProps.NUM_SLAYS),
                            "1".equals(f[13]), "1".equals(f[14]));
                    while (egos.size() <= id) egos.add(null);
                    egos.set(id, e);
                    egosByName.computeIfAbsent(norm(e.name), x -> new ArrayList<>()).add(e);
                }
                case "ART" -> {
                    int id = Integer.parseInt(f[1]);
                    String tval = f[2];
                    float[] mods = new float[GearProps.NUM_MODS];
                    boolean[] hasMod = new boolean[GearProps.NUM_MODS];
                    decodeMods(f[16], mods, hasMod);
                    ArtDef a = new ArtDef(id, tval, GearProps.tvalIndex(tval), GearProps.slotForTval(tval),
                            f[3], f[4], Integer.parseInt(f[5]), Integer.parseInt(f[6]), Integer.parseInt(f[7]),
                            Integer.parseInt(f[8]), Integer.parseInt(f[9]), Integer.parseInt(f[10]),
                            Integer.parseInt(f[11]), Integer.parseInt(f[12]), Integer.parseInt(f[13]),
                            Long.parseUnsignedLong(f[14], 16), decodeIntArray(f[15], GearProps.NUM_ELEMENTS),
                            mods, hasMod, decodeIntArray(f[17], GearProps.NUM_BRANDS),
                            decodeIntArray(f[18], GearProps.NUM_SLAYS), "1".equals(f[19]), "1".equals(f[20]));
                    while (arts.size() <= id) arts.add(null);
                    arts.set(id, a);
                    String full = norm(a.baseName + " " + a.artName);
                    artByFull.put(full, a);
                }
            }
        }
        egoNamesDesc.addAll(egosByName.keySet());
        egoNamesDesc.sort((a, b) -> Integer.compare(b.length(), a.length()));
        artNamesDesc.addAll(artByFull.keySet());
        artNamesDesc.sort((a, b) -> Integer.compare(b.length(), a.length()));
    }

    public int numKinds() { return kinds.size(); } // includes 0 = unknown/none
    public int numEgos() { return egos.size(); }   // includes 0 = none
    public int numArts() { return arts.size(); }   // includes 0 = none

    public KindDef kind(int id) { return id > 0 && id < kinds.size() ? kinds.get(id) : null; }
    public EgoDef ego(int id) { return id > 0 && id < egos.size() ? egos.get(id) : null; }
    public ArtDef art(int id) { return id > 0 && id < arts.size() ? arts.get(id) : null; }

    private static GearCatalog load() {
        try (InputStream in = GearCatalog.class.getResourceAsStream("gear-data.txt")) {
            if (in == null) throw new IllegalStateException("gear-data.txt not on classpath (run GearDataGen)");
            List<String> lines = new ArrayList<>();
            try (BufferedReader r = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
                for (String l; (l = r.readLine()) != null; ) lines.add(l);
            }
            return new GearCatalog(lines);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    // --- Parsing item descriptions ---

    private static final Pattern WEIGHT_TRAIL = Pattern.compile("\\s+(\\d+\\.\\d)\\s+lb(?:\\s+\\d+)?\\s*$");
    private static final Pattern INSCRIPTION = Pattern.compile("\\s*\\{([^}]*)(?:\\}|$)");
    private static final Pattern PREFIX = Pattern.compile("^(?:no more |\\d+ |an? |the )");
    private static final Pattern DICE = Pattern.compile("\\((\\d+)d(\\d+)\\)");
    private static final Pattern BOW_MULT = Pattern.compile("\\(x(\\d+)\\)");
    private static final Pattern HIT_DAM = Pattern.compile("\\(([+-]\\d+),([+-]\\d+)\\)");
    private static final Pattern SINGLE_HIT = Pattern.compile("\\(([+-]\\d+)\\)");
    private static final Pattern FUEL = Pattern.compile("\\((\\d+) turns?\\)");
    private static final Pattern ARMOR_FULL = Pattern.compile("\\[(\\d+),([+-]\\d+)\\]");
    private static final Pattern ARMOR_TRUNC = Pattern.compile("\\[(\\d+),[+-]?\\s*$");
    private static final Pattern ARMOR_BONUS = Pattern.compile("\\[([+-]\\d+)\\]");
    private static final Pattern MOD_BRACKET = Pattern.compile("<([^>]+)(?:>|$)");
    private static final Pattern UNKNOWN_RING = Pattern.compile(".+ rings?$");
    private static final Pattern UNKNOWN_AMULET = Pattern.compile(".+ amulets?$");

    /**
     * Parses a 1-line wearable item description (from inventory, equipment, or store).
     * Returns null if the description is not a wearable item (or is empty).
     */
    public GearItem parse(String description) {
        if (description == null) return null;
        String d = description.strip();
        if (d.isEmpty() || d.equals("(nothing)")) return null;
        Object cached = parseCache.get(d);
        if (cached != null) return cached == NON_WEARABLE ? null : (GearItem) cached;
        GearItem item = parseUncached(d);
        if (parseCache.size() < 200_000) parseCache.put(d, item == null ? NON_WEARABLE : item);
        return item;
    }

    private GearItem parseUncached(String raw) {
        String s = raw;
        float weightLb = -1f;
        Matcher wm = WEIGHT_TRAIL.matcher(s);
        if (wm.find()) {
            weightLb = Float.parseFloat(wm.group(1));
            s = s.substring(0, wm.start()).strip();
        }

        boolean unknown = false, cursed = false, charging = false;
        Matcher im = INSCRIPTION.matcher(s);
        while (im.find()) {
            String ins = im.group(1).toLowerCase(Locale.ROOT);
            if (ins.contains("??")) unknown = true;
            if (ins.contains("cursed")) cursed = true;
        }
        s = INSCRIPTION.matcher(s).replaceAll("").strip();

        if (s.contains("(charging)")) {
            charging = true;
            s = s.replace("(charging)", "").strip();
        }

        // Extract leading stack count (if any) before removing count / article prefix.
        // Inventory lines report total stack weight ("9 Wooden Torches ... 19.8 lb"), whereas
        // store lines report unit weight ("40 Wooden Torches ... 2.2 lb 6").
        int stackCount = 1;
        {
            int ci = 0;
            while (ci < s.length() && Character.isDigit(s.charAt(ci))) ci++;
            if (ci > 0 && ci < s.length() && s.charAt(ci) == ' ') {
                try {
                    stackCount = Math.max(1, Integer.parseInt(s.substring(0, ci)));
                } catch (NumberFormatException ignored) {
                    stackCount = 1;
                }
            }
        }
        // Remove leading count / article
        s = PREFIX.matcher(s).replaceFirst("").strip();

        // Extract numeric components from brackets, tracking earliest numeric bracket to split stem
        int stemEnd = s.length();
        int dd = -1, ds = -1, bowMult = -1;
        int toHit = Integer.MIN_VALUE, toDam = Integer.MIN_VALUE;
        int baseAc = -1, toAc = Integer.MIN_VALUE;
        int fuelTurns = -1;
        List<Integer> pvals = new ArrayList<>();

        Matcher m;
        if ((m = DICE.matcher(s)).find()) {
            dd = Integer.parseInt(m.group(1));
            ds = Integer.parseInt(m.group(2));
            stemEnd = Math.min(stemEnd, m.start());
        }
        if ((m = BOW_MULT.matcher(s)).find()) {
            bowMult = Integer.parseInt(m.group(1));
            stemEnd = Math.min(stemEnd, m.start());
        }
        if ((m = HIT_DAM.matcher(s)).find()) {
            toHit = Integer.parseInt(m.group(1));
            toDam = Integer.parseInt(m.group(2));
            stemEnd = Math.min(stemEnd, m.start());
        } else if ((m = SINGLE_HIT.matcher(s)).find()) {
            toHit = Integer.parseInt(m.group(1));
            stemEnd = Math.min(stemEnd, m.start());
        }
        if ((m = FUEL.matcher(s)).find()) {
            fuelTurns = Integer.parseInt(m.group(1));
            stemEnd = Math.min(stemEnd, m.start());
        }
        if ((m = ARMOR_FULL.matcher(s)).find()) {
            baseAc = Integer.parseInt(m.group(1));
            toAc = Integer.parseInt(m.group(2));
            stemEnd = Math.min(stemEnd, m.start());
        } else if ((m = ARMOR_TRUNC.matcher(s)).find()) {
            baseAc = Integer.parseInt(m.group(1));
            stemEnd = Math.min(stemEnd, m.start());
        } else if ((m = ARMOR_BONUS.matcher(s)).find()) {
            toAc = Integer.parseInt(m.group(1));
            stemEnd = Math.min(stemEnd, m.start());
        }
        if ((m = MOD_BRACKET.matcher(s)).find()) {
            stemEnd = Math.min(stemEnd, m.start());
            for (String tok : m.group(1).split(",")) {
                String t = tok.trim();
                if (t.matches("[+-]?\\d+")) pvals.add(Integer.parseInt(t));
            }
        }
        // Also cut at any truncated '(' or '[' at end of stem (except ego names like "(Defender)")
        String stem = s.substring(0, stemEnd).strip();
        int openBr = stem.indexOf('[');
        if (openBr > 0) stem = stem.substring(0, openBr).strip();
        String nStem = norm(stem);

        // 1. Try exact artifact match first (no artifact full name equals a plain base kind).
        ArtDef art = artByFull.get(nStem);
        if (art != null) {
            KindDef base = kindByName.get(norm(art.baseName));
            return buildArtifactItem(art, base, dd, ds, bowMult, toHit, toDam, baseAc, toAc, weightLb, fuelTurns,
                    pvals, unknown, cursed, charging, raw);
        }

        // 2. Try plain base kind match
        KindDef kind = kindByName.get(nStem);
        EgoDef ego = null;

        // 3. Try base kind + exact ego suffix match
        if (kind == null) {
            for (String en : egoNamesDesc) {
                String suffix = " " + en;
                if (nStem.endsWith(suffix)) {
                    String basePart = nStem.substring(0, nStem.length() - suffix.length()).strip();
                    KindDef cand = kindByName.get(basePart);
                    if (cand != null) {
                        EgoDef matchedEgo = matchEgo(en, cand);
                        if (matchedEgo != null) {
                            kind = cand;
                            ego = matchedEgo;
                            break;
                        }
                    }
                }
            }
        }

        // 4. Truncated ego name fallback (e.g. "studded leather armor of resist lightni");
        // keep basePart as a last-resort fallback only after truncated-artifact matching runs.
        KindDef ofBaseFallback = null;
        if (kind == null && nStem.contains(" of ")) {
            int idx = nStem.indexOf(" of ");
            String basePart = nStem.substring(0, idx).strip();
            String egoPrefix = nStem.substring(idx + 1).strip();
            KindDef cand = kindByName.get(basePart);
            if (cand != null) {
                ofBaseFallback = cand;
                if (egoPrefix.length() >= 4) {
                    for (String en : egoNamesDesc) {
                        if (en.startsWith(egoPrefix)) {
                            EgoDef matchedEgo = matchEgo(en, cand);
                            if (matchedEgo != null) {
                                kind = cand;
                                ego = matchedEgo;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 5. Truncated artifact prefix match: only after plain kind and ego matching fail,
        // and only when nStem extends past baseName into the artifact's actual name.
        if (kind == null && nStem.length() >= 14) {
            for (String an : artNamesDesc) {
                if (!an.startsWith(nStem)) continue;
                ArtDef candArt = artByFull.get(an);
                String nBase = norm(candArt.baseName);
                String nArtName = norm(candArt.artName);
                int minLen = nBase.length() + (nArtName.startsWith("of ") ? 6 : 4);
                if (nStem.length() >= minLen) {
                    KindDef base = kindByName.get(nBase);
                    return buildArtifactItem(candArt, base, dd, ds, bowMult, toHit, toDam, baseAc, toAc, weightLb,
                            fuelTurns, pvals, unknown, cursed, charging, raw);
                }
            }
        }

        if (kind == null) kind = ofBaseFallback;

        // 6. Unknown flavoured ring / amulet ("gold ring", "silver amulet")
        if (kind == null && !nStem.contains(" of ")) {
            if (UNKNOWN_RING.matcher(nStem).matches()) {
                return buildUnknownJewelry(GearProps.SLOT_RING, GearProps.tvalIndex("ring"), weightLb, toHit, toDam, toAc, pvals, cursed, raw);
            }
            if (UNKNOWN_AMULET.matcher(nStem).matches()) {
                return buildUnknownJewelry(GearProps.SLOT_AMULET, GearProps.tvalIndex("amulet"), weightLb, toHit, toDam, toAc, pvals, cursed, raw);
            }
        }

        if (kind == null) return null;
        if (stackCount > 1 && weightLb > 0f && kind.weightTenths > 0) {
            float baseWt = kind.weightTenths / 10f;
            if (weightLb > baseWt * 1.5f) {
                weightLb = weightLb / stackCount;
            }
        }
        return buildKindItem(kind, ego, dd, ds, bowMult, toHit, toDam, baseAc, toAc, weightLb, fuelTurns,
                pvals, unknown, cursed, charging, raw);
    }

    private EgoDef matchEgo(String normEgoName, KindDef kind) {
        List<EgoDef> list = egosByName.get(normEgoName);
        if (list == null) return null;
        String itemKey = kind.tval + ":" + norm(kind.singular);
        EgoDef fallback = null;
        for (EgoDef e : list) {
            if (!e.items.isEmpty() && e.items.contains(itemKey)) return e;
            if (e.tvals.contains(kind.tval) && fallback == null) fallback = e;
        }
        return fallback;
    }

    private GearItem buildArtifactItem(ArtDef a, KindDef base, int dd, int ds, int bowMult,
            int toHit, int toDam, int baseAc, int toAc, float weightLb, int fuelTurns,
            List<Integer> pvals, boolean unknown, boolean cursed, boolean charging, String raw) {
        int fDd = dd >= 0 ? dd : a.dd;
        int fDs = ds >= 0 ? ds : a.ds;
        int fMult = bowMult >= 0 ? bowMult : defaultBowMult(base);
        int fToH = toHit != Integer.MIN_VALUE ? toHit : a.toh;
        int fToD = toDam != Integer.MIN_VALUE ? toDam : a.tod;
        int fAc = baseAc >= 0 ? baseAc : a.ac;
        int fToA = toAc != Integer.MIN_VALUE ? toAc : a.toa;
        float fWeight = weightLb >= 0 ? weightLb : a.weightTenths / 10f;
        long flags = (base != null ? base.flags : 0L) | a.flags;
        int[] resists = a.resists.clone();
        float[] mods = a.mods.clone();
        if (base != null) {
            for (int i = 0; i < resists.length; i++) if (resists[i] == 0) resists[i] = base.resists[i];
            for (int i = 0; i < mods.length; i++) if (!a.hasMod[i] && base.hasMod[i]) mods[i] = base.mods[i];
        }
        int[] brands = a.brands.clone();
        int[] slays = a.slays.clone();
        float[] pStat = pvalStats(pvals, mods);
        return new GearItem(true, a.slot, a.tvalIdx, base != null ? base.id : 0, 0, a.id,
                unknown, cursed || a.cursed, charging, a.hasAct || (base != null && base.hasAct),
                fDd, fDs, fMult, fToH, fToD, fAc, fToA, fWeight, Math.max(0, fuelTurns),
                a.cost, a.level, pStat[0], pStat[1], pStat[2], flags, resists, mods, brands, slays, raw);
    }

    private GearItem buildKindItem(KindDef k, EgoDef e, int dd, int ds, int bowMult,
            int toHit, int toDam, int baseAc, int toAc, float weightLb, int fuelTurns,
            List<Integer> pvals, boolean unknown, boolean cursed, boolean charging, String raw) {
        int fDd = dd >= 0 ? dd : k.dd;
        int fDs = ds >= 0 ? ds : k.ds;
        int fMult = bowMult >= 0 ? bowMult : defaultBowMult(k);
        int fToH = toHit != Integer.MIN_VALUE ? toHit : k.toh;
        int fToD = toDam != Integer.MIN_VALUE ? toDam : k.tod;
        int fAc = baseAc >= 0 ? baseAc : k.ac;
        int fToA = toAc != Integer.MIN_VALUE ? toAc : k.toa;
        float fWeight = weightLb >= 0 ? weightLb : k.weightTenths / 10f;
        long flags = k.flags;
        int[] resists = k.resists.clone();
        float[] mods = k.mods.clone();
        boolean[] hasMod = k.hasMod.clone();
        int[] brands = k.brands.clone();
        int[] slays = k.slays.clone();
        boolean hasAct = k.hasAct;
        boolean isCursed = cursed || k.cursed;
        int cost = k.cost;
        if (e != null) {
            flags = (flags & ~e.flagsOff) | e.flags;
            for (int i = 0; i < resists.length; i++) {
                if (e.resists[i] != 0) resists[i] = Math.max(resists[i], e.resists[i]);
            }
            for (int i = 0; i < mods.length; i++) {
                if (e.hasMod[i]) {
                    hasMod[i] = true;
                    mods[i] = e.mods[i];
                }
            }
            for (int i = 0; i < brands.length; i++) brands[i] = Math.max(brands[i], e.brands[i]);
            for (int i = 0; i < slays.length; i++) slays[i] = Math.max(slays[i], e.slays[i]);
            hasAct |= e.hasAct;
            isCursed |= e.cursed;
            cost += e.cost;
        }
        // Apply observed instance <+p1, +p2, ...> values to the item's modifier slots
        if (!pvals.isEmpty()) {
            List<Integer> modSlots = new ArrayList<>();
            for (int i = 0; i < hasMod.length; i++) if (hasMod[i]) modSlots.add(i);
            if (pvals.size() == 1) {
                for (int mi : modSlots) mods[mi] = pvals.get(0);
            } else if (pvals.size() == modSlots.size()) {
                for (int j = 0; j < modSlots.size(); j++) mods[modSlots.get(j)] = pvals.get(j);
            } else if (!modSlots.isEmpty()) {
                for (int j = 0; j < modSlots.size(); j++) {
                    mods[modSlots.get(j)] = pvals.get(Math.min(j, pvals.size() - 1));
                }
            }
        }
        float[] pStat = pvalStats(pvals, mods);
        return new GearItem(true, k.slot, k.tvalIdx, k.id, e != null ? e.id : 0, 0,
                unknown, isCursed, charging, hasAct,
                fDd, fDs, fMult, fToH, fToD, fAc, fToA, fWeight, Math.max(0, fuelTurns),
                cost, k.level, pStat[0], pStat[1], pStat[2], flags, resists, mods, brands, slays, raw);
    }

    private GearItem buildUnknownJewelry(int slot, int tvalIdx, float weightLb, int toHit, int toDam, int toAc,
            List<Integer> pvals, boolean cursed, String raw) {
        float[] pStat = pvalStats(pvals, new float[GearProps.NUM_MODS]);
        return new GearItem(true, slot, tvalIdx, 0, 0, 0,
                true, cursed, false, false, 0, 0, 0,
                toHit == Integer.MIN_VALUE ? 0 : toHit,
                toDam == Integer.MIN_VALUE ? 0 : toDam,
                0, toAc == Integer.MIN_VALUE ? 0 : toAc,
                weightLb >= 0 ? weightLb : 0.2f, 0, 0, 0,
                pStat[0], pStat[1], pStat[2], 0L,
                new int[GearProps.NUM_ELEMENTS], new float[GearProps.NUM_MODS],
                new int[GearProps.NUM_BRANDS], new int[GearProps.NUM_SLAYS], raw);
    }

    private static int defaultBowMult(KindDef k) {
        if (k == null || !k.tval.equals("bow")) return 0;
        String n = norm(k.singular);
        if (n.contains("heavy crossbow")) return 4;
        if (n.contains("long bow") || n.contains("light crossbow")) return 3;
        return 2;
    }

    private static float[] pvalStats(List<Integer> pvals, float[] mods) {
        if (!pvals.isEmpty()) {
            float first = pvals.get(0), max = first, min = first;
            for (int v : pvals) {
                if (v > max) max = v;
                if (v < min) min = v;
            }
            return new float[] {first, max, min};
        }
        float first = 0, max = 0, min = 0;
        boolean any = false;
        for (float v : mods) {
            if (v != 0f) {
                if (!any) { first = max = min = v; any = true; }
                else { max = Math.max(max, v); min = Math.min(min, v); }
            }
        }
        return new float[] {first, max, min};
    }

    // --- Parsing Snapshot equipment panel and character context ---

    /**
     * Parses all 12 physical equipment slots (rows 0..11 of {@link Snapshot#EQUIP}).
     * Empty or unrecognized slots return {@link GearItem#empty(int)}.
     */
    public GearItem[] parseEquipment(Snapshot s) {
        GearItem[] eq = new GearItem[GearProps.NUM_EQUIP];
        for (int i = 0; i < GearProps.NUM_EQUIP; i++) eq[i] = GearItem.empty(GearProps.EQUIP_TO_SLOT[i]);
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.EQUIP, y);
            if (r.startsWith("In quiver")) break;
            int eqIdx = equipmentSlotIndex(r);
            if (eqIdx < 0) continue;
            if (r.contains("(nothing)")) {
                eq[eqIdx] = GearItem.empty(GearProps.EQUIP_TO_SLOT[eqIdx]);
                continue;
            }
            // Filled rows look like "a) Wielding      a Broad Sword ..." (item description starts at col 17)
            String desc = r.length() > 17 ? r.substring(17).strip() : "";
            GearItem item = parse(desc);
            if (item != null) eq[eqIdx] = item;
        }
        return eq;
    }

    private static int equipmentSlotIndex(String row) {
        if (row.length() >= 2 && row.charAt(1) == ')') {
            char c = row.charAt(0);
            for (int i = 0; i < GearProps.EQUIP_LETTERS.length; i++) {
                if (GearProps.EQUIP_LETTERS[i] == c) return i;
            }
        }
        String low = row.toLowerCase(Locale.ROOT);
        if (low.contains("wielding")) return GearProps.EQ_WEAPON;
        if (low.contains("shooting")) return GearProps.EQ_BOW;
        if (low.contains("on right hand")) return GearProps.EQ_RIGHT;
        if (low.contains("on left hand")) return GearProps.EQ_LEFT;
        if (low.contains("around neck")) return GearProps.EQ_NECK;
        if (low.contains("light source")) return GearProps.EQ_LIGHT;
        if (low.contains("on body")) return GearProps.EQ_BODY;
        if (low.contains("on back")) return GearProps.EQ_BACK;
        if (low.contains("on arm")) return GearProps.EQ_ARM;
        if (low.contains("on head")) return GearProps.EQ_HEAD;
        if (low.contains("on hands")) return GearProps.EQ_HANDS;
        if (low.contains("on feet")) return GearProps.EQ_FEET;
        return -1;
    }

    private static final Pattern BURDEN = Pattern.compile("Burden\\s+(\\d+\\.\\d)\\s+lb");

    /** Parses character stats + sidebar STR..CON (when visible) + burden from a Snapshot. */
    public static CharContext parseCharContext(Snapshot s) {
        int race = s.stat(Snapshot.RACE);
        int cls = s.stat(Snapshot.CLASS);
        int clvl = s.stat(Snapshot.LEV);
        int depth = s.stat(Snapshot.DEPTH);
        int maxDepth = s.stat(Snapshot.MAX_DEPTH);
        int mhp = s.stat(Snapshot.MHP);
        int msp = s.stat(Snapshot.MSP);
        int au = s.stat(Snapshot.AU);
        boolean caster = ItemCatalog.get().classBook(cls, 0) != ItemCatalog.NONE;

        float str = 0, intel = 0, wis = 0, dex = 0, con = 0;
        boolean hasStats = false;
        String r8 = s.row(8);
        if (r8.startsWith("STR:")) {
            hasStats = true;
            str = parseAngbandStat(r8.substring(4, Math.min(13, r8.length())));
            intel = parseAngbandStat(s.row(9).substring(4, Math.min(13, s.row(9).length())));
            wis = parseAngbandStat(s.row(10).substring(4, Math.min(13, s.row(10).length())));
            dex = parseAngbandStat(s.row(11).substring(4, Math.min(13, s.row(11).length())));
            con = parseAngbandStat(s.row(12).substring(4, Math.min(13, s.row(12).length())));
        }

        float burden = 0f;
        Matcher bm = BURDEN.matcher(s.panelRow(Snapshot.INVEN, 0));
        if (bm.find()) burden = Float.parseFloat(bm.group(1));

        int ammoMask = parseAmmoMask(s);

        return new CharContext(race, cls, clvl, depth, maxDepth, mhp, msp, au, caster,
                str, intel, wis, dex, con, hasStats, burden, ammoMask);
    }

    /**
     * Scans quiver ({@link Snapshot#EQUIP}) and pack ({@link Snapshot#INVEN}) for matching ammo
     * types ({@code shot}, {@code arrow}, {@code bolt}). Sets {@link CombatCalc#AMMO_KNOWN}.
     */
    public static int parseAmmoMask(Snapshot s) {
        ItemCatalog ic = ItemCatalog.get();
        int mask = CombatCalc.AMMO_KNOWN;
        boolean inQuiver = false;
        for (int y = 0; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.EQUIP, y);
            if (!inQuiver) {
                if (r.startsWith("In quiver")) inQuiver = true;
                continue;
            }
            if (r.length() < 3 || r.charAt(1) != ')') continue;
            int colon = r.indexOf(": ");
            if (colon < 0) continue;
            mask |= ammoBitForDesc(ic, r.substring(colon + 2).strip());
        }
        for (int y = 1; y < Snapshot.ROWS; y++) {
            String r = s.panelRow(Snapshot.INVEN, y);
            if (r.length() < 4 || r.charAt(1) != ')') continue;
            char c = r.charAt(0);
            if (c >= 128 || !Character.isLetter(c)) continue;
            mask |= ammoBitForDesc(ic, r.substring(3).strip());
        }
        return mask;
    }

    private static int ammoBitForDesc(ItemCatalog ic, String desc) {
        if (desc.isEmpty()) return 0;
        String low = desc.toLowerCase(Locale.ROOT);
        if (!low.contains("arrow") && !low.contains("bolt") && !low.contains("shot") && !low.contains("pebble")) {
            return 0;
        }
        int id = ic.parse(desc);
        if (id < 0) return 0;
        return switch (ic.type(id)) {
            case "shot" -> CombatCalc.AMMO_SHOT;
            case "arrow" -> CombatCalc.AMMO_ARROW;
            case "bolt" -> CombatCalc.AMMO_BOLT;
            default -> 0;
        };
    }

    /** Parses Angband stat display: "17" -> 17, "18/50" -> 23, "18/***" -> 40. */
    static float parseAngbandStat(String raw) {
        String t = raw.strip();
        if (t.isEmpty()) return 0f;
        int slash = t.indexOf('/');
        if (slash < 0) {
            try { return Integer.parseInt(t); } catch (NumberFormatException e) { return 0f; }
        }
        String tail = t.substring(slash + 1).strip();
        if (tail.startsWith("*")) return 40f;
        try {
            return 18f + Integer.parseInt(tail) / 10f;
        } catch (NumberFormatException e) {
            return 18f;
        }
    }

    /** Accent-stripped, lowercase, American-spelling normalized string for name lookup. */
    static String norm(String s) {
        String n = Normalizer.normalize(s, Normalizer.Form.NFD).replaceAll("\\p{M}+", "");
        return n.toLowerCase(Locale.ROOT).replace("armour", "armor").trim();
    }

    private static Set<String> splitSet(String s) {
        Set<String> out = new HashSet<>();
        if (s.isEmpty()) return out;
        for (String p : s.split(",")) if (!p.isEmpty()) out.add(p);
        return out;
    }

    private static int[] decodeIntArray(String s, int len) {
        int[] a = new int[len];
        if (s.isEmpty()) return a;
        for (String p : s.split(",")) {
            int c = p.indexOf(':');
            if (c > 0) a[Integer.parseInt(p.substring(0, c))] = Integer.parseInt(p.substring(c + 1));
        }
        return a;
    }

    private static void decodeMods(String s, float[] mods, boolean[] hasMod) {
        if (s.isEmpty()) return;
        for (String p : s.split(",")) {
            int c = p.indexOf(':');
            if (c > 0) {
                int idx = Integer.parseInt(p.substring(0, c));
                hasMod[idx] = true;
                mods[idx] = Float.parseFloat(p.substring(c + 1));
            }
        }
    }
}
