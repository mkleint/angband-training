# `BcPolicyV2` Architecture & Training Plan

Created: 2026-12-04  
Target project: `angband-traning/` (Java 17, DJL 0.40.0 / PyTorch 2.7.1 on Apple M4 Pro MPS)  
Trace compatibility: **100% compatible with existing v3 `.btr.zst` traces** (no Angband C changes or trace re-collection required).

---

## 1. Motivation & Baseline Audit

### Baseline performance (`runs/sweep-20261204-102309/comparison.txt`)
- Best v1 config (`full-leave+0.5`): mean max depth **4.05**, median **2.0**, p90 **10.0**, max **15** (Warriors **8.86**, Hybrids **4.48**, Casters **2.12**).
- Borg ceiling in `data/20261119-213357` (244M decisions, 1,904 lives): mean max depth **17.65**, median **13**, p90 **43**, max **99**.
- `runs/bc-20261120-150204` trained for **1.88B decisions** (~7.7 epochs) at constant `lr = 3e-4` and plateaued at validation loss ~0.16 (action accuracy 82.9%).

### Where v1's 7,097,245 parameters actually go (`BcPolicy.java`)
| Component | Layer(s) | Params | Share |
|---|---|---:|---:|
| `screenNet` | 3 conv layers | 62k | 0.9% |
| `screenNet` | **Flatten `7,680 → 256` Linear** | **1,966k** | **27.7%** |
| `panelRowNet` | 4 row-conv layers | 82k | 1.2% |
| `panelHead` | **Flatten `4,608 → 256` Linear** | **1,180k** | **16.6%** |
| `cropNet` | 3 conv layers | 62k | 0.9% |
| `cropNet` | **Flatten `2,304 → 256` Linear** | **590k** | **8.3%** |
| `fuse` + `statsNet` | 2 Linear layers | 429k | 6.0% |
| `lstmX` + `lstmH` | 1-layer 512 LSTM | 2,099k | 29.6% |
| `decode` | Emb + GRU(256) + Linear(509) | 624k | 8.8% |

**Key structural flaws to fix in `BcPolicyV2`:**
1. **52.6% of v1 (3.74M params)** sits in three positional `Flatten → Linear` layers, while all 10 conv layers combined are only **2.9% (207k params)**.
2. **`screenNet` blurs incompatible screen regions:** 2D `stride=(2,2)` convs smear Row 0 (message line) into Row 1 (map) and Row 23 (status bar) into Row 22, have a small receptive field (~11×11), and force the CNN to OCR status words (`Poisoned`, `Cut`, `Blind`, `Confused`) that aren't in `stats`.
3. **`panelHead` (`4,608 → 256`) is order-sensitive and over-compressed:** inventory and monster-list rows shift constantly, so a positional linear layer must re-learn every item/monster at all 24 row positions. Meanwhile, the spells panel packs **two 40-char spells per row**, which `panelRowNet` currently merges into one 80-char line.
4. **Severe decoder bottleneck (`CTX_DIM = 64`, `DECODER = 256`) with no cross-attention:** multi-key actions (`*p<cursor moves>5`, `m<book><spell>`, `q<item>`) must unpack spatial coordinates, spells, and items out of a single static vector with 64-dim per-step context.
5. **Short memory horizon & missing step feedback:** 32-step truncated BPTT cannot backpropagate across town shopping trips (80–200 steps) or dungeon retreats, and `ObservationEncoder` does not pass previous action, `ΔHP`, `ΔSP`, or `Δturn == 0`.

---

## 2. Compatibility & Versioning Strategy

- Keep `BcPolicy` (v1) intact so existing checkpoints (`runs/bc-20261120-150204`) remain playable and directly comparable in `eval-sweep.sh`.
- Introduce a common interface (`PolicyBlock` or base class) implemented by both `BcPolicy` (v1) and `BcPolicyV2` (v2).
- Write a small `arch.txt` (or `model.properties`) into every training output directory (`arch=v2`, `hidden=768`, `decoder=512`, `stats=36`, etc.).
  - `BcTrain`: `--arch v1|v2` (default `v2` for new runs; auto-detected on `--resume`).
  - `BcPlay`: auto-detects `arch.txt` in the checkpoint directory (defaulting to `v1` when absent so old checkpoints work transparently).
- Existing v3 `.btr.zst` trace files are unchanged. All new features are extracted on-the-fly from `Snapshot` and per-lane/per-game previous-step state.

---

## 3. `BcPolicyV2` Architecture Specification

### 3.1 Enriched Observations (`ObservationEncoder` + `Batch`)

#### A. Screen & Panels (unchanged raw arrays in `Batch`, split cleanly inside `BcPolicyV2`)
- `screenChars`, `screenAttrs` `[B, T, 24, 80]`:
  - **Message line:** Row `0`, cols `0..79` → `[N, 80]`
  - **Body / Map grid:** Rows `1..22`, cols `0..79` → `[N, 22, 80]` (keeps full `22×67` dungeon map *and* menus/prompts when `has_@ == 0`, while cleanly excluding Row 0 messages and Row 23 status bar).
  - **Status bar:** Row `23`, cols `0..79` → parsed into explicit floats in `stats` (below).
- **Spatial coordinate channels for `mapNet`** (4 extra float channels `[N, 4, 22, 80]`, computed from `@` position `(px, py)` and cursor `(cx, cy)`):
  1. `y_norm` in `[-1, 1]`
  2. `x_norm` in `[-1, 1]`
  3. `dy_from_@`: `(y - py) / 22.0` (0 when `has_@ == 0`)
  4. `dx_from_@`: `(x - px) / 80.0` (0 when `has_@ == 0`)
  - Optionally 1 more binary channel `is_cursor` (`1.0` at `(cursorX, cursorY)` if in rows `1..22`) so targeting `*p` and menu cursors are unmistakable.
- **Deduplicated Panels** (split into two deduplicated tables in `Batch` so `SPELLS` is encoded natively as 48 half-width entries):
  - `fullPanelChars`, `fullPanelAttrs` `[U_full, 24, 80]` + `fullPanelIndex [B, T, 3]` (`INVEN`, `EQUIP`, `MONLIST`)
  - `spellPanelChars`, `spellPanelAttrs` `[U_spell, 48, 40]` + `spellPanelIndex [B, T]` (`SPELLS`: left col `0..39` = entries `0..23`, right col `40..79` = entries `24..47`)
  - Note: `SPELLS` only changes on ~0.5% of steps, so `U_spell` is tiny (~5–20 per batch), making its separate encoder nearly free.
  - Also store per-panel **non-empty row masks** (or derive on GPU from `row != all spaces`) so attention pooling ignores blank lines cleanly.

#### B. Enriched `stats` Vector (15 → 36 floats)
All extracted directly from `Snapshot` + previous step state (zeroed when `reset == 1`):

| Indices | Group | Features |
|---|---|---|
| `0..14` | Existing core stats (15) | `depth/50`, `max_depth/50`, `lev/50`, `max_lev/50`, `log(exp)/16`, `log(max_exp)/16`, `chp/mhp`, `log(mhp)/8`, `csp/msp`, `log(msp)/8`, `log(au)/16`, `food/20000`, `is_dead`, `has_@`, `is_caster` |
| `15..27` | Row-23 status flags (13) | `poisoned` (`Poisoned`), `cut_severity` (`Graze`=0.15, `Light Cut`=0.3, `Bad Cut`=0.45, `Nasty Cut`=0.6, `Severe Cut`=0.75, `Deep Gash`=0.9, `Mortal Wound`=1.0), `stun_severity` (`Stun`=0.4, `Heavy Stun`=0.75, `Knocked Out`=1.0), `blind` (`Blind`), `confused` (`Confused`), `afraid` (`Afraid`\|`Terror`), `paralyzed` (`Paralyzed!`), `halluc` (`Halluc`), `amnesiac` (`Amnesiac`), `speed_norm` (parsed sidebar `Fast (+N)`/`Slow (-N)` `/ 20f`, or `±0.5` from `Haste`/`Slow`), `recall` (`Recall`), `study_ready` (white `Study (n)`), `dtrap` (`DTrap`) |
| `28..29` | Sidebar combat cues (2) | `ac_norm` (parsed `AC` from cols `0..12` `/ 100f`), `mon_health_bar` (ratio of filled health bar in sidebar if visible, else `-1`) |
| `30..35` | Step deltas & prompt cues (6) | `delta_hp` (`(chp - prev_chp)/max(1,mhp)`), `delta_sp` (`(csp - prev_csp)/max(1,msp)`), `turn_frozen` (`1` if `turn == prev_turn`), `frozen_streak` (`min(streak, 20)/20f`), `delta_depth` (`clamp(depth - prev_depth, -1, 1)`), `cursor_on_@` (`1` if `has_@ && cursor == @`) |

*(Note: verify exact status strings against `angband/lib/gamedata/player_timed.txt` and `angband/src/ui-display.c` during implementation.)*

#### C. Previous Action Feedback (`[B, T, 2]` int64)
Tracked per lane in `BatchLoader` and per game in `BcPlay`, zeroed on `reset == 1`:
- `prevFirstToken`: first token of the previous decision (`0..VOCAB-1`, `PAD` on reset).
- `prevKey2OrItem`: first item token in the previous decision if it had one, else its second token (or `PAD` for 1-key actions).
- Embedded through the shared `tokenEmb` (or small dedicated embedding) and projected into `fuse`.

---

### 3.2 Encoders

Shared glyph embeddings: `charEmb` (`97 × 16`), `attrEmb` (`32 × 8`) → **24 channels** per cell (kept contiguous NCHW via the existing 2D reshape workaround for MPS).

#### 1. Message Line Encoder (`msgNet`, Row 0 `[N, 24, 1, 80]`)
- `Conv2d(24 → 48, k=(1,3), pad=(0,1))` + ReLU
- `Conv2d(48 → 64, k=(1,3), stride=(1,2), pad=(0,1))` + ReLU *(width 40)*
- `Conv2d(64 → 96, k=(1,3), stride=(1,2), pad=(0,1))` + ReLU *(width 20)*
- Global max pool + mean pool over width 20 (`96 × 2 = 192`) → `Linear(192 → 128)` + LayerNorm + ReLU.
- **Output:** `msgF [N, 128]`.

#### 2. Full Map / Body Encoder (`mapNet`, Rows 1–22 `[N, 24+5, 22, 80]`)
IMPALA-style 2D ResNet with coordinate channels (`29` input channels: `24` glyph + `y, x, dy_@, dx_@, is_cursor`):
- **Stage 1 (`22×80`):** `Conv(29 → 48, 3×3, s=1)` + `ResBlock(48)` *(2× 3×3 convs + residual skip)*
- **Stage 2 (`11×40`):** `Conv(48 → 64, 3×3, s=2)` + `ResBlock(64)` + `ResBlock(64, dilation=2)`
- **Stage 3 (`6×20`):** `Conv(64 → 96, 3×3, s=2)` + `ResBlock(96)` + `ResBlock(96, dilation=2)`
- **Aggregation (replaces v1's 1.97M-param flatten):**
  - Coarse layout branch: `Conv(96 → 16, 1×1)` → Flatten (`16 × 6 × 20 = 1,920`) → `Linear(1,920 → 192)` *(~369k params, 5.3× smaller than v1)*
  - Spatial multi-query attention branch: 4 learned spatial queries attend over the `120` spatial tokens of dim `96` → `384` → `Linear(384 → 128)`
  - Combine → `Linear(320 → 256)` + LayerNorm + ReLU.
- **Output:** `mapF [N, 256]`.
- Receptive field covers the full `22×67` dungeon viewport with preserved `@`-relative coordinates.

#### 3. Local Tactical Crop Encoder (`cropNet`, `21×21` around `@`, `[N, 24+2, 21, 21]`)
Input: `24` glyph channels + `2` relative coordinate channels `(dy/10, dx/10)` = `26` channels:
- **Stage 1 (`21×21`):** `Conv(26 → 48, 3×3, s=1)` + `ResBlock(48)` *(full 1-tile resolution around `@`)*
- **Stage 2 (`11×11`):** `Conv(48 → 96, 3×3, s=2)` + `ResBlock(96)`
- **Stage 3 (`6×6`):** `Conv(96 → 128, 3×3, s=2)` + `ResBlock(128)`
- **Aggregation:**
  - `Conv(128 → 16, 1×1)` → Flatten (`16 × 6 × 6 = 576`) + global max & mean (`256`) = `832` → `Linear(832 → 256)` + LayerNorm + ReLU.
- Also retain the `36` spatial tokens `[N, 36, 128]` (projected to `64`) if decoder spatial cross-attention is enabled in Phase 2B.
- **Output:** `cropF [N, 256]`.

#### 4. Panel Encoders (Permutation-Invariant Per-Panel Heads + Fixed Spells)
- **Full-width row encoder (`fullRowNet`, run once per distinct `U_full` panel `[U_full, 24, 24, 80]`):**
  - `Conv(24 → 32, 1×3)` → `Conv(32 → 64, 1×3, s=(1,2))` → `Conv(64 → 64, 1×3, s=(1,2))` → `Conv(64 → 64, 1×20)` → `[U_full, 24, 64]`.
  - Looked up per step via `fullPanelIndex` into `invenRows [N, 24, 64]`, `equipRows [N, 12, 64]` (rows `0..11`), `monRows [N, 24, 64]`.
- **Half-width spell encoder (`spellRowNet`, run once per distinct `U_spell` panel `[U_spell, 24, 48, 40]`):**
  - `Conv(24 → 32, 1×3)` → `Conv(32 → 64, 1×3, s=(1,2))` → `Conv(64 → 64, 1×3, s=(1,2))` → `Conv(64 → 64, 1×10)` → `[U_spell, 48, 64]`.
  - Looked up per step via `spellPanelIndex` into `spellRows [N, 48, 64]`.
- **Per-panel heads (replaces v1's `4,608 → 256` positional bottleneck):**
  - **`invenHead` (permutation-invariant):** 4 learned queries attending over `invenRows [N, 24, 64]` (blank rows masked to `-1e4`) + masked max pool (`64`) → `320 → Linear(192)` + LayerNorm + ReLU.
  - **`monHead` (permutation-invariant):** 4 learned queries attending over `monRows [N, 24, 64]` + masked max pool (`64`) → `320 → Linear(192)` + LayerNorm + ReLU.
  - **`spellHead` (permutation-invariant over 48 entries; book/slot letters are inside each entry's text):** 4 learned queries over `spellRows [N, 48, 64]` + masked max pool (`64`) → `320 → Linear(192)` + LayerNorm + ReLU.
  - **`equipHead` (fixed 12 slots `a..l`):** Flatten `equipRows [N, 12, 64]` (`768`) → `Linear(768 → 128)` + LayerNorm + ReLU.
- **Total panel output:** `192 + 192 + 192 + 128 = 704` dims (2.75× wider than v1, order-invariant for inventory/monsters/spells).

#### 5. Stats + Previous Action + Fusion + Recurrent Core
- `statsNet`: `stats (36)` + `raceEmb (12)` + `classEmb (12)` + `prevActionEmb (2 × 64 = 128)` = `188` → `Linear(188 → 192)` + LayerNorm + ReLU → `Linear(192 → 128)` + ReLU.
- `fuse`: concat `[mapF(256), cropF(256), msgF(128), panelF(704), statsF(128)]` = `1,472` → `Linear(1,472 → 768)` + LayerNorm + ReLU + residual MLP (`768 → 768 → 768`).
- **Recurrent core (`LSTM`, `HIDDEN = 768`, 1 layer):**
  - Keeping **1 wider layer (`768`)** rather than 2 narrower layers avoids doubling the sequential Java/DJL `for (t = 0..T)` dispatch overhead on MPS while still giving 2.25× v1's recurrent capacity.
  - Reset mask zeroing `(h, c)` at `reset == 1` stays identical to v1.
  - **Truncated BPTT length:** increase default `--steps` from `32` → **`64`** (with `--lanes 16` for same 1,024 decisions/batch, or `--lanes 24` / `32` if MPS throughput scales well).

#### 6. Key Sequence Decoder (`DECODER = 512`, `CTX_DIM = 256`) + Cross-Attention
- `tokenEmb`: `509 × 96`
- `ctxProj`: `Linear(768 → 256)` *(4× v1's 64)*
- `initProj`: `Linear(768 → 512)` + `tanh` *(2× v1's 256)*
- `decoder`: 1-layer GRU (`input = 96 + 256 = 352`, `state = 512`)
- **Cross-attention over entity memory (Phase 2B):**
  - Build a compact per-step memory bank `mem [N, M, 64]` from `invenRows (24)` + `monRows (24)` + `spellRows (48)` (`M = 96`; optionally `+ 36` crop tokens = `132`), with blank rows masked out.
  - At each decoder step `l`, project GRU output `y [N, L, 512] → Q [N, L, 64]`, compute scaled dot-product attention `A = softmax(Q · K^T / 8 + mask)`, context `C = A · V [N, L, 64]` (or 4 heads × 32 = 128).
  - Final logits: `out(concat(y [512], C [128]) → 509)`.
  - Because `L` is small (typically 1–12 tokens per batch), this is a single small batched `matMul` on MPS and lets the decoder directly attend to the exact item, spell, or monster it is targeting/using.

---

### 3.3 Parameter Budget Comparison (v1 vs v2)

| Block | v1 (`BcPolicy`) | v2 (`BcPolicyV2`) | Notes |
|---|---:|---:|---|
| Embeddings | 35k | ~52k | Larger token/race/class dims |
| `screenNet` / `mapNet` | 2.03M (97% flatten) | ~1.25M (70% conv/ResNet) | Much deeper, full-map RF, CoordConv |
| `cropNet` | 0.65M (90% flatten) | ~0.85M (75% conv/ResNet) | Full-res Stage 1 + 3 ResBlocks |
| `msgNet` | *(mixed into screen)* | ~0.12M | Clean Row-0 1D text encoder |
| Panels + Heads | 1.26M (93% flatten) | ~0.68M | Permutation-invariant + 48-entry spells |
| `stats` + `fuse` | 0.43M | ~2.35M | 36 stats, prev action, 768 fuse + res MLP |
| LSTM core | 2.10M (`H=512`) | ~4.72M (`H=768`) | 2.25× recurrent capacity, 1-layer fast loop |
| Decoder + Cross-Attn | 0.62M (`D=256, C=64`) | ~2.15M (`D=512, C=256`) | 4× context, panel/crop cross-attention |
| **Total** | **7.10M** | **~12.2M** | **~1.7× params, far better allocation** |

Expected MPS training throughput on M4 Pro: **~1,800–2,800 decisions/s** (vs ~3,800 on v1), to be benchmarked in `scratch/bc-v2-bench/` before committing to a full run.

---

## 4. Paired Training & Data Pipeline Upgrades (`BcTrain` + `BatchLoader`)

Do these alongside `BcPolicyV2` so the new architecture isn't bottlenecked by v1's training issues:

1. **Cosine LR schedule with linear warmup:**
   - Warmup over first 2,000 batches (`0 → 3e-4`), cosine decay to `1e-5` over `--total-decisions` (stored/computed from global batch index so `--resume` continues the curve instead of jumping back to `3e-4`).
   - Run longer chunks (or persist optimizer state if DJL allows; otherwise increase chunk size from 20M → 50M–100M decisions so Adam momentum isn't wiped frequently).
2. **Action-importance weighting in cross-entropy (`BcTrain`):**
   - Single-key movement (`1–9`) is ~87% of Borg decisions.
   - Apply per-decision loss weight `w`:
     - Base `w = 1.0` for single-key movement (`1–9`, `.`, `,`).
     - `w = 2.5` for non-movement / multi-key / combat / item / spell / stair actions (`q`, `r`, `u`, `a`, `z`, `m`, `f`, `*`, `>`, `<`, `R`, `w`, etc.).
     - Additional `×1.5` multiplier when in danger (`chp/mhp < 0.5`, `Poisoned`, `Cut`, `Blind`, `Confused`, `Afraid`, or `Stun`).
   - Normalize loss by `sum(w * validTokens)` so LR scale stays stable.
3. **Trajectory quality filtering & early-game stratification (`BatchLoader`):**
   - **Trim death tails:** buffer the last `K = 50` records per life and drop them when `isDead == 1` is seen (removes fatal Borg blunders).
   - **Stratified early-game sampling:** recall that in `data/20261119-213357`, 86.3% of turns are from depth 20+ runs while depth 0–9 is only 3.3%. Add an option (e.g. `--early-oversample`) or pre-indexed life manifest so early-game segments (`depth <= 10`, especially casters) from lives reaching `max_depth >= 10` get ~25–35% of training batches instead of ~3%.
4. **Live `BcPlay` fixes (independent of v2, but needed for fair evaluation):**
   - Fix **auto-wield oscillation** (Game 37 had 1,717 auto-wields in `full-leave+0.5/games.csv` — add per-slot cooldown / hysteresis or forbid re-wielding a recently unwielded item).
   - Mitigate **town store re-entry loops** (several games had 500–1,873 store visits — add a per-store cooldown until the player gains gold/levels or descends/returns from the dungeon).

---

## 5. Phased Implementation & Verification Plan

### Phase 0: MPS Micro-Benchmark (`scratch/bc-v2-bench/`)
- Verify all new DJL 0.40.0 ops work cleanly and fast on `Device.of("mps", 0)`:
  - `Conv2d` with `dilation=(2,2)` (forward + backward)
  - `LayerNorm` (or custom RMSNorm/LayerNorm via `mean`/`sub`/`rsqrt` if DJL's `LayerNorm` has MPS quirks)
  - Batched `matMul` + `softmax` for multi-query attention pooling & decoder cross-attention
- Measure forward+backward ms/batch for `16×64` and `32×64` batches on MPS. Target: ≥ 1,800 decisions/s.

### Phase 1: Enriched Observation & Batch Pipeline
- Add status-bar + sidebar parser (`StatusParser`) and unit test it against real snapshots from `data/20261119-213357` (verify exact match rates for `Poisoned`, `Cut`, `Stun`, `Blind`, `Confused`, `Afraid`, `Fast`/`Slow`, `AC`, `Study`, etc.).
- Extend `ObservationEncoder`, `Batch`, `BatchTensors`, and `BatchLoader` with:
  - 36 `stats` (keeping v1's first 15 unchanged so v1 can simply slice `:15`!)
  - `prevAction [B, T, 2]`
  - Separate `fullPanel` (`U_full, 24, 80`) and `spellPanel` (`U_spell, 48, 40`) deduplication (or keep v1 compat path cleanly)
  - Death-tail trimming (`K = 50`) and per-step loss weights `actionWeight [B, T]`.
- Update `BcDataCheck` to validate all new tensor shapes, value ranges, status parsing coverage, and loader throughput.

### Phase 2: `BcPolicyV2` Implementation
- **2A (Core v2 without decoder cross-attention):** `msgNet`, `mapNet` (IMPALA ResNet + CoordConv), `cropNet` (ResNet), `fullRowNet` + `spellRowNet` + 4 per-panel heads, `statsNet` + `fuse`, `HIDDEN = 768` LSTM, `DECODER = 512` / `CTX_DIM = 256` GRU.
- **2B (Decoder cross-attention):** add entity-memory cross-attention from GRU output to `[invenRows, monRows, spellRows]` (+ optional crop tokens).
- Wire `--arch v1|v2` + `arch.txt` into `BcTrain`, `BcPlay`, `train-bc.sh`, `play-bc.sh`, and `eval-sweep.sh`.
- Run a **10M-decision smoke train** on MPS (~1 hour) and verify:
  - Validation loss and exact action accuracy beat v1 at the same 10M-decision mark (`bc-9766`).
  - `BcPlay` runs cleanly on MPS with zero NaNs, zero shape errors, and fast inference.

### Phase 3: Full Training & A/B Evaluation
- Train `BcPolicyV2` for **200M–300M decisions** with cosine LR decay (`3e-4 → 1e-5`), `--steps 64`, action weighting, and death-tail trimming.
- Run `scripts/eval-sweep.sh --preset default --games 60` (same `--seed 1`) and compare directly against `runs/sweep-20261204-102309/comparison.txt`:
  - Key metrics to watch: overall `d_mean` / `d_p90`, **caster depth** (target: break well past v1's 2.12), **temperature curve** (does `t=0.5 / 0.8` stop collapsing?), and **poison / fatal-wound death share**.

### Phase 4: Next Stage After `BcPolicyV2` Baseline
Once `BcPolicyV2` is validated as the stronger backbone:
1. **Borg-Oracle DAgger** on `BcPlay`-visited states (cures remaining covariate shift).
2. **Outcome-Weighted Self-Play (AWR/ReST) → Online PPO with KL-to-BC** (add a scalar value head on top of `BcPolicyV2.core()`'s 768-dim LSTM output).

---

## 6. Expected Files to Create / Modify

**New files:**
- `angband-traning/scratch/bc-v2-bench/` — standalone MPS op & throughput benchmark
- `angband-traning/java/src/angband/training/bc/StatusParser.java` — parses Row 23 status flags + sidebar AC/speed/health bar
- `angband-traning/java/src/angband/training/bc/PolicyModel.java` — shared interface for `BcPolicy` (v1) and `BcPolicyV2` (v2)
- `angband-traning/java/src/angband/training/bc/BcPolicyV2.java` — new architecture

**Modified files:**
- `angband-traning/java/src/angband/training/bc/ObservationEncoder.java`
- `angband-traning/java/src/angband/training/bc/Batch.java`
- `angband-traning/java/src/angband/training/bc/BatchTensors.java`
- `angband-traning/java/src/angband/training/bc/BatchLoader.java`
- `angband-traning/java/src/angband/training/bc/BcTrain.java` (cosine LR, action weighting, `--arch`, `arch.txt`)
- `angband-traning/java/src/angband/training/bc/BcPlay.java` (auto-detect `v1`/`v2`, track per-game deltas/prev-action, fix auto-wield oscillation & store re-entry cooldown)
- `angband-traning/java/src/angband/training/bc/BcDataCheck.java`
- `angband-traning/scripts/train-bc.sh` (pass `--arch`, `--total-decisions`, larger default chunk size)

---

## 7. Experiment 1 Post-Mortem & Revisions (2026-12-05)

First 50M run (`runs/bc-20261204-153126`) + sweep (`runs/sweep-20261205-070215`) revealed two clear failure modes in the initial v2 setup, alongside strong positive signal from the vision/panel/cross-attention backbone:

- **What worked:** Even at 50M decisions (0.2 epochs vs v1's 1.88B), `BcPolicyV2` reached ~0.207 val loss / ~80% action accuracy, learned `G` (study) on turn 1 by itself, and executed accurate multi-tile ranged targeting (`*p3333336665maa5`). Both `BcPlay` fixes worked (auto-wield max dropped 1,717 → 22; store visits dropped ~4×).
- **What broke live play (`stuck%` 30–78%, `starv%` 10–17%, `d_mean` 1.58):**
  1. **`prevAction` + `frozen_streak` caused Causal Confusion:** Because `a_t == a_{t-1}` on ~80% of Borg steps, the 192-dim `prevAction` input became a copy shortcut. On any wall bump (`1`), futile tunnel (`T9`), or rest (`R*<Enter>`), it locked the policy into infinite repeat loops (especially at lower temperature: 78.3% stuck at `t=0.0`).
  2. **`nonMoveWeight = 2.5` × `dangerMult = 1.5` distorted action probabilities:** Inflated softmax probability of multi-key non-movement commands — `R*<Enter>` jumped 40× (`0.43% → 17.1%`), `T1..T9` jumped >100× (`<0.2% → 15–35%`), and `<Esc>` spam / 32-key truncations jumped from 15 to 1,777–2,989.
- **Fixes applied (2026-12-05):**
  - Removed `prevAction`, `turn_frozen`, and `frozen_streak` (`ObservationEncoder.STATS = 34`).
  - Reset defaults to unweighted cross-entropy (`--non-move-weight 1.0 --danger-mult 1.0`).
  - Use a larger cosine horizon (e.g. `--total-decisions 250000000`) when running 50M chunks so LR doesn't collapse prematurely before 1 epoch.

---

## 8. Experiment 2 Post-Mortem & Stability Upgrades (2026-12-06)

Second 50M run (`runs/bc-20261205-132338`, `lr 3e-4` with 250M cosine horizon) + sweep (`runs/sweep-20261206-065414`) fixed the causal-confusion stuck rate (`bc-only` stuck dropped `31.7% → 4.0%`), but `bc-48829.params` still suffered `starv%` 15–30%, `froz%` 12–33%, `d_mean` 1.12–1.34, driven by `T3` (12–35% of all actions) and `R100<Enter>` (2.6–5.1%).

### Root-Cause Diagnosis (`scratch/diag-v2/`)
Parity checks ruled out any inference or MPS bug (`forward(T=4)` vs `core+decode(T=1)` diff = `1.2e-5`; CPU vs MPS diff = `1.2e-5`). Instead, probing checkpoints `bc-30000..bc-48829` exposed severe **checkpoint-to-checkpoint recency variance** at near-peak LR (`2.74e-4` at 50M):
1. **16 correlated lanes at high LR:** With `16×64`, each lane is 6.25% of every gradient step while streaming one character for hundreds of consecutive batches. Rare-action clusters in the last ~800 batches overwrote stationary/town predictions (`tf` at 36k, mild `T4` at 46k, `R100<Enter>` + `T3` at 48.8k).
2. **Unfiltered time-advancing Borg loops:** `FrozenTurnFilter` only drops `dt == 0` runs, letting 10,000-step dungeon `R&<Enter>` + buff loops (`1,960+/2,000` rests), town `R100<Enter>` clusters (`259/1,062` town steps), and dense `T*` bursts straight into training.
3. **Early-game scarcity (`3.11%`) + LSTM stationary attractor:** `d=0 clvl=1` is 1.72% and `d=1..3 lv<=3` is 1.39% of traces (~1.5M early-game decisions in 50M vs ~58M in v1's 1.88B run).

### SWA Confirmation (`scratch/diag-v2/sweep-swa-quick`, 60 games/config, `--seed 1`)
Averaging `bc-40000..bc-48829` (zero retraining) immediately eliminated the recency spikes and matched/exceeded v1 (1.88B) at 50M decisions:

| Config | Metric | `bc-48829` (raw, 50M) | **`swa-40-48829` (50M)** | v1 (1.88B) |
|---|---|---:|---:|---:|
| `bc-only` | `d_mean` / `d_max` | 1.32 / 7 | **2.40 / 15** | 2.42 / 14 |
| | `stuck%` / `starv%` / `froz%` | 4.0% / 20.0% / 16.6% | **0.0% / 0.0% / 9.4%** | 0.0% / 0.0% / 7.1% |
| `full-t1.0` | `d_mean` / `d_max` | 1.23 / 3 | **3.08 / 20** | 3.37 / 13 |
| | `stuck%` / `starv%` / `froz%` | 5.5% / 22.0% / 23.1% | **0.0% / 3.3% / 6.5%** | 3.3% / 5.0% / 5.3% |
| `full-t0.7` | `stuck%` / `starv%` / `froz%` | *(t0.8: 6.5%/30.5%/17.1%)* | **0.0% / 5.0% / 6.0%** | *(t0.8: 10%/0%/6.7%)* |

### Fixes Implemented (2026-12-06)
- **`BorgLoopFilter.java` + LSTM seq-gap reset (`BatchLoader`):** Rolling 64-step window drops rest-spam (`>= 40/64` until `<= 8/64`) and tunnel-spam loops, caps consecutive identical non-move actions at 12, and resets LSTM state on any sequence gap `> 20` caused by dropped runs.
- **CPU-side EMA weights (`BcTrain` + `BcPlay`):** `--ema-decay 0.9995` (updated every 10 batches, ~48 MB RAM, zero MPS overhead), validated on MPS (`validation (ema)`), saved alongside live weights as `bc-ema-NNNN.params`, and resumed across chunks. `BcPlay` automatically prefers `bc-ema-*.params` when given a run directory (`--raw` overrides).
- **Doubled lane diversity (`--lanes 32 --steps 64`, `--warmup-batches 1000`):** Same ~1,420 dec/s throughput on MPS with half the single-lane gradient dominance.
- **Early-game lane stratification (`--early-frac 0.25 --early-max-lev 8` in `BatchLoader`):** 25% of lanes stream unbroken early-game lives from record 0 while `clvl <= 8` (bailing to the next file after 15k consecutive `clvl > 8` records), raising early-game exposure from ~3% to ~35%.

---

## 9. Experiment 3 Audit & Updated Next Steps (2026-12-11)

Full 250M-decision v2 training (`runs/bc-20261206-164452`, val loss `0.173`, action acc `82.7%` via `bc-ema-122074.params`), retrained auxiliary modules (`gear-20261210-135609`, `store-20261210-140759`), and live play hardening (`b37f563`, `ae37503`) completed the initial Phase 3 rollout:

| Sweep | Scope | Model + Modules | Best Config | `d_mean` | `d_p90` | `d_max` | `stuck%` | `starv%` |
|---|---|---|---|---:|---:|---:|---:|---:|
| `sweep-20261204-102309` | 60 random | v1 (1.88B) + old gear/store | `full-leave+0.5` | 4.05 | 10.0 | 15 | 5.0% | 1.7% |
| `sweep-20261209-064141` | 200 random | v2 (250M) + old gear/store | `full-leave+0.5` | 2.76 | 6.1 | 15 | 3.5% | 8.0% |
| `sweep-20261210-061316` | 50 `--fixed` | v2 (250M) + old gear/store | `gear-autowield` / `full-t1.0` | 5.62 / 4.90 | 11.0 / 10.1 | 16 | 8.0% / 10.0% | 4.0% / 2.0% |
| `sweep-20261210-190731` | 50 `--fixed` | v2 (250M) + **new** gear/store | `full-t1.0` | **6.00** | **13.0** | **24** | 6.0% | 8.0% |

*(Note: `b37f563` and `ae37503` were committed on Dec 11 after `sweep-20261210-190731` finished and have not been swept yet.)*

### Status Audit of Section 4 ("Paired Training & Live Fixes")

| Item | Status | Assessment / What Still Needs Work |
|---|---|---|
| **Cosine LR schedule with warmup** | **Done** (`BcTrain.CosineSchedule`, `3e-4 → 1e-5`, warmup `1000`, global-batch resume) | Working well. Minor upgrade: `scripts/train-bc.sh` still defaults to `CHUNK=20M`, which reset Adam moments 11 times during `bc-20261206-164452`. Since training RSS stayed flat at `4.5–5.0 GB` across an 8h 50M chunk, bump default `CHUNK` to `50M–100M`. |
| **Action-importance loss weighting** | **Implemented, tested, reverted to `1.0 / 1.0`** | **Do not re-enable broad `--non-move-weight`.** Exp 1 proved `2.5 × 1.5` badly miscalibrates `t=1.0` sampling (`R*` 40×, `T*` >100×, `<Esc>` spam). If poison/low-HP deaths remain after fixing death-tail trimming, prefer Borg-Oracle DAgger (or at most a mild danger-only `--danger-mult 1.25–1.5` with `--non-move-weight 1.0`). |
| **Death-tail trimming (`K = 50`)** | **Implemented, but silently broken (`0 deaths` dropped!)** | **High-ROI fix.** `DeathTailFilter.java` waits for `r.snapshot().isDead()`, which **never appears** in v3 traces (`borg.c` never calls `borg_think()` while `player->is_dead`; `borg-trace.c` just increments `life` on respawn). `bc-20261206-164452/train.log` confirmed `death-tail: dropped 0 (0 deaths)` across all 250M steps. Fix: drop the buffered `K = 50` tail on `r.life() != bufLife` (guarding `lastMaxDepth < 100`), flushing only at file EOF. |
| **Early-game stratified sampling** | **Implemented, but needs quality gating** | **Worth refining before next BC run.** Current `early-lanes` (`--early-frac 0.25 --early-max-lev 8`) raised `clvl <= 8` to ~35%, but (a) streams *all* early lives including doomed `clvl 1–3` Borg deaths (which were unfiltered due to the `DeathTailFilter` bug), and (b) always starts at record 0 of each file, oversampling each file's first life. Add a lightweight cached life manifest to sample only early segments from lives reaching `max_depth >= 5` (or `max_clvl >= 8`) across the whole file, and lower `--early-frac` to `0.15–0.20`. |
| **Auto-wield oscillation + store re-entry loops (`BcPlay`)** | **Done & hardened (`817aa53`, `b37f563`, `ae37503`)** | Per-slot cooldown (20 acts), `recentlyRemovedKey` anti-ping-pong (250 acts), light/fuel-swapping guard, turnless gear-block loop breaker (`MAX_CONSECUTIVE_GEAR_BLOCKS = 4`), and 120-action `recentStoreDoors` cooldown. Minor optional polish: `blockStoreReentry` currently blocks single-key digits at `k == 0`, not `+dir`/`;dir` run prefixes. |

### Prioritized Next Steps

1. **Benchmark Dec 11 `BcPlay` fixes (`b37f563` + `ae37503`) with new Gear & Store models (no retraining):**
   - Run a paired `--fixed` sweep (`--games 50 --seed 20`, comparing directly to `sweep-20261210-190731`) and a random-class sweep (`--games 60–200 --seed 1`, comparing to `sweep-20261209-064141` and `sweep-20261204-102309`) with `bc-20261206-164452` + `gear-20261210-135609` + `store-20261210-140759`.
   - Confirm `auto-wield-anomalies.txt` is eliminated and check whether `stuck%` / `starv%` drop across Warriors, Hybrids, and Casters.
   - Audit `store-20261210-140759` behavior if `store-only` or `starv%` lags (its qualitative probe showed `SELL 10 CLW (p=0.98)` at L1/80 AU and `BUY 40 Torches (p=0.93)` when already holding 5 torches).
2. **~~Fix the BC data pipeline before any further BC training~~ — Done (2026-12-11):**
   - **Fixed `DeathTailFilter.java`:** drops the buffered `K = 50` tail on mid-file `r.life() != bufLife` transitions (guarding `bufMaxDepth < 100`), flushing only on file EOF. Verified via `DeathTailFilterTest` and `BcDataCheck` (`death-tail: dropped 300 (6 deaths)` in 409k decisions vs `0` across 250M previously).
   - **Added `LifeIndex.java` + quality-gated early-game lanes (`BatchLoader`, `BcTrain`, `BcDataCheck`):** scans/caches `<trace>.lives` sidecars (`0.02s` cached load across all 173 files / 2,069 lives / 244.5M records; 1,222/2,069 = 59.1% reach `maxDepth >= 5`, filtering out 847 early splats including 67.3% of class-2 lives). Early lanes (`--early-frac 0.20 --early-max-lev 8 --early-min-depth 5`) now start at a random qualifying life per file and fast-forward directly between qualifying lives via zero-allocation `TraceReader.skipRecords()`.
   - **Bumped `CHUNK` in `scripts/train-bc.sh`** from `20M` → `50M` (and added `--early-min-depth` to `value_opts`).
3. **Clean BC v2.1 polish vs. moving directly to Phase 4A (Borg-Oracle DAgger):**
   - *Optional fast validation:* fine-tune `bc-20261206-164452` (or run a 50M–100M polish at lower LR, e.g. `1e-4 → 1e-5`) with the fixed `DeathTailFilter` + quality-gated early lanes to test whether unfiltered early deaths caused the random-class dip (`2.76` vs 50M SWA `3.08`).
   - *Highest-leverage next milestone (Phase 4A — Borg-Oracle DAgger):* Pure offline BC is already near the Borg trace accuracy ceiling (`0.173` val loss, `82.7%` exact action acc) while still suffering covariate shift (temperature collapse at `t <= 0.8`, starvation/poison deaths, fragile casters). Recording `BcPolicyV2` rollouts and querying the Borg on visited states—especially recovery, low-HP/status, and early caster states—directly fixes out-of-distribution failures that offline loss weighting cannot.
4. **Phase 4B (Post-DAgger):** Outcome-weighted self-play (AWR/ReST) or online PPO with KL-to-BC on top of `BcPolicyV2.core()`'s 768-dim LSTM. See [`phase-4b-rl-guide.md`](phase-4b-rl-guide.md).



