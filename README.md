# FoveaWHT-UI v3

**A 1.66 M-parameter spectral foveal detector for UI screens.** On 200 held-out synthetic 1920×1080 screens it reaches **0.799 mAP@50 in FP32 / 0.794 in BF16**; on a 350-page held-out real-web split it collapses to **0.0022 mAP@50**. The GPU path (normalized tensor → decoded boxes) runs in **2.24 ms per 1080p frame on an RTX 5060 Ti** (BF16 stem, CUDA Graph around forward + Top-K candidate packing, CPU dedup outside the graph, median over static GPU-resident input), measured against **10.45 ms** for v2 on the same GPU.

Quantitative results below are taken from saved JSON/JSONL artifacts in `results/` and `demo_out/`. The protocol boundaries are stated with each result and collected in [§6](#6-limitations-and-threats-to-validity); the most important are repeated here.

## Summary

- **Architecture.** 16×16 RGB→YCoCg→Walsh–Hadamard spectral stem (0 learnable parameters) → per-tile linear projection → spatial-context **foveal router** (top-512 of 8,160 tiles at 1080p) + 64 pooled periphery tokens (8×8 grid) → 4 transformer blocks with shifted sequency gating and 2D normalized RoPE → anchor-free heads + a separate **coarse card head** on the 8×8 grid. No full-grid NMS; a fixed Top-K (64 foveal + 8 coarse) candidate pack runs inside the CUDA Graph, followed by class-aware greedy IoU dedup on the CPU.
- **Synthetic detection.** BF16 reference decode: **0.7943 mAP@50 / 0.5721 mAP@50–95**, card AP@50 **0.6583** (v2: 0.6628 / 0.4684, card 0.2074). FP32 is **0.7991 / 0.5747**. The fast fixed-Top-K decode was checked against the reference decode on GTX 1650 FP32: **0.7988 / 0.5744** (reference 0.7987 / 0.5744).
- **Router target missed.** Top-M recall of non-card UI tiles is **0.537** in FP32 / **0.535** in BF16 (v2: 0.410) against the v3 target of 0.75+; oracle ranking of the same target reaches 0.9276 (upper bound 0.9333). We report the miss rather than retune the target.
- **Real-world transfer fails.** On 350 live pages from 336 URLs / 37 domains, with DOM-heuristic labels never used for training or selection, v3 scores **mAP@50 0.0022** (reference decode, BF16). YOLOv8n and YOLO11n fine-tuned from COCO-pretrained weights on the same synthetic training split score **0.1012** and **0.0902** on the same real split. Fovea is 42–47× worse than YOLO in real mAP@50; the synthetic numbers are an architecture/domain result, not a production UI-perception claim.
- **Temporal Delta-WHT is hardware- and precision-dependent.** With the per-tile mean-or-max change test it gives **1.22× speedup with 0/90 detection mismatches on GTX 1650 FP32**, but **0.98× (no win) with 25/90 detection-set mismatches on RTX 5060 Ti BF16**. The optional frame gate is faster (2.47–3.16×) but **lossy** (85–89 of 90 frames differ from full recompute) and is off by default on sm_80+.
- **Timing boundary.** "e2e" and the split-screen latency measure the **GPU path**: a normalized float GPU tensor → decoded pixel boxes, including graph replay, D2H of ≤72 candidates, CPU threshold/dedup and pixel scaling. They **exclude screen capture, host image decoding/resizing/normalization and H2D transfer**. YOLO's `predict()` timings start from a CPU image and include preprocessing and H2D transfer (but not screen capture). See [§3.3](#33-latency-and-peak-memory) and [§6](#6-limitations-and-threats-to-validity).

![FoveaWHT-UI v3 animated pipeline on unseen en.wikipedia.org](demo_out/foveawht_linkedin_demo_rtx.gif)

![FoveaWHT-UI v3 at a glance](assets/fig_v3_summary.png)

---

## 1. Model

UI screens consist largely of axis-aligned rectangles, flat fills, sharp edges and sparse foreground structure. FoveaWHT-UI exploits this in three steps: a fixed spectral front-end, a learned per-tile router that keeps only a small foveal set of tokens, and a compact transformer head over those tokens plus a fixed coarse grid.

Background: v2 was trained from scratch on synthetic screens. **v3 is a continuation of v2**, not an independent from-scratch run: stage v3 initializes from the v2 checkpoint, resets the router and adds the coarse head; stage v3r fine-tunes all weights for 6 more epochs (see [§4](#4-training)). Consequently, v2→v3 deltas combine several changes and are not a per-component ablation.

| Component | What it computes | Source |
|---|---|---|
| **Fused spectral stem** | `RGB → YCoCg → 16×16 block WHT` per tile → 768-d tile vector (3 channels × 256 coefficients); **0 learnable parameters**. On sm_80+ one Triton kernel runs BF16 inputs with FP32 accumulation; elsewhere a torch FP32 reference implements the same math. | `foveawht_ui/stem.py` |
| **Token projection** | `Linear(768 → 192)` + LayerNorm per tile. | `foveawht_ui/model.py` |
| **Spatial-context foveal router** | On the tile grid (120×68 at 1080p): `1×1 Conv 768→64`, two residual depthwise-separable 3×3 blocks (dilations 1 and 2), `1×1 → 1` logit. Trained with sigmoid focal BCE (γ=2) plus a pairwise ranking loss on a soft target (non-card UI tiles 0.85, object-centre tiles 1.0, card interiors 0; see `targets.py`). Hard top-$M$, $M=\min(512,\lceil0.20N\rceil)$, multiplied by the router gate $\sigma(s_i)$. At 1080p: 512 of 8,160 tiles (92.94% pruned). | `foveawht_ui/model.py`, `targets.py`, `losses.py` |
| **Periphery tokens** | 8×8 adaptive average pooling over the full token grid → 64 tokens (always kept; global context). | `foveawht_ui/model.py` |
| **Shifted sequency gating** | Per 16-channel chunk, WHT → cyclic sequency roll `(1+3·layer) mod 16` → channel gate $(γ + σ(W_g x))$ → inverse WHT, with residual around the block. | `foveawht_ui/model.py` |
| **Transformer backbone** | 4 blocks, dim 192, 6 heads, MLP ratio 2, pre-LayerNorm residuals; SDPA attention with 2D axial RoPE on normalized coordinates $(x/W, y/H)\in[0,1]^2$ (64 cycles/screen). Final LayerNorm and heads stay FP32 under BF16 inference. | `foveawht_ui/model.py` |
| **Anchor-free foveal head** | Per selected token: centerness (1), box $(l,t,r,b)$ via softplus (4), 5-class logits, safe-click offset $(Δx,Δy)$ (2). Boxes are normalized to the padded canvas. | `foveawht_ui/model.py` |
| **Coarse card head** | Separate head on the 64 periphery tokens with its own centerness, box and click outputs (class fixed to `card`), so large cards/modals are not limited to a 16-px foveal grid. Decoded as up to 8 coarse candidates. | `foveawht_ui/model.py`, `decode.py` |
| **Fast decode / CUDA Graph** | 3×3 centerness local-max → fixed `topk(64)` foveal peaks + `topk(8)` coarse peaks → packed `[1, 72, 10]` tensor. Forward + local-max + top-K + packing are captured in one CUDA Graph. CPU does centerness threshold, class-aware IoU greedily dedup (0.55) and box/click pixel scaling. | `foveawht_ui/decode.py`, `fast.py` |
| **Temporal Delta-WHT** | Per-tile cache of stem features and projected tokens. A tile is re-transformed/re-projected iff mean $|Δ\text{pixel}| > τ$ **or** max $|Δ\text{pixel}| > τ_{\max}$ ($τ=2.5×10^{-4}$, $τ_{\max}=0.02$). Backbone, heads and decode still run every frame. Optional `--frame-gate` reuses the previous frame's output below `gate_frac=0.002` changed tiles. | `foveawht_ui/delta.py` |

Architecture diagram:

![FoveaWHT-UI v3 arXiv-style architecture](assets/arxiv_fig1_architecture.svg)

**Model configuration.** 1,661,524 parameters; dim 192; depth 4; 6 heads; MLP ratio 2; 16×16 tiles; `route_budget=512`, `route_frac=0.20`; 8×8 periphery; `router_kind=spatial`, `router_channels=64`, `router_dil2=2`; `coarse_head=true`; `rope_cycles=64`; 5 classes (`button`, `input`, `icon`, `text`, `card`). Final checkpoint: `weights/ui_v3_best.pt` (6.4 MB; epoch 6 of stage v3r; optimizer state stripped). The v2 checkpoint is included as `weights/ui_v2_best.pt`.

---

## 2. Protocol

### 2.1 Data splits

| Split | Images | Boxes | Boxes/img | Labels | Role |
|---|---|---|---|---|---|
| Synthetic train | 2,000 | 44,850 | 22.43 | renderer DOM (`getBoundingClientRect`) | training only (not shipped; regenerate with Playwright) |
| Synthetic val | 200 | 4,550 | 22.75 | renderer DOM | checkpoint/threshold selection and all synthetic metrics |
| Real test | 350 pages | 28,372 | 81.06 | DOM heuristic on live pages | **held out**: never used for training, checkpoint or threshold selection; final evaluation only |

- **Synthetic screens** (`synth/generate_screens.py`): 8 randomized HTML/CSS layout families at 1920×1080 rendered in headless Chromium; boxes and click points come from `getBoundingClientRect()` on tagged elements. Class counts: synthetic val button 1,277, input 384, icon 1,083, text 931, card 875.
- **Real test split** (`synth/generate_real.py`): 350 rendered pages from 336 unique URLs across 37 domains (Wikipedia, GitHub, Hacker News, MDN, framework docs, shadcn, Linear, Notion, Figma, Slack, Stripe, BBC, Coursera, etc.), 59 MB. Class counts: button 3,963, input 221, icon 2,656, text 20,979, card 553. Boxes are **DOM-heuristic projections, not human-verified annotations**: text/icon/card boundaries are approximate, nested elements can overlap, and elements hidden behind other content may still be labeled.
- **No separate synthetic test split exists.** Both the checkpoint (v3r epoch 6) and the headline threshold (0.10) were chosen on synthetic val. The real split was untouched until final evaluation of the fixed checkpoint.

### 2.2 Metrics

**Detection mAP.** Boxes are matched in pixel coordinates to the DOM boxes. Per class, detections are traversed greedily and matched to unmatched GT boxes at the IoU threshold; precision–recall is integrated for IoU thresholds 0.50:0.05:0.95. `mAP@50` and `mAP@50–95` average over the 5 classes (all present). Unless stated otherwise the operating threshold is **centerness ≥ 0.10** after 3×3 local-max pooling and class-aware greedy IoU dedup at 0.55.

**Decode path and ranking key (important).** The detection tables use the **reference decode** (`decode()`): all 3×3 local-max centerness peaks among the 512 selected foveal tokens and 64 coarse tokens, then threshold + class-aware greedy IoU dedup. The **fast path** (`pool_topk`) keeps a fixed top-64 foveal + top-8 coarse peaks before the same CPU threshold and dedup; it is the path used for the CUDA Graph. We validated the fast path on synthetic val (GTX 1650 FP32, `results/gtx1650_eval_val_v3_fast.json`: 0.7988 mAP@50 / 0.5744 mAP@50–95 vs reference 0.7987 / 0.5744); fast-path mAP was not logged for the RTX BF16 or real runs. In both paths, saved evaluations **threshold and rank detections by centerness** (`score` in the JSON), while the class is `argmax` class probability; the stored `conf = centerness × class probability` is *not* used as the ranking key. This differs from the conventional COCO confidence ranking and from ultralytics YOLO `val()` (confidence-ranked).

**Router diagnostics.** Let $S$ be the set of $M=512$ selected tiles per image and $U$ the set of tiles whose centres lie inside any non-card ground-truth box (`ui_mask`; card interiors deliberately excluded because cards are delegated to the coarse head). Then:

- `ui_tile_fraction` = mean $|U|/N$ over the image ($N=8160$ at 1080p);
- `topM_ui_recall` = mean $|S \cap U| / |U|$;
- `topM_ui_precision` = mean $|S \cap U| / |S|$;
- `background_prune` = mean fraction of tiles outside any GT box that are not selected;
- `object_center_selected` = fraction of GT boxes whose centre tile is in $S$ (4,550 val boxes; 28,372 real boxes);
- **oracle ranking** ranks all tiles by the soft router target (the same 0.85/1.0 target) and keeps the top $M$ without a learned router; **upper bound** = mean per-image $\min(1, M/|U|)$.

### 2.3 Hardware and software

| | RTX 5060 Ti 16 GB | GTX 1650 4 GB |
|---|---|---|
| Compute capability | sm_120 (Blackwell) | sm_75 (Turing) |
| Software | torch 2.7.1+cu128, CUDA 12.8, Python 3.11.13, Triton 3.3.1, ultralytics 8.4.260 | torch 2.15.0, CUDA 13.4, Python 3.14.10, torch FP32 reference stem |
| Stem / precision | Triton BF16 stem + BF16 backbone/SDPA; FP32 accumulation, norm and heads | torch FP32 throughout (no BF16 Triton on sm_75) |
| Conditions | **Shared GPU**: a VLLM server held ~11–13 GB VRAM during all RTX runs; timings include this contention | Exclusive local GPU |

Cross-GPU comparisons therefore mix hardware generation, memory bandwidth and precision/kernel path. Single-run training seed (42); no multi-seed error bars or significance tests were run.

---

## 3. Results

### 3.1 Synthetic validation detection

Reference decode, centerness threshold 0.10, 200 held-out synthetic screens (4,550 boxes), 5-class mean:

| Implementation | mAP@50 | mAP@50–95 | button | input | icon | text | card | preds/img |
|---|---|---|---|---|---|---|---|---|
| GTX 1650 · torch FP32 · reference decode | 0.7987 | 0.5744 | 0.8349 | 0.8459 | 0.9575 | 0.6929 | 0.6625 | 26.85 |
| GTX 1650 · torch FP32 · fast Top-K 64+8 | 0.7988 | 0.5744 | 0.8349 | 0.8459 | 0.9575 | 0.6929 | 0.6628 | 26.64 |
| RTX 5060 Ti · Triton BF16 · reference decode | **0.7943** | 0.5721 | 0.8291 | 0.8320 | 0.9593 | 0.6930 | 0.6583 | 26.82 |
| RTX 5060 Ti · torch FP32 · reference decode | **0.7991** | 0.5747 | 0.8341 | 0.8476 | 0.9575 | 0.6941 | 0.6620 | 26.89 |
| *v2 reference (GTX 1650 · torch FP32)* | *0.6628* | *0.4684* | *0.845* | *0.652* | *0.933* | *0.677* | *0.207* | *27.46* |

*Sources: `results/rtx5060ti_eval_val_v3.json`, `rtx5060ti_eval_val_v3_fp32.json`, `gtx1650_eval_val_v3.json`, `gtx1650_eval_val_v3_fast.json`, `gtx1650_eval_val.json` (v2). v2 columns shown to 3 decimals because that JSON reports rounded per-class values.*

- BF16 inference changes mAP@50 by −0.0047 vs FP32 on the same GPU (0.7943 vs 0.7991) and mAP@50–95 by −0.0026; the ranking of classes is unchanged. `input` is the most precision-sensitive class (0.8320 vs 0.8476 AP@50).
- v3 improves over v2 by **+0.136 mAP@50** (FP32) and **+0.106 mAP@50–95**, and raises card AP@50 **3.2×** (0.207 → 0.662). These are **bundle** improvements (spatial router, focal/ranking loss, coarse card head, plus continued training); no component-wise ablation was run.

**Centerness threshold sweep** (RTX 5060 Ti, BF16, reference decode, IoU 0.50; `rtx5060ti_eval_val_v3.json`):

| centerness threshold | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.50 |
|---|---|---|---|---|---|---|---|---|
| mAP@50 | **0.7943** | 0.7752 | 0.7569 | 0.7443 | 0.7299 | 0.7083 | 0.6494 | 0.5239 |
| predictions / image | 26.82 | 23.05 | 20.73 | 19.48 | 18.54 | 17.84 | 16.76 | 14.46 |

The headline 0.10 was selected on val; the demo uses 0.30 for a cleaner overlay (0.7299 mAP@50 on val).

### 3.2 Foveal router diagnostics

The router is evaluated against the soft tile target and the `ui_mask` defined in [§2.2](#22-metrics). M=512 at 1080p.

| Metric | v2 · GTX FP32 | v3 · GTX FP32 | v3 · RTX BF16 | v3 oracle / bound |
|---|---:|---:|---:|---:|
| non-card UI tiles (`ui_tile_fraction`) | 5.42% | 5.42% | 5.42% | — |
| Top-M non-card UI tile recall | 0.4103 | **0.5370** | **0.5353** | **0.9276** oracle |
| Top-M UI tile precision | 0.3340 | 0.4354 | 0.4339 | — |
| background tiles pruned | 0.9823 | 0.9761 | 0.9749 | — |
| GT box centres covered (4,550 boxes) | 0.5493 | 0.6259 | 0.6243 | — |
| mean per-image recall upper bound min(1, M / \|U\|) | — | 0.9333 | 0.9333 | 0.9333 |

*Sources: `results/gtx1650_eval_val.json` (v2), `gtx1650_eval_val_v3.json`, `rtx5060ti_eval_val_v3.json`; RTX FP32: recall 0.5371, precision 0.4355, background prune 0.9761, centres 0.6259.*

**Interpretation.** The v3 spatial router raises Top-M non-card UI recall by **+0.127 absolute** over v2 (0.410 → 0.537) and box-centre coverage by 7.7 points, but the **0.75+ target is not met**. Because non-card UI tiles occupy only 5.42% of tiles, the hard 512-tile budget could cover up to 93.3% of them; the oracle ranking of the same target recalls 92.8%, so the target definition itself is not the bottleneck — the learned router is. Card interiors are intentionally excluded from `ui_mask`; cards are handled by the coarse head (card AP@50 rose from 0.207 to 0.662). On the real split the same target becomes much harder: only 23.5% of tiles are `ui_mask`, and even the oracle recalls 0.3595 (upper bound 0.3646) vs the model's 0.2129 ([§3.5](#35-real-web-test-split-and-yolo-baselines)).

### 3.3 Latency and peak memory

**What is timed (`bench/bench_ui.py`).** Batch 1, RGB float32 in $[0,1]$, static random input at the stated resolution. `Model` = CUDA-event time: for the eager rows this is `model.forward` only (it excludes decode); for the CUDA-Graph rows it is `graph.replay()`, which includes forward + 3×3 local-max + fixed top-K candidate packing. `e2e` = wall-clock from a **pre-normalized GPU-resident tensor** through the GPU-to-GPU input copy into the graph buffer (graph rows), forward/replay, D2H copy of the packed ≤72 candidates (~2.9 KB), CPU threshold + class-aware IoU dedup + pixel scaling, with `torch.cuda.synchronize()` before and after. 40 timed iterations on RTX 5060 Ti, 30 on GTX 1650, after warm-up. **It excludes screen capture, image decoding, resize/letterbox, CPU normalization and H2D transfer.** See the boundary discussion below.

**RTX 5060 Ti 16 GB (Triton BF16, shared with VLLM):**

| Resolution | Tiles | Foveal + periph. tokens | Eager forward | Eager e2e | Graph replay (fwd + pack) | Graph e2e | Graph FPS | Eager→graph speedup (e2e / fwd) | Peak VRAM eager → graph (MB) | Graph dets |
|---|---|---|---|---|---:|---:|---:|---:|---|---:|
| 1920×1080 | 8,160 | 512 + 64 | 9.38 ms | 11.58 ms | **1.68 ms** | **2.24 ms** | **446.4** | 5.17× / 5.58× | 76.1 → 116.1 | 59 |
| 2048×1080 | 8,704 | 512 + 64 | 9.01 ms | 11.69 ms | **1.75 ms** | **2.42 ms** | 413.2 | 4.83× / 5.15× | 96.7 → 130.1 | 60 |
| 2048×2048 | 16,384 | 512 + 64 | 9.23 ms | 11.77 ms | **2.40 ms** | **3.10 ms** | 322.6 | 3.80× / 3.85× | 166.0 → 222.1 | 55 |

**GTX 1650 4 GB (torch FP32, exclusive GPU):**

| Resolution | Tiles | Eager forward | Eager e2e | Graph replay (fwd + pack) | Graph e2e | Graph FPS | Eager→graph speedup (e2e / fwd) | Peak VRAM eager → graph (MB) | Graph dets |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| 1920×1080 | 8,160 | 13.74 ms | **14.87 ms** | 13.87 ms | 15.30 ms | 65.4 | 0.97× / 0.99× | 157.9 → 181.6 | 62 |
| 2048×1080 | 8,704 | 14.28 ms | **15.46 ms** | 14.51 ms | 15.99 ms | 62.5 | 0.97× / 0.98× | 167.4 → 192.8 | 57 |
| 2048×2048 | 16,384 | 23.88 ms | **24.65 ms** | 24.13 ms | 26.05 ms | 38.4 | 0.95× / 0.99× | 254.7 → 302.7 | 60 |

*Sources: `results/rtx5060ti_bench_ui_v3.json`, `results/gtx1650_bench_ui_v3.json`. Peak VRAM is `torch.cuda.max_memory_allocated()` for this process, not total GPU memory.*

- **Graph parity.** Graph replay and eager `pool_topk(model(x))` produce bit-identical candidate tensors (`graph_max_abs_diff = 0.0`) and equal detection counts at all three resolutions on both GPUs.
- **Decode share.** CPU threshold + dedup + pixel scaling of the ≤72 packed candidates takes 0.286 / 0.284 / 0.283 ms median on RTX and 0.512 / 0.473 / 0.490 ms on GTX (1920×1080 / 2048×1080 / 2048×2048). On the RTX, the separate eager GPU pack-op (`pool_topk`) costs 1.66 / 1.62 / 1.63 ms median before it was moved inside the graph.
- **Stem alone** (`results/rtx5060ti_stem_bench.json`, `results/gtx1650_stem_bench.json`, batch 1): at 1920×1080 the Triton BF16 stem takes 0.271 ms median (FP32 output; 0.243 ms BF16 output) vs 3.23 ms for the torch FP32 reference on the RTX 5060 Ti; on the GTX 1650 the torch FP32 stem takes 5.93 ms median.
- **v2 → v3 on the same harness.** RTX 5060 Ti at 1920×1080: v2 CUDA-graph e2e 10.45 ms, graph model 5.01 ms, eager e2e 16.90 ms; v3 graph e2e **2.24 ms**, graph replay 1.68 ms, eager e2e 11.58 ms → **4.67× lower graph e2e**. This gain is a bundle (fixed-budget decode inside the graph, BF16 stem/backbone, SDPA attention, larger-token decoder); no component-wise latency ablation was run.
- **CUDA Graphs are not a universal win.** On the GTX 1650 the graph path is ~3% slower e2e (0.95–0.97×) and adds 24–48 MB peak memory; capture/replay overhead exceeds kernel-launch savings at these shapes. Graphs are recommended only for sm_80+.

**Timing boundary.** "e2e" above is **tensor-in → boxes-out**. It is not frame-in → boxes-out. To calibrate the omitted front-end, on the GTX 1650 box converting a PIL RGB 1920×1080 frame to a float32 CUDA tensor via `infer.image_to_tensor` took **25.3 ms median** (100 iterations, GPU-synchronized; `results/host_preprocess_probe.json`), exceeding the model time itself on that host. Host preprocessing was not measured on the RTX 5060 Ti server; the probe is illustrative and host-dependent. YOLO `predict()` timings below include their front-end, so the cross-family latency comparison is a system-API comparison, not an isolated backbone comparison.

### 3.4 Temporal Delta-WHT and frame gating

**Protocol (`bench/bench_delta.py`).** 90 live 1920×1080 frames (3 s at 30 fps) composited from `assets/demo_screen.jpg` with a moving cursor and one click ripple (`foveawht_ui/scenes.py`), batch 1, eager path. Both paths use the fast fixed-Top-K decoder. `full` = stem + spatial router + backbone + heads + fast decode. Delta caches per-tile 768-d WHT features and projected tokens; a tile is re-transformed/re-projected iff tile mean $|Δ\text{pixel}| > τ$ **or** tile max $|Δ\text{pixel}| > τ_{\max}$. Backbone, heads and decode run on every frame. Warm-up: 4 delta frames + 2 full frames; the cache is reset before the timed stream so frame 0 is cold (full stem, all 8,160 tiles). A detection mismatch means a different decoded detection set (sorted class+box signature, order-independent) from full recompute. Last-frame centre-logit Δ is max abs difference between the full and cached `out["center"]` logits on frame 89.

| Device / stem | Full mean (median) | Δ warm mean (median) | Speedup mean / warm | Active tiles warm median (p90, max) | Detection-set mismatches (warm) | Last-frame centre-logit Δ |
|---|---|---:|---:|---|---:|---:|
| GTX 1650 · torch FP32 | 16.08 ms (15.92) | **13.14 ms (13.00)** | **1.22× / 1.22×** | 8 (9.2, 32) → 0.098% | **0 / 90** | 1.5e-5 |
| RTX 5060 Ti · Triton BF16 | 12.87 ms (12.08) | 13.15 ms (12.75) | 0.98× / 0.98× | 8 (9.2, 32) → 0.098% | 25 / 90 | 0.249 |

*Sources: `results/gtx1650_delta_v3.json`, `results/rtx5060ti_delta_v3.json`. `speedup_mean` uses all 90 frames; `speedup_warm` excludes frame 0. Warm active tiles: median 8/8160 = 0.098%, warm mean 0.112%, warm max 32/8160 = 0.39%; the all-frame `active_frac_mean` of 1.22% is dominated by cold frame 0.*

**Frame gate** (`gate_frac=0.002`; if ≤0.2% of tiles changed, refresh stem caches but skip the backbone and reuse the previous frame's output):

| Device | Gate mean (median) | Speedup mean / warm | Gated frames | Mismatch frames | Last-frame centre-logit Δ |
|---|---:|---:|---:|---:|---:|
| GTX 1650 FP32 | 6.51 ms (5.87) | 2.47× / 2.51× | 85 / 90 | **85 / 90** | 20.60 |
| RTX 5060 Ti BF16 | 4.08 ms (3.37) | 3.16× / 3.26× | 85 / 90 | **89 / 90** | 15.62 |

**Reading.** The Delta cache only wins when the stem is the slow `torch` FP32 path: on GTX 1650 it saves 1.22× with FP32 detection parity. On the RTX 5060 Ti the Triton BF16 stem is cheap (0.271 ms standalone at 1080p, `results/rtx5060ti_stem_bench.json`), so per-tile diff/index/small-patch GEMM overhead exceeds the saved work and Delta is **2% slower** (0.98×); moreover BF16 produces 25/90 detection-set mismatches and a last-frame centre-logit difference of 0.249. We hypothesize batch-shape-dependent rounding when small batches of changed tiles are projected, but did not isolate this numerically. Delta is therefore not enabled by default on sm_80+. The frame gate trades accuracy for latency deliberately: 85 of 90 frames are gated, yet a small cursor/ripple change alters the decoded output on 85–89 of 90 frames and the final centre logit by 15.6–20.6 logit units. **The gate is lossy, not an exact accelerator**, and is opt-in (`--frame-gate`) only.

### 3.5 Real-web test split and YOLO baselines

The real split (350 pages, 28,372 DOM-heuristic boxes, 81.06 boxes/image) was frozen before v3 evaluation and never used for training, checkpoint selection, threshold selection or router tuning. Evaluation is BF16 reference decode, threshold 0.10 (`results/rtx5060ti_eval_real_v3.json`).

**FoveaWHT-UI v3 on real pages (synthetic-only baseline):**

| Metric | Value |
|---|---|
| mAP@50 / mAP@50–95 | **0.0022 / 0.0005** |
| button / input / icon / text / card AP@50 | 0.0086 / 0.0000 / 0.0000 / 0.0013 / 0.0009 |
| predictions per image (GT 81.06) | 34.03 |
| router Top-M UI recall / precision (GT tile fraction 23.5%) | 0.2129 / 0.6481 |
| background pruned / object centres covered (28,372 boxes) | 0.9747 / 0.2845 |
| oracle ranking of the same target / upper bound | 0.3595 / 0.3646 |

**Follow-up: MediaWiki-free real-web fine-tuning (`weights/ui_v3_real_rtx_best.pt`).** Fine-tuned from `ui_v3_best.pt` on **862 unique real pages across 70 domains** (strictly excluding `en.wikipedia.org`, `simple.wikipedia.org`, `en.wiktionary.org`, `news.ycombinator.com`, `vercel.com`, `grafana.com`, and `ui.shadcn.com`) for 60 epochs on RTX 5060 Ti (`B=8`, `lr=3e-4`, log: `results/train_log_real_rtx.jsonl`). Best held-out checkpoint (**ep 25**) on the **83 unseen validation pages / 5 domains**:

| Checkpoint | Held-out mAP@50 | mAP@50–95 | router `ui_recall` | `card` / `text` / `button` AP@50 |
|---|---:|---:|---:|---|
| Synthetic-only (`ui_v3_best.pt`) | 0.0022 | 0.0005 | 0.21 | 0.001 / 0.001 / 0.009 |
| Real-web FT, 267p (`GTX 1650`, 15 ep.) | 0.0065 | 0.001 | 0.26 | 0.01 / 0.01 / 0.01 |
| **Real-web FT, 862p non-MediaWiki (`RTX 5060 Ti`, ep 25/60)** | **0.0200** (`9.1×`) | **0.004** | **0.26** | **0.07 / 0.03 / 0.01** |

Qualitative zero-shot run on an unseen `en.wikipedia.org` screenshot (`1024×536`, `thr=0.32`, `IoU=0.35`, `n=27`; router `max σ(sᵢ)`: `0.382 → 0.785`, `79.96%` tiles pruned):

![FoveaWHT-UI v3 MediaWiki-free real-web fine-tuning](assets/arxiv_fig4_wikipedia_rtx.png)

*Even after a 9.1× gain, the 1.66M-param model remains ~5× below COCO-pretrained YOLO (`0.09–0.10` mAP@50) on real web pages; closing the gap requires larger, cleaner real-web datasets (3k–5k+ pages) and multi-scale augmentation.*

| Class | GT boxes | Predicted | AP@50 |
|---|---:|---:|---:|
| button | 3,963 | 2,932 | 0.0086 |
| input | 221 | 1,303 | 0.0000 |
| icon | 2,656 | 132 | 0.0000 |
| text | 20,979 | 3,432 | 0.0013 |
| card | 553 | 4,112 | 0.0009 |
| **total** | **28,372** | **11,911** (34.03/img) | **mAP@50 0.0022** |

This is a **near-total synthetic→real transfer failure**, not a thresholding artifact: raising the centerness threshold from 0.10 to 0.50 changes mAP@50 only from 0.0022 to 0.0015 and reduces predictions from 34.03 to 2.67/img. Qualitatively, the model over-predicts large `card` boxes (4,112 vs 553 GT) and `input` (1,303 vs 221), under-predicts `icon` (132 vs 2,656) and `text` (3,432 vs 20,979), and misses most dense typography; the fixed 72-candidate fast budget is also below the 81 GT boxes/image mean on real pages (though this table uses the reference decode). The router degrades as well: 23.5% of real tiles are `ui_mask`, and even the oracle (0.36) cannot approach the synthetic oracle (0.93). The synthetic val score (0.79) is therefore evidence for an architecture/data-efficiency result on the synthetic distribution, not for real UI perception.

**Same-data YOLO baselines.** YOLOv8n and YOLO11n were initialized from their standard COCO-pretrained checkpoints and fine-tuned on the **same synthetic train split** (exported with `synth/export_yolo.py` to `data/yolo`) with ultralytics 8.4.260 on the RTX 5060 Ti: YOLOv8n for 4 epochs, YOLO11n for 12 epochs, batch 4, imgsz **1088** (YOLO requires a multiple of 32; 1080 was requested), default ultralytics augmentation, no hyperparameter search. Both are evaluated with ultralytics `val()` on the same synthetic val and real test splits (`conf=0.001, iou=0.7` ultralytics validation defaults, confidence-ranked AP).

| Model | Params | Training on synthetic | Synth val mAP@50 / 50–95 | Real test mAP@50 / 50–95 | `predict()` e2e median @1080p | Peak VRAM |
|---|---:|---|---:|---:|---:|---:|
| YOLOv8n | 3,138,975 | 4 epochs | 0.9892 / 0.8753 | **0.1012 / 0.0635** | 9.94 ms (100.6 FPS) | 67.1 MB |
| YOLO11n | 2,605,855 | 12 epochs | **0.9952 / 0.9216** | **0.0902 / 0.0594** | 12.51 ms (79.9 FPS) | 101.7 MB |
| FoveaWHT-UI v3 | **1,661,524** | v2 from scratch + v3 (8 ep) + v3r (6 ep) | 0.7943 / 0.5721 (BF16) | **0.0022 / 0.0005** (BF16) | **2.24 ms GPU-path** (446.4 FPS) | 116.1 MB |

Real-test per-class AP@50:

| Model | button | input | icon | text | card |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 0.1795 | **0.1366** | 0.0495 | **0.0223** | **0.1181** |
| YOLO11n | **0.1985** | 0.0888 | 0.0321 | 0.0174 | 0.1144 |
| FoveaWHT-UI v3 | 0.0086 | 0.0000 | 0.0000 | 0.0013 | 0.0009 |

*Sources: `results/rtx5060ti_bench_yolo11n.json`, `rtx5060ti_bench_yolov8n.json`, `rtx5060ti_bench_ui_v3.json`, `rtx5060ti_eval_val_v3.json`, `rtx5060ti_eval_real_v3.json`.*

- **Reading.** Both YOLO baselines fit the synthetic layout families almost perfectly (0.99 synthetic mAP@50) and still lose ~10× on the real split (0.09–0.10), so the real split is genuinely out-of-distribution for everything trained only on synthetic layouts. FoveaWHT v3 loses far more (0.0022; **42–47× below YOLO**) despite high synthetic val scores of its own (0.79 vs 0.99). We can only hypothesize the cause mix: COCO pretraining supplies natural-image texture/shape priors that the from-scratch spectral detector lacks; 8 synthetic layout families under-specify real typography; and foveal top-512 routing is brittle under real dense text. No ablation separating these factors was run.
- **YOLO latency protocol.** `bench/bench_yolo.py` times `model.predict(img, imgsz=1088, conf=0.10, iou=0.55)` on a random 1920×1080 uint8 frame (letterbox + resize + normalize + H2D + forward + NMS + postprocess), 40 iterations after warm-up, batch 1, CUDA-synchronized. On random input this yields **0 detections**, so NMS/postprocess cost is underestimated relative to real screens. On the live frame stream in [§3.6](#36-demo-clip-measurements) with 29 detections/frame, YOLO11n measured **13.52 ms** median. Fovea's 2.24 ms is tensor-in and excludes YOLO's front-end work (see the timing boundary in [§3.3](#33-latency-and-peak-memory)); the two numbers are **not** the same pipeline boundary. Peak VRAM is inference-loop `torch.cuda.max_memory_allocated()` for YOLO and graph peak for Fovea. Checkpoint files are not shipped for YOLO; regenerate with the commands in [§5](#5-reproduction).

### 3.6 Demo clip measurements

**15 s live demo** (`demo_out/v3_demo.mp4`: 1920×1080, 30 fps, H.264, 15.0 s, 3.1 MB; GIF preview 12 fps, 3.4 MB; `demo_out/v3_demo_metrics.json`). Rendered on the GTX 1650 (torch FP32 stem), Delta mode on, centerness ≥ 0.30, $τ=2.5×10^{-4}$, $τ_{\max}=0.02$. Per-frame wall-clock with `torch.cuda.synchronize()` around `DeltaCache.step + fast decode + scale_detections` (input is a pre-built GPU tensor; capture/preprocessing excluded):

| Metric (450 frames) | median | p90 | min | max |
|---|---:|---:|---:|---:|
| frame latency (all 450) | **14.27 ms** | 15.74 ms | 12.80 ms | 88.21 ms |
| active Δ tiles (warm frames 1–449) | **8 (0.098%)** | 10 (0.123%) | 0 | 91 (1.12%) |
| detections / frame | 24 | 25 | 21 | 26 |

Frame 0 is the cold full stem (16.31 ms); frame 1 (88.21 ms) is the first incremental delta-patch call while the kernel/allocator warms up. The on-card HUD uses an EMA (0.82) of per-frame wall-clock; the sparkline plots raw samples. Demo and metric figures in the clip come from the same run; the "full 15.9 → Δ 13.0 ms" caption comes from `gtx1650_delta_v3.json` medians.

**Split-screen YOLO11n vs FoveaWHT-UI v3 clip** (`demo_out/v3_split_yolo_vs_foveawht.mp4`, 15.0 s, 30 fps). Same 1920×1080 stream on the RTX 5060 Ti (shared with VLLM): left YOLO11n (`runs/detect/runs/yolo11n_v3/weights/best.pt`, imgsz 1088, conf 0.25, IoU 0.55); right FoveaWHT-UI v3 (BF16, CUDA Graph + in-graph Top-K 64+8, centerness ≥ 0.30, dedup 0.55). Per-frame measurements in `results/split_demo_infer.json`:

| Metric (450 frames, 15.0 s) | YOLO11n (imgsz 1088, conf 0.25) | FoveaWHT-UI v3 (BF16, score 0.30) |
|---|---:|---:|
| median frame wall-clock | 13.52 ms | **2.52 ms** |
| mean / p90 / min / max | 13.77 / 14.64 / 12.72 / 19.71 ms | 2.73 / 3.07 / 2.40 / 17.45 ms |
| detections / frame (median, min–max) | 29 (29–30) | 24 (23–26) |
| median per-class detections (button / input / icon / text / card) | 12 / 1 / 7 / 5 / 4 | 9 / 1 / 7 / 4 / 3 |

Fovea's live-frame median is 2.52 ms vs 2.24 ms in the static benchmark; the maximum 17.45 ms is the first timed frame (frame 0) and YOLO's maximum 19.71 ms occurs at frame 248. **Timing boundary:** `fovea_ms` starts after `image_to_tensor()` has converted the frame to a GPU tensor (host conversion excluded); `yolo_ms` wraps `model.predict()` starting from a CPU numpy frame and includes preprocessing, H2D transfer and NMS. The 5.37× ratio is therefore a comparison of the Fovea GPU path to the full YOLO `predict()` API, not an equal-boundary pipeline comparison. The split-screen clip is a synthetic screen stream, consistent with its benchmark table.

---

## 4. Training

![Training curves](assets/fig_training.png)

- **Data.** 2,000 synthetic train + 200 synthetic val 1920×1080 screens, generated by `synth/generate_screens.py` (8 randomized layout families, headless Chromium, DOM labels). Train: 44,850 boxes (22.43/img); val: 4,550 (22.75/img). Synthetic train split is 187 MB and not shipped; regenerate it with the command in §5.
- **Optimization.** AdamW, weight decay 0.05, batch size 4, 4 workers, seed 42, cosine learning-rate decay with linear warm-up, router parameters at 6× the base learning rate, gradient clipping 1.0. Loss = focal centerness (γ=2) + box (GIoU + smooth-L1) + class CE + click + router (sigmoid focal γ=2 + pairwise ranking) + coarse-head terms; exact formulas in `foveawht_ui/losses.py`, CLI weights in `scripts/train.py`.
- **Stage v3 (8 epochs, from v2 epoch 10).** Command: `--init-from weights/ui_v2_best.pt --reset-router --router-kind spatial --coarse-head --dim 192 --depth 4 --heads 6`, default LR 4e-4, warm-up 200 steps. Training time ~51–68 s/epoch plus ~5 s validation on the shared RTX 5060 Ti. Val mAP@50 **0.5718 → 0.7343** (mAP@50–95 0.3563 → 0.5218); card AP@50 0.274 → 0.645; router recall 0.385 → 0.492. Log: `results/train_log_v3.jsonl`.
- **Stage v3r (6 epochs, all weights fine-tuned from v3 epoch 8).** `--init-from weights/v3_stage.pt --lr 1.5e-4 --warmup 50 --router-lr-scale 6.0 --router-loss-weight 2.0 --router-rank-weight 0.35 --router-margin 1.25`. Val mAP@50 0.7547 → **0.7991** (mAP@50–95 0.5168 → 0.5747); card 0.6145 → 0.6619; router recall 0.5259 → 0.5371. Final checkpoint = epoch 6 (`weights/ui_v3_best.pt`, 6.4 MB, optimizer stripped). Log: `results/train_log_v3_final.jsonl`.
- **Checkpoint selection and reporting.** Best checkpoint per stage was selected on synthetic val mAP@50; the plotted values are the per-epoch synthetic val evaluations stored in the logs. No synthetic test set exists and no real-split feedback was used. Training was run once per stage (single seed); no multi-seed variance is available.
- **YOLO baselines** were trained and evaluated as described in §3.5; no Fovea–YOLO joint hyperparameter search was performed.

---

## 5. Reproduction

```bash
git clone https://github.com/0Moon-Light/foveawht-ui.git
cd foveawht-ui
pip install -r requirements.txt     # torch, torchvision, numpy, pillow, triton, pytest, playwright
                                    # optional: ultralytics (only for bench/bench_yolo.py)

python -m pytest -q                 # 19 tests
python demo.py --image assets/demo_screen.jpg --weights weights/ui_v3_best.pt
python demo.py --video --gif --weights weights/ui_v3_best.pt \
    --delta-mode on --score-thr 0.30 --full-ms 15.9 --delta-ms 13.0 --out demo_out/v3_demo.mp4

# Benchmarks (RTX 20xx+: --kernel triton --precision bf16; GTX 16xx: --kernel torch --precision fp32)
python reproduce_bench.py --tag mygpu --weights weights/ui_v3_best.pt --kernel triton --precision bf16
python reproduce_bench.py --tag mygpu --kernel torch --precision fp32 --only eval,ui,delta

# Verify the fixed Top-K fast decode against the reference decode on synthetic val
python bench/eval.py --weights weights/ui_v3_best.pt --data data/synth --split val \
    --kernel torch --precision fp32 --fast-decode --out results/gtx1650_eval_val_v3_fast.json
```

`reproduce_bench.py` writes `results/<tag>_{stem_bench,bench_ui,delta,eval_val,eval_real,bench_<yolo>}.json` from `bench/bench_stem.py`, `bench/bench_ui.py`, `bench/bench_delta.py`, `bench/eval.py` and (if `--yolo-weights` exist) `bench/bench_yolo.py`. On the benchmark box ultralytics wrote weights to `runs/detect/runs/<name>/weights/best.pt`; adjust the bench paths to your ultralytics output directory. `--kernel auto` selects Triton on sm_80+ and torch elsewhere; `--only eval,real` runs selected steps. To include YOLO baselines, pass `--yolo-weights runs/detect/runs/yolo11n_v3/weights/best.pt,runs/detect/runs/yolov8n_v3/weights/best.pt` (the defaults `weights/yolov8n_best.pt,weights/yolo11n_best.pt` are skipped if absent).

**Regenerating data and training from the shipped checkpoint:**

```bash
# Synthetic train (187 MB, not shipped) + val; real test (350 pages)
python synth/generate_screens.py --n-train 2000 --n-val 200 --out data/synth
python synth/generate_real.py --out data/real           # 350 pages, 336 URLs, 37 domains
python synth/export_yolo.py --data data/synth --real-data data/real --out data/yolo

# v3 stage from the shipped v2 checkpoint (or --init-from "" for from-scratch v2)
python scripts/train.py --data data/synth --init-from weights/ui_v2_best.pt --reset-router \
    --router-kind spatial --coarse-head --dim 192 --depth 4 --heads 6 \
    --epochs 8 --batch-size 4 --workers 4 --out weights/v3_stage.pt --log results/train_log_v3.jsonl
# v3r fine-tune from the stage-v3 checkpoint
python scripts/train.py --data data/synth --init-from weights/v3_stage.pt \
    --router-kind spatial --coarse-head --dim 192 --depth 4 --heads 6 \
    --epochs 6 --lr 1.5e-4 --warmup 50 --router-lr-scale 6.0 --router-loss-weight 2.0 \
    --router-rank-weight 0.35 --router-margin 1.25 --batch-size 4 --workers 4 \
    --out weights/ui_v3_best.pt --log results/train_log_v3_final.jsonl

# YOLO baselines on the same exported data (ultralytics; imgsz 1088 = nearest multiple of 32 >= 1080)
yolo detect train model=yolov8n.pt data=data/yolo/data.yaml imgsz=1088 epochs=4 batch=4 workers=4 project=runs name=yolov8n_v3
yolo detect train model=yolo11n.pt data=data/yolo/data.yaml imgsz=1088 epochs=12 batch=4 workers=4 project=runs name=yolo11n_v3
python bench/bench_yolo.py --weights runs/detect/runs/yolo11n_v3/weights/best.pt --imgsz 1088 \
    --data data/yolo/data.yaml --real-yaml data/yolo/real.yaml --out results/rtx5060ti_bench_yolo11n.json
python bench/bench_yolo.py --weights runs/detect/runs/yolov8n_v3/weights/best.pt --imgsz 1088 \
    --data data/yolo/data.yaml --real-yaml data/yolo/real.yaml --out results/rtx5060ti_bench_yolov8n.json

# Split-screen inference + render (inference on the GPU, compositing can run anywhere with ffmpeg)
python scripts/infer_split_frames.py --yolo-weights runs/detect/runs/yolo11n_v3/weights/best.pt \
    --fovea-weights weights/ui_v3_best.pt --frames 450 --out results/split_demo_infer.json
python scripts/make_split_demo.py --infer-json results/split_demo_infer.json --out demo_out/v3_split_yolo_vs_foveawht.mp4 --gif

# Regenerate figures (architecture, training curves, summary) from saved logs/JSONs
python scripts/make_figures.py
```

Note on training logs: the shipped `results/train_log_v3_final.jsonl` was produced by a stage-v3r run initialized from the stage-v3 checkpoint (v3 epoch 8) but saved as `weights/ui_v3_best.pt`; `weights/v3_stage.pt` intermediate is not shipped. The checkpoint in `weights/ui_v3_best.pt` is the 6.4 MB stripped epoch-6 v3r file used for all v3 evaluations in this README. `demo.py --video` delegates to `scripts/make_demo.py`.

### Repository layout

```
foveawht_ui/      model.py, stem.py, targets.py, losses.py, decode.py, fast.py, delta.py,
                  data.py, metrics.py, infer.py, viz.py, scenes.py
bench/            bench_stem.py, bench_ui.py, bench_delta.py, eval.py, bench_yolo.py
scripts/          train.py, make_demo.py (15 s clip), make_split_demo.py, infer_split_frames.py, make_figures.py
synth/            generate_screens.py (synthetic UI), generate_real.py (Playwright live pages), export_yolo.py
tests/            19 pytest tests (WHT parity, routing, sparse top-k, class-aware dedup, spatial router/coarse
                  gradients, router focal/ranking, delta cache + tile max threshold + frame gate, losses, targets)
weights/          ui_v3_best.pt (6.4 MB, v3r epoch 6), ui_v2_best.pt + ui_v2_stage1.pt (v2)
data/             synth/val (200 images, labels.jsonl), real/test (350 pages + labels.jsonl + summary.json)
results/          raw JSON/JSONL artifacts (v2 and v3): evals, latency, delta, training logs, YOLO baselines,
                  split-screen inference, host preprocessing probe
assets/           demo_screen.jpg, fig_architecture.svg, fig_training.svg/.png, fig_v3_summary.svg/.png
demo_out/         v3_demo.mp4/.gif/poster/stills/metrics.json, v3_split_yolo_vs_foveawht.*, v2 demo artifacts
```

---

## 6. Limitations and threats to validity

1. **Bundled upgrade, no ablation.** v3 changes the router (spatial context, focal + ranking loss), adds a coarse card head, continues training from v2, and introduces a faster BF16/SDPA/CUDA-Graph path. The v2→v3 quality and latency gaps cannot be attributed to individual components. No per-component ablations were run.
2. **Single run, no uncertainty estimates.** One training seed per stage; all eval and benchmark numbers are single-run point estimates (with median/mean/p90 where per-iteration samples exist). No confidence intervals, multi-seed variance or significance tests are available; 200 synthetic val images and 350 real pages are modest sample sizes.
3. **Router target missed.** Top-M non-card UI recall is 0.537 against the 0.75+ goal. The oracle ranking (0.928) shows the soft target is learnable under the same 512-tile budget, so the gap lies in the learned router, not the target definition. The target itself is a design choice (excluding card interiors, 1.0 prior on all object-centre tiles) and was not swept.
4. **Synthetic→real transfer failure.** Real mAP@50 is 0.0022. The model was trained and selected only on 8 synthetic layout families at fixed 1920×1080. Real-page labels are DOM-heuristic, not human-verified, so absolute real numbers depend on labeling conventions; however, the near-zero score and the 42–47× gap to same-data YOLO are robust to reasonable threshold changes (sweep 0.1→0.5 stays 0.0022→0.0015).
5. **Baselines are limited.** Only YOLOv8n and YOLO11n fine-tuned from COCO-pretrained init on the same synthetic data at imgsz 1088 were measured. Epoch budgets differ (4 vs 12), no hyperparameter search was done for either family, and no other UI detectors, VLMs, or human upper bound were evaluated. The gap to Fovea confounds pretraining, architecture, and optimization.
6. **Metric-protocol caveats.** Synthetic and real Fovea AP tables use the **reference decode** (all local-max peaks among selected tokens) with **centerness ranking and centerness thresholding**, not joint confidence ranking as in COCO/ultralytics. Fast fixed-Top-K parity was measured only on synthetic val with GTX FP32 (0.7988 vs 0.7987 mAP@50); fast-path mAP for RTX BF16 and real splits is not logged. Checkpoint and threshold (0.10) were chosen on synthetic val; there is no separate synthetic test split. The real split was untouched until final evaluation.
7. **Timing boundaries are not equal across families.** Fovea's 2.24 ms / 2.52 ms and all delta numbers are measured from a normalized GPU-resident tensor and exclude screen capture, host preprocessing and H2D (the illustrative GTX-box host conversion was ~25.3 ms). YOLO's `predict()` timings include preprocessing and NMS, and on random benchmark images produce 0 detections, underestimating NMS cost. The RTX benchmarks ran while a VLLM server occupied ~11–13 GB VRAM, so absolute numbers include contention; peak VRAM is per-process `torch.cuda.max_memory_allocated`, not total GPU usage. No batch>1, CPU-only, or end-to-end capture→click latency was measured.
8. **CUDA Graphs and precision are hardware-specific.** The 2.24 ms result was measured with sm_80+ Triton BF16; the GTX 1650 (sm_75) uses torch FP32 and is slightly slower with graphs (0.95–0.97×). FP16 was not tested, and only two GPUs were benchmarked.
9. **Delta-WHT and frame gate limitations.** The delta speedup is positive only on the slow FP32 torch stem (1.22×, 0/90 detection-set mismatches); on BF16 Triton it is a net loss (0.98×) and changes the decoded set on 25/90 frames. The frame gate is explicitly lossy (85–89/90 mismatch frames) and is off by default on sm_80+. Change thresholds $τ, τ_{\max}$ and `gate_frac` were chosen for the synthetic live stream and not tuned across captures.
10. **Candidate budget and click quality.** Fast decode caps output at 72 candidates (64 foveal + 8 coarse), below the 81 boxes/image mean on real pages (up to 282). Predicted safe-click points are emitted and visualized but **not quantitatively evaluated**, and no task-success (click accuracy, action success) metric exists. No temporal tracking or smoothing is applied.
11. **Demo artifacts are synthetic streams.** The 15 s demo and split-screen clips use `assets/demo_screen.jpg` with composited cursor/toast/ripple, not real user sessions; demo latency is from the GTX 1650, while the split-screen latency is from the RTX 5060 Ti. Figures and README captions are derived from the saved artifacts by `scripts/make_figures.py`.

---

## License

MIT — see [LICENSE](LICENSE).
