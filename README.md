# FoveaWHT-UI v2

**UI perception at 1080p in ~10 ms end-to-end on a desktop GPU.** A Walsh–Hadamard spectral UI backbone with a supervised foveal router, an anchor-free / NMS-free Set-of-Mark head, CUDA Graphs and a Temporal Delta-WHT cache — trained from scratch on DOM-grounded synthetic screens.

![FoveaWHT-UI v2 demo poster](demo_out/demo_poster.png)

*15-second Delta-WHT live clip: [`demo_out/demo.mp4`](demo_out/demo.mp4) (1920×1080 · 30 fps · H.264 · 15.0 s · 2.9 MB) — GIF preview below (720×405, 12 fps):*

![FoveaWHT-UI v2 demo clip](demo_out/demo.gif)

The clip is rendered on the GTX 1650 in this repo's benchmark set (torch FP32 stem, score ≥ 0.30). Everything shown is measured live per frame: the latency number is the wall-clock `DeltaCache.step + decode + scale_detections` time of that frame (EMA 0.82 on the card, raw samples in the sparkline), `0.12%` is the share of 16×16 tiles whose stem features were actually recomputed, the cyan tiles are the Top-M foveal tokens, the amber corner tag counts active Δ tiles, the numbered boxes are Set-of-Mark detections, and the JSON pane is the exact payload emitted for that frame (first 15 of 26 detections).

---

## 1. What it is

| Stage | What it does | Where |
|---|---|---|
| **Fused spectral stem** | One pass `RGB → YCoCg → 16×16 block WHT` → 768-d per tile. Zero learnable parameters. On sm_80+ it runs as a single Triton kernel with BF16 tensor-core `tl.dot` and FP32 accumulation; otherwise a torch FP32 reference. | `foveawht_ui/stem.py` |
| **Supervised foveal router** | Per-tile MLP scores a DOM-derived soft UI mask (BCE + sparsity; object centres weighted 1.0, card interiors 0.35). Hard top-$M$, $M=\min(512,\lceil 0.20 N\rceil)$, gated by $\sigma(s_i)$. An 8×8 adaptive average pool adds **64 periphery tokens** for global layout. At 1080p only **576 of 8160 tiles** reach the backbone. | `model.py`, `targets.py` |
| **Shifted sequency gating** | RoPE-attention → `x ← x ⊙ σ(Wg x)` with a per-channel diagonal gate after a 16-channel block WHT, plus a sequency roll `(1+3·layer) mod 16` (shifted grid) and residual. | `model.py` |
| **2D normalized RoPE** | Axial rotary embeddings on `(x/W, y/H) ∈ [0,1]²`, frequencies fixed in cycles-per-screen (up to 64). Same weights at 1080p, 2K, 4K, ultrawide. | `model.py` |
| **Anchor-free / NMS-free head** | On the $M$ foveal tokens: centerness logit, `(l,t,r,b)`, 5 classes (`button, input, icon, text, card`) and a safe click point `(x,y)`. Decode is a **3×3 local max-pool** on the centerness map — no CPU NMS, no sorting of all boxes. | `model.py`, `decode.py` |
| **CUDA Graphs** | The whole forward (stem + router + backbone + head) is captured and replayed; decode runs outside the graph. | `bench/bench_ui.py`, `delta.py` |
| **Temporal Delta-WHT cache** | Live video: caches 768-d WHT features per tile; each frame, only tiles with mean \|pixel diff\| > τ (default 2.5e-4) are re-transformed and re-projected. Backbone + head + decode still run every frame. | `delta.py` |

Architecture (byte-exact SVG): [`assets/fig_architecture.svg`](assets/fig_architecture.svg)

![FoveaWHT-UI v2 architecture](assets/fig_architecture.svg)

Model size: **1,582,477 parameters** (dim 192, 4 transformer blocks, 6 heads, MLP ratio 2, 16×16 tiles, 8×8 periphery). Checkpoint: `weights/ui_v2_best.pt` (epoch 10, 6.4 MB).

---

## 2. Results (all measured, from the JSON files in `results/`)

### 2.1 Environments

| | **RTX 5060 Ti 16 GB** (`rtx5060ti_*.json`) | **GTX 1650 4 GB** (`gtx1650_*.json`) |
|---|---|---|
| Compute capability | sm_120 (Blackwell) | sm_75 (Turing) |
| Software | torch 2.7.1+cu128, CUDA 12.8, Triton 3.3.1 | torch 2.15.0, CUDA 13.4 |
| Stem kernel | **Triton BF16** kernel (FP32 accumulate) | **torch FP32** reference (Triton BF16 needs sm_80+) |
| Conditions | **Shared GPU**: a VLLM server held ~14.7 GB VRAM during the run → all timings are under contention | Local, exclusive GPU |

Validation split: 200 synthetic 1920×1080 screens, 4,550 boxes (22.75/img). Benchmark commands are recorded in `results/*_reproduce_log.json`.

### 2.2 Detection quality — `results/*_eval_val.json`

Score threshold 0.10 after 3×3 max-pool, mAP computed at IoUs 0.50:0.05:0.95 against pixel boxes.

| Device / stem (inference) | mAP@50 | mAP@50–95 | button | input | icon | text | card | preds/img | eval time |
|---|---|---|---|---|---|---|---|---|---|
| GTX 1650 · torch FP32 | **0.6628** | 0.4684 | 0.845 | 0.652 | 0.933 | 0.677 | 0.207 | 27.46 | 12.4 s |
| RTX 5060 Ti · Triton BF16 | **0.6620** | 0.4688 | 0.845 | 0.648 | 0.933 | 0.676 | 0.208 | 27.47 | 8.1 s |

Per-class AP50–95: button 0.493 / input 0.437 / icon 0.794 / text 0.470 / card 0.148 (GTX 1650); the Triton BF16 stem changes nothing beyond ±0.004.

**Threshold sweep (GTX 1650, IoU 0.50):**

| centerness threshold | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.50 |
|---|---|---|---|---|---|---|---|---|
| mAP@50 | **0.6628** | 0.6209 | 0.5921 | 0.5764 | 0.5518 | 0.5227 | 0.4830 | 0.4049 |
| predictions / image | 27.45 | 20.81 | 18.36 | 17.02 | 15.93 | 14.79 | 13.68 | 11.61 |

0.10 is the threshold used for all headline numbers; the demo renders at 0.30 because it keeps the overlay cleaner (`mAP@50` 0.552 at 15.9 boxes/img). Both the checkpoint and the threshold were chosen on this same val split — see Limitations.

**Foveal router diagnostics** (`eval_val.json → router`, `router_oracle`):

| metric | GTX 1650 | RTX 5060 Ti |
|---|---|---|
| UI tiles in val (`ui_mask` fraction of 8160) | 5.42% | 5.42% |
| background tiles pruned | 98.23% | 98.24% |
| **Top-M UI tile recall** (model) | **0.4103** | **0.4099** |
| Top-M UI tile precision | 0.334 | 0.334 |
| GT box centres covered by a selected tile (4550 boxes) | 54.9% | 54.9% |
| Top-M UI tile recall, oracle ranking of the same router target / upper bound | 0.9276 / 0.9333 | 0.9276 / 0.9333 |

### 2.3 Full-frame latency & CUDA Graphs — `results/*_bench_ui.json`

Batch 1, FP32 backbone, uniform random [0,1] input, 40 iterations after warmup. `model` = CUDA-event time of the forward; `e2e` = wall-clock forward + decode + pixel scaling with `torch.cuda.synchronize()`; `FPS = 1000 / e2e median`. Peak VRAM = `torch.cuda.max_memory_allocated()`.

**RTX 5060 Ti 16 GB (Triton BF16 stem + FP32 backbone, shared GPU):**

| Res | tiles N | kept tokens | eager model | eager e2e | eager FPS | graph model | graph e2e | graph FPS | e2e speedup | peak VRAM eager → graph |
|---|---|---|---|---|---|---|---|---|---|---|
| 1920×1080 | 8160 | 576 | 14.81 ms | 16.90 ms | 59.2 | **5.01 ms** | **10.45 ms** | **95.7** | **1.62×** | 86.6 → 126.7 MB |
| 2048×1080 | 8704 | 576 | 14.31 ms | 18.52 ms | 54.0 | **5.15 ms** | **10.10 ms** | **99.0** | **1.83×** | 106.8 → 140.4 MB |
| 2048×2048 | 16384 | 576 | 14.84 ms | 17.25 ms | 58.0 | **8.35 ms** | **13.07 ms** | **76.5** | **1.32×** | 165.4 → 221.7 MB |

Graph replay vs eager: `max |Δ|` over centerness / box / class / click logits = **0.0** at all three resolutions (bit-identical), identical detection counts. Decode alone: 4.73 / 3.91 / 4.73 ms.

**GTX 1650 4 GB (torch FP32 stem + FP32 backbone, exclusive):**

| Res | tiles N | kept tokens | eager model | eager e2e | eager FPS | graph model | graph e2e | graph FPS | e2e speedup | peak VRAM eager → graph |
|---|---|---|---|---|---|---|---|---|---|---|
| 1920×1080 | 8160 | 576 | 13.91 ms | **15.28 ms** | **65.4** | 13.59 ms | 15.73 ms | 63.6 | 0.97× | 158.2 → 182.4 MB |
| 2048×1080 | 8704 | 576 | 14.16 ms | **15.75 ms** | **63.5** | 14.10 ms | 16.46 ms | 60.8 | 0.96× | 170.2 → 196.4 MB |
| 2048×2048 | 16384 | 576 | 21.14 ms | **23.75 ms** | **42.1** | 22.08 ms | 24.33 ms | 41.1 | 0.98× | 254.3 → 302.5 MB |

Decode alone: 1.87 / 1.82 / 1.95 ms. `max |Δ|` = 0.0 here too.

**Reading it honestly:** CUDA Graphs are a clear win on the 5060 Ti (model 1.8–3.0× faster, e2e 1.3–1.8×) and **no win on the GTX 1650** (both GPU-bound on FP32 and on a much slower host; replay e2e is 2–4% slower here, with +24–48 MB capture memory). Keeping the graph behind the bench path rather than always-on was deliberate.

### 2.4 Fused Triton BF16 stem — `results/*_stem_bench.json`

Batch 1 RGB float [0,1]; median CUDA-event time over 60 iterations; parity is Triton FP32-output vs torch FP32 reference.

| Device | Res | torch FP32 | Triton BF16→FP32 out | Triton BF16→BF16 out | speedup (FP32 out) | parity max_abs / mean_abs / rel_l2 |
|---|---|---|---|---|---|---|
| RTX 5060 Ti | 1920×1080 | 3.230 ms | **0.271 ms** | 0.243 ms | **11.92×** | 0.01643 / 0.000528 / 0.002409 |
| RTX 5060 Ti | 2048×1080 | 3.970 ms | **0.285 ms** | 0.223 ms | **13.93×** | 0.01658 / 0.000528 / 0.002406 |
| RTX 5060 Ti | 2048×2048 | 8.331 ms | **0.246 ms** | 0.316 ms | **33.87×** | 0.01787 / 0.000529 / 0.002408 |
| GTX 1650 | 1920×1080 | 5.930 ms | — (sm_75) | — | — | — |
| GTX 1650 | 2048×1080 | 6.261 ms | — | — | — | — |
| GTX 1650 | 2048×2048 | 10.833 ms | — | — | — | — |

Batched patch WHT for the Δ cache (RTX 5060 Ti, 37 patches of 16×16): torch 0.512 ms → Triton 0.068 ms, max_abs 0.0129. The Triton kernel itself is stable at **0.22–0.34 ms**; the torch reference time on the shared 5060 Ti fluctuated between runs (2.1–3.2 ms at 1080p, i.e. 7–12× speedup depending on VLLM load), so treat the absolute torch number as noisy and the Triton number as the real one.

### 2.5 Temporal Delta-WHT cache — `results/*_delta.json`

Protocol: 90 live 1920×1080 frames composited from `assets/demo_screen.jpg` with a moving cursor, one click ripple and a slide-in/out toast (`foveawht_ui/scenes.py`); τ = 0.00025, score threshold 0.10, batch 1, eager path (no CUDA Graph). Frame 0 is cold (full stem, K = 8160); the rest reuse cached tiles. A 4-frame warmup runs before timing and the cache is reset so the timed stream starts cold. Warmup + cold frame mean the 90-frame **mean** includes frame 0; medians are over all 90 frames.

| Device / stem | Full recompute mean (median) | Delta warm mean (median) | Speedup (mean / warm) | Active tiles warm, median (max) | Detection-mismatch frames | Last-frame max centre-logit Δ |
|---|---|---|---|---|---|---|
| GTX 1650 · torch FP32 | 15.53 ms (15.14) | **12.73 ms (12.47)** | **1.22× / 1.22×** | **8** (32) → 0.10% | **0 / 90** | 2.5e-4 |
| RTX 5060 Ti · Triton BF16 | 18.46 ms (17.91) | 19.84 ms (18.44) | **0.93× / 0.93×** | **8** (32) → 0.10% | **1 / 90** (warm) | 2.6e-4 |

Active-tile fraction: median 0.098%, mean 1.22% (mean is dominated by the cold frame at 100%). Warm tiles transformed per frame: mean 9.0, median 8, max 32 out of 8160.

**Reading it honestly:** the cache almost eliminates stem work (8 of 8160 tiles per steady-state frame) and keeps detections identical on the 1650, but it only skips stem work — the backbone, head and decode still run every frame. On the GTX 1650, where the torch FP32 stem costs ~6 ms of ~15 ms, that is a 1.22× end-to-end win. On the 5060 Ti the Triton stem is only ~0.27 ms, so the diff/indexing/patch-launch overhead is larger than the saved stem work and Δ is **7% slower** than a plain recompute. The Delta card in the demo is therefore shown for what it measures on that device (GTX 1650: 15.1 ms → 12.5 ms), not as a claim about the 5060 Ti. One warm frame on the 5060 Ti differed from full recompute between a detection set at threshold 0.10; centre logits agree to 2.6e-4.

### 2.6 Demo clip measurements — `demo_out/demo_metrics.json`

450 frames, 15.0 s, 30 fps, 1920×1080, GTX 1650, torch FP32 stem, score ≥ 0.30, τ = 0.00025. Per-frame wall-clock, GPU-synchronised before and after (`TemporalDeltaCache.step + decode + scale_detections`):

| metric | median | p90 | min | max |
|---|---|---|---|---|
| frame latency | **13.61 ms** | 16.03 ms | 11.57 ms | 104.02 ms |
| active Δ tiles (warm frames 1–449) | 8 (0.098%) | 10 (0.123%) | 0 | 132 (1.62%) |
| detections / frame | 26 | — | 23 | 29 |

Frame 0 is the cold full stem (28.3 ms) and frame 1 is 104 ms — first use of the delta patch path lets the allocator/kernel warm up; the sparkline shows both. Steady-state median is 13.6 ms, and the delta card's "full 15 ms → Δ 12.5 ms" comes from the GTX 1650 `delta.json` medians. Static single-image demo: `demo_out/demo_screen_overlay.png` + `demo_out/demo_screen_result.json` (27 detections at 0.30, 15.3 ms warmed single-frame model+decode+scale).

---

## 3. Training

![Training curves](assets/fig_training.svg)

- **Data — synthetic only, DOM-grounded.** 2,000 train + 200 val 1920×1080 screens generated by `synth/generate_screens.py`: 8 randomized HTML/CSS layout families (dashboard, music, ide, settings, modal, landing, chat, shop) rendered in headless Chromium; boxes/click points come from `getBoundingClientRect()` on tagged elements, not hand labels. Train: 44,850 boxes (22.43/img); val: 4,550 boxes (22.75/img; button 1277, input 384, icon 1083, text 931, card 875).
- **From scratch, GTX 1650, FP32, full 1920×1080, batch 4, ~33 min total** (29.6 min train + 3.8 min validation):
  - **Stage 1** — 5 epochs of a cosine schedule (stopped at epoch 5, best mAP@50 0.3856). `results/train_log.jsonl`, checkpoint `weights/ui_v2_stage1.pt`.
  - **Stage 2** — warm start from the stage-1 epoch-5 weights with a **fresh router**, router LR ×6 and router BCE weight ×1.5, 10 epochs; val mAP@50 rises 0.52 → 0.66. `results/train_log_stage2.jsonl`, final checkpoint `weights/ui_v2_best.pt` (epoch 10; checkpoint metrics mAP@50 0.6623 / mAP@50–95 0.4681).
  - Figures are plotted directly from those two logs (`scripts/make_figures.py`); stage boundary at epoch 5/6.
- The stage-2 router restart improved *detection* (mAP@50 0.386 → 0.662) far more than routing: Top-M UI recall was 0.36 at the end of stage 1 and 0.41 after stage 2. The router is the weakest link of the model; see Limitations.

---

## 4. Reproduce

```bash
git clone https://github.com/0Moon-Light/foveawht-ui.git
cd foveawht-ui
pip install -r requirements.txt          # torch, torchvision, numpy, pillow, triton (Linux), pytest, playwright

python -m pytest -q                      # 13 tests
python demo.py --image assets/demo_screen.jpg          # overlay PNG + Set-of-Mark JSON
python demo.py --video --gif --full-ms 15.1 --delta-ms 12.5   # 15 s 1080p30 clip (~2.5 min on GTX 1650)
python reproduce_bench.py --tag mygpu --kernel triton  # RTX 20xx+ ; use --kernel torch on GTX 16xx
```

`reproduce_bench.py` runs `bench/bench_stem.py` → `bench/bench_ui.py` → `bench/bench_delta.py` → `bench/eval.py` and writes `results/<tag>_{stem_bench,bench_ui,delta,eval_val,reproduce_log}.json`. It takes ~40–50 s on both tested GPUs. `--kernel auto` picks Triton on sm_80+ and the torch reference elsewhere; `--only eval` runs a single step.

**Training data** is not shipped in full (train split is 187 MB). The val split (200 images, 19 MB) is included so `eval` reproduces out of the box; regenerate the full dataset with Playwright installed:

```bash
python synth/generate_screens.py --n-train 2000 --n-val 200 --out data/synth
python scripts/train.py --data data/synth --epochs 5 --batch-size 4 --workers 4 --out weights/stage1.pt
python scripts/train.py --data data/synth --epochs 10 --init-from weights/stage1.pt \
    --reset-router --router-lr-scale 6.0 --router-loss-weight 1.5 --batch-size 4 --workers 4 \
    --out weights/best.pt
```

`demo_app.py` is an optional Gradio single-image / upload UI (requires `gradio`, not in `requirements.txt`). Static overlay rendering lives in `foveawht_ui/viz.py`; the 15 s clip is drawn by `scripts/make_demo.py`.

### Repository layout

```
foveawht_ui/      model, stem (Triton + torch WHT), targets, losses, decode, delta, data, metrics, infer, viz, scenes
bench/            bench_stem.py, bench_ui.py, bench_delta.py, eval.py
scripts/          train.py, make_demo.py (15 s clip renderer), make_figures.py
synth/            generate_screens.py (DOM-grounded synthetic UI generator)
tests/            13 pytest tests (Hadamard/WHT kernels, Triton parity, stem padding/DC-only, route budget, shapes, backward, decode, targets, GIoU, losses, delta cache parity)
weights/          ui_v2_best.pt (epoch 10), ui_v2_stage1.pt
results/          raw JSON/JSONL outputs of every number in this README
assets/           demo_screen.jpg, fig_architecture.svg, fig_training.svg/.png
demo_out/         demo.mp4, demo.gif, poster + stills, demo_metrics.json, single-image overlay + JSON
```

---

## 5. Limitations (please read)

- **Synthetic-only evaluation.** All mAP numbers are on 200 held-out synthetic Chromium-rendered screens from the same 8 layout generators as training. There is **no real-world UI evaluation**, no mobile/desktop-native screens and no test split beyond val. Treat 0.66 mAP@50 as a proof of the architecture, not a production accuracy claim.
- **Checkpoint and threshold selection share the val split.** Epoch selection and the 0.10 threshold were both chosen by looking at val, so headline numbers are mildly optimistic (threshold 0.10 vs 0.30 costs ~0.11 mAP@50).
- **The router is weak.** Top-M UI tile recall is **0.41** (precision 0.33) against an oracle ranking of the same target at 0.93; only 55% of GT box centres are covered. The backbone tolerates it because the 512 foveal tokens still overlap most objects, but a better router is the clearest path to gains. Frozen-feature probes and multi-scale context variants did not lift BCE meaningfully, so the current router is what it is.
- **Class imbalance.** `card` AP@50 is 0.21 (large, nested boxes on a coarse 16-px grid); `icon` is 0.93. `button`/`input` are 0.84/0.65.
- **NMS-free decode leaves duplicates.** The 3×3 local max-pool only suppresses peaks within one 16-px tile of a stronger peak, so wide buttons can produce neighbouring boxes (27.5 predictions/image vs 22.75 GT; visible as doubled labels in the demo overlay around "Play all").
- **Hardware caveats.**
  - GTX 1650 cannot run BF16 Triton (needs sm_80+), so it always uses the torch FP32 stem; it is **not** a fair latency picture of the Triton stem.
  - The RTX 5060 Ti was shared with a VLLM server (~14.7 GB VRAM) during all measurements, so its absolute latencies (and the torch reference stem times) are noisy and include contention; across runs eager 1080p model time ranged roughly 12–15 ms. Triton kernel times (0.22–0.34 ms) were stable.
  - The demo video was rendered on the GTX 1650, not the 5060 Ti (the remote machine lacks ffmpeg/fonts). Its "12.9 ms" card is a 1650 torch-stem number.
  - `bench_ui` uses uniform random inputs, which yield 122–157 detections at threshold 0.10 (more than the ~27 on a real screen), so decode/e2e wall-clock there overstates CPU JSON-shaping cost relative to the demo.
- **CUDA Graph trade-off is device-dependent.** Big win on the 5060 Ti (e2e 1.62× at 1080p), no win and slightly negative e2e on the GTX 1650 (0.96–0.98×), at the cost of +24–48 MB VRAM.
- **Temporal Delta-WHT only accelerates the stem.** Backbone, head and decode run every frame with the full refreshed 576-token grid. It is a 1.22× win on the 1650 (torch FP32 stem) and a 0.93× net loss on the 5060 Ti (Triton stem is 0.27 ms). It also requires a full-screen tensor comparison each frame and batch size 1; BF16 stem rounding caused 1 of 90 frames on the 5060 Ti to differ in the detection list (centre logits within 2.6e-4).
- **Single-frame model.** No temporal tracking or smoothing across frames; every frame is decoded independently. No task-success evaluation for click points.
- **No external baselines were measured.** No OmniParser/VLM/other detector was run on this data, so no latency or accuracy comparison to other systems is claimed.

---

## License

MIT — see [LICENSE](LICENSE).
