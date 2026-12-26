#!/usr/bin/env python3
"""Real-world test split from live web pages + DOM-heuristic labels.

This split is a held-out external test set: it is NEVER used for training,
threshold selection, checkpoint selection or calibration. Labels come from
DOM heuristics (roles/tags/class-name tokens) on live rendered pages, so they
are noisy browser-geometry ground truth, not human annotators; see README
Limitations.

Pipeline per seed site (headless Chromium at 1920x1080):
  1. load the seed page, wait for DOM + fonts + a short settle,
  2. collect same-origin content links (navigation/legal/auth/cookie filtered),
  3. screenshot the seed and up to `per_seed - 1` discovered pages,
  4. extract visible element rectangles with getBoundingClientRect() and map
     tags/ARIA/class hints to button / input / icon / text / card.

Output:
  data/real/test/images/*.jpg
  data/real/test/labels.jsonl

Usage:
  CHROME_PATH=/path/to/chrome python synth/generate_real.py --out data/real \
      --per-seed 14 --workers 8 --max-pages 350
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from urllib.parse import urlparse

from playwright.sync_api import sync_playwright

CHROME_DEFAULT = "/home/moonlight/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome"

SEEDS = [
    # encyclopedic / heavy text
    "https://en.wikipedia.org/wiki/Web_browser",
    "https://en.wikipedia.org/wiki/User_interface",
    "https://en.wikipedia.org/wiki/Software_design_pattern",
    "https://en.wikipedia.org/wiki/Operating_system",
    # code hosting / developer
    "https://github.com/torvalds/linux",
    "https://github.com/pytorch/pytorch",
    "https://github.com/microsoft/vscode",
    "https://github.com/facebook/react",
    "https://github.com/vercel/next.js",
    "https://github.com/explore",
    # news / discussion
    "https://news.ycombinator.com/",
    "https://news.ycombinator.com/newest",
    "https://news.ycombinator.com/ask",
    # docs / frameworks
    "https://docs.python.org/3/library/index.html",
    "https://developer.mozilla.org/en-US/docs/Web/HTML",
    "https://docs.github.com/en",
    "https://tailwindcss.com/docs/installation",
    "https://react.dev/learn",
    "https://vite.dev/guide/",
    "https://fastapi.tiangolo.com/tutorial/",
    "https://ui.shadcn.com/docs/components",
    "https://getbootstrap.com/docs/5.3/getting-started/introduction/",
    "https://vuejs.org/guide/introduction.html",
    "https://daisyui.com/components/",
    "https://docs.pytest.org/en/stable/",
    "https://webpack.js.org/",
    # SaaS / admin / landing / free templates
    "https://tailadmin.com/",
    "https://vercel.com/templates",
    "https://ui.shadcn.com/examples",
    "https://grafana.com/",
    "https://supabase.com/",
    "https://linear.app/",
    "https://www.notion.com/",
    "https://www.figma.com/",
    "https://dribbble.com/shots",
    "https://www.shopify.com/",
    "https://www.bbc.com/",
    "https://www.coursera.org/",
    "https://www.khanacademy.org/",
    "https://dev.to/",
    "https://hashnode.com/",
    "https://www.geeksforgeeks.org/",
    "https://www.atlassian.com/software/jira",
    "https://slack.com/",
    "https://discord.com/",
    "https://stripe.com/",
]

EXTRACT_JS = r"""
() => {
  const W = innerWidth, H = innerHeight;
  const out = [];
  const seenEls = new Set();
  const SKIP_TAGS = new Set(['HTML','BODY','MAIN','HEAD','SCRIPT','STYLE','LINK','META','NOSCRIPT','svg']);
  const BAD_HREF = /(login|log-in|signin|sign-in|signup|sign-up|register|logout|signout|cart|checkout|privacy|terms|legal|cookie|consent|subscribe|advertis|sponsor|download|\.(pdf|zip|jpg|jpeg|png|gif|svg|mp4|mp3|webp|ico|xml)(\?|$))/i;
  function visible(el) {
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || cs.visibility === 'collapse') return false;
    if (parseFloat(cs.opacity) < 0.12) return false;
    if (el.getAttribute('aria-hidden') === 'true') return false;
    if (el.closest('[hidden]')) return false;
    return true;
  }
  function rectOf(el) {
    const r = el.getBoundingClientRect();
    const x1 = Math.max(0, r.left), y1 = Math.max(0, r.top);
    const x2 = Math.min(W, r.right), y2 = Math.min(H, r.bottom);
    const w = x2 - x1, h = y2 - y1;
    if (w < 6 || h < 6) return null;
    const full = Math.max(1, r.width * r.height);
    if (w * h < 0.50 * full) return null;  // mostly clipped/offscreen
    return {x1, y1, x2, y2, w, h, area: w * h};
  }
  function add(type, el, r, extra={}) {
    if (seenEls.has(type + '|' + (el.id || '') + '|' + r.x1.toFixed(0) + ',' + r.y1.toFixed(0) + ',' + r.x2.toFixed(0) + ',' + r.y2.toFixed(0))) return;
    const tag = (el.tagName || '').toLowerCase();
    if (SKIP_TAGS.has(el.tagName) && tag !== 'svg') return;
    out.push({
      type,
      box: [r.x1, r.y1, r.x2, r.y2],
      click: [(r.x1 + r.x2) / 2, (r.y1 + r.y2) / 2],
      tag,
      ...extra,
    });
  }
  function textOf(el) {
    const t = (el.innerText || el.textContent || el.value || el.getAttribute('aria-label') || el.getAttribute('title') || '').trim();
    return t.replace(/\s+/g, ' ');
  }
  const V = W * H;

  // ---- buttons
  const btnSel = 'button, [role="button"], input[type="button"], input[type="submit"], input[type="reset"], a.btn, a[class*="btn"], [class*="button"], [class*="Button"]';
  for (const el of document.querySelectorAll(btnSel)) {
    if (!visible(el)) continue;
    const r = rectOf(el);
    if (!r || r.w < 10 || r.h < 10) continue;
    if (r.w > 0.42 * W || r.h > 0.30 * H || r.area > 0.08 * V) continue;
    // skip containers with many button-like children
    if (el.querySelector && el.querySelector('button, [role="button"]')) continue;
    const txt = textOf(el);
    const hasSvg = !!el.querySelector('svg, img, i');
    if (!txt && !hasSvg && !['INPUT','BUTTON'].includes(el.tagName)) continue;
    add('button', el, r);
  }
  // ---- inputs
  const inpSel = 'input:not([type="hidden"]):not([type="button"]):not([type="submit"]):not([type="reset"]):not([type="checkbox"]):not([type="radio"]), textarea, select, [role="searchbox"], [role="textbox"], [contenteditable="true"]';
  for (const el of document.querySelectorAll(inpSel)) {
    if (!visible(el)) continue;
    const r = rectOf(el);
    if (!r || r.w < 12 || r.h < 10) continue;
    if (r.area > 0.20 * V) continue;
    if ((el.getAttribute('type') || '').toLowerCase() === 'range') continue;
    add('input', el, r);
  }
  // ---- icons: visible small standalone svg/img or icon-font elements
  for (const el of document.querySelectorAll('svg, [class*="icon"], [class*="Icon"], i.fa, i[class*="fa-"]')) {
    if (!visible(el)) continue;
    const r = rectOf(el);
    if (!r) continue;
    if (r.w < 8 || r.h < 8 || r.w > 64 || r.h > 64) continue;
    if (r.area > 0.006 * V) continue;
    // svg inside a button: still an icon (different class), keep
    add('icon', el, r);
  }
  // ---- text: semantic content elements with direct/meaningful text
  const textSel = 'h1, h2, h3, h4, h5, h6, p, li, blockquote, figcaption, caption, th, td, dt, dd, label, a';
  for (const el of document.querySelectorAll(textSel)) {
    if (!visible(el)) continue;
    const r = rectOf(el);
    if (!r || r.w < 8 || r.h < 8 || r.area < 110) continue;
    if (r.w > 0.92 * W && r.h > 0.20 * H) continue;   // huge wrappers
    if (r.area > 0.22 * V) continue;
    const txt = textOf(el);
    if (txt.length < 2) continue;
    if (el.tagName === 'A') {
      // links only as text when short inline links, not nav/menu blocks/cards
      const cls = ((el.className && el.className.baseVal) || el.className || '').toString().toLowerCase();
      if (/btn|button|card|nav|menu|tab|logo|icon/.test(cls)) continue;
      if (r.h > 64) continue;
      if (el.querySelector('p, div, h1, h2, h3, article')) continue;
    }
    if (el.tagName === 'LI' && r.h > 180) continue;
    add('text', el, r);
  }
  // ---- cards / panels / dialogs
  const cardSel = 'article, [role="article"], dialog, [role="dialog"], [class*="card"], [class*="Card"], [class*="modal"], [class*="Modal"], [class*="panel"], [class*="Panel"]';
  for (const el of document.querySelectorAll(cardSel)) {
    if (!visible(el)) continue;
    const r = rectOf(el);
    if (!r || r.w < 120 || r.h < 60) continue;
    if (r.area < 0.004 * V || r.area > 0.48 * V) continue;
    if (r.w > 0.96 * W && r.h > 0.85 * H) continue;
    const txt = textOf(el);
    if (!txt && !el.querySelector('img, svg')) continue;
    add('card', el, r);
  }

  // ---- remove near-identical duplicates (same type, IoU > 0.9)
  const ded = [];
  function iou(a, b) {
    const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
    const x2 = Math.min(a[2], b[2]), y2 = Math.min(a[3], b[3]);
    const iw = x2 - x1, ih = y2 - y1;
    if (iw <= 0 || ih <= 0) return 0;
    const inter = iw * ih;
    const aa = (a[2]-a[0])*(a[3]-a[1]), ab = (b[2]-b[0])*(b[3]-b[1]);
    return inter / Math.max(1e-6, aa + ab - inter);
  }
  for (const b of out) {
    let dup = false;
    for (const d of ded) {
      if (d.type === b.type && iou(d.box, b.box) > 0.90) { dup = true; break; }
    }
    if (!dup) ded.push(b);
  }

  // ---- discover same-origin content links for crawling
  const links = [];
  const origin = location.origin;
  for (const a of document.querySelectorAll('a[href]')) {
    if (!visible(a)) continue;
    const r = a.getBoundingClientRect();
    if (r.width < 8 || r.height < 8) continue;
    if (r.bottom < 0 || r.top > H) continue;
    let href;
    try { href = new URL(a.href, location.href); } catch (e) { continue; }
    if (href.origin !== origin) continue;
    if (!/^https?:$/.test(href.protocol)) continue;
    if (href.hash) href.hash = '';
    if (BAD_HREF.test(href.pathname + href.search)) continue;
    if (href.pathname === location.pathname && href.search === location.search) continue;
    if (/\.(pdf|zip|jpg|jpeg|png|gif|svg|mp4|mp3|webp|ico|xml|json|css|js)(\?|$)/i.test(href.pathname)) continue;
    if (href.href.length > 240) continue;
    links.push(href.href);
  }
  return {
    boxes: ded.map(b => ({type: b.type, box: b.box.map(v => Math.round(v * 10) / 10), click: b.click.map(v => Math.round(v * 10) / 10)})),
    links: Array.from(new Set(links)),
    url: location.href,
    title: document.title || '',
  };
}
"""


def _chrome_path() -> str:
    p = os.environ.get("CHROME_PATH")
    if p:
        return p
    if Path(CHROME_DEFAULT).exists():
        return CHROME_DEFAULT
    return ""


def _normalise_record(res: dict) -> dict:
    # limit runaway pages to a usable annotation density
    boxes = res.get("boxes", [])
    # sanity: visible bounded boxes only, drop degenerate rectangles
    clean = []
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        if x2 - x1 < 5 or y2 - y1 < 5:
            continue
        b["box"] = [round(float(v), 1) for v in b["box"]]
        b["click"] = [round(float(v), 1) for v in b["click"]]
        clean.append(b)
    return {
        "file": "",
        "width": 1920,
        "height": 1080,
        "layout": "real",
        "url": res.get("url", ""),
        "title": res.get("title", "")[:160],
        "boxes": clean,
    }


def render_seed(task):
    task_id, seed_url, per_seed, out_root, seed = task
    rng = random.Random(seed)
    out = Path(out_root) / "test"
    (out / "images").mkdir(parents=True, exist_ok=True)
    records = []
    chrome = _chrome_path()
    with sync_playwright() as pw:
        launch_kwargs = {"headless": True, "args": ["--no-sandbox", "--disable-gpu",
                                                    "--font-render-hinting=none",
                                                    "--disable-blink-features=AutomationControlled"]}
        if chrome:
            launch_kwargs["executable_path"] = chrome
        browser = pw.chromium.launch(**launch_kwargs)
        ctx = browser.new_context(
            viewport={"width": 1920, "height": 1080}, device_scale_factor=1,
            user_agent=("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"),
            ignore_https_errors=True,
        )
        page = ctx.new_page()
        page.set_default_timeout(22000)
        page.set_default_navigation_timeout(22000)

        def open_url(url):
            try:
                page.goto(url, wait_until="domcontentloaded", timeout=22000)
                try:
                    page.wait_for_timeout(1400)
                    page.evaluate("() => document.fonts && document.fonts.ready")
                    page.wait_for_timeout(400)
                except Exception:
                    pass
                return True
            except Exception:
                return False

        pending_links = []
        entry_ok = open_url(seed_url)
        if not entry_ok:
            try:
                browser.close()
            except Exception:
                pass
            return task_id, records, 0
        try:
            res = page.evaluate(EXTRACT_JS)
        except Exception:
            res = {"boxes": [], "links": [], "url": seed_url, "title": ""}
        pending_links = [u for u in res.get("links", []) if u != seed_url]

        # deterministic shuffled link order, prefer a spread of paths
        rng.shuffle(pending_links)
        seen_paths = set()
        spread = []
        for u in pending_links:
            p = urlparse(u)
            key = "/".join(p.path.split("/")[:3])
            if key in seen_paths:
                continue
            seen_paths.add(key)
            spread.append(u)
        candidates = spread + [u for u in pending_links if u not in spread]
        # add the seed first
        queue = [seed_url] + candidates[: max(0, per_seed - 1)]
        captured = 0
        for j, url in enumerate(queue):
            if j > 0:
                if not open_url(url):
                    continue
                try:
                    res = page.evaluate(EXTRACT_JS)
                except Exception:
                    continue
            boxes = res.get("boxes", [])
            if len(boxes) < 3:
                continue
            idx = task_id * 1000 + captured
            rel = f"images/real_{idx:06d}.jpg"
            try:
                page.screenshot(path=str(out / rel), type="jpeg", quality=86)
            except Exception:
                continue
            rec = _normalise_record(res)
            rec["file"] = rel
            rec["seed_url"] = seed_url
            records.append(rec)
            captured += 1
            if captured >= per_seed:
                break
        try:
            browser.close()
        except Exception:
            pass
    return task_id, records, captured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--per-seed", type=int, default=14)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-pages", type=int, default=350)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--seeds-file", default="")
    args = ap.parse_args()
    seeds = SEEDS
    if args.seeds_file:
        seeds = [ln.strip() for ln in Path(args.seeds_file).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    out = Path(args.out)
    tasks = [(i, u, args.per_seed, str(out), args.seed + i) for i, u in enumerate(seeds)]
    t0 = time.time()
    with Pool(args.workers) as pool:
        results = pool.map(render_seed, tasks)
    all_recs = []
    for task_id, recs, captured in sorted(results, key=lambda x: x[0]):
        print(f"  [{task_id:02d}] {len(recs)}/{args.per_seed} pages {tasks[task_id][1]}", flush=True)
        all_recs.extend(recs)
    all_recs.sort(key=lambda r: r["file"])
    # enforce a global cap, preferring the natural round-robin across seeds
    if args.max_pages and len(all_recs) > args.max_pages:
        keep = []
        by_seed = {}
        for r in all_recs:
            by_seed.setdefault(r.get("seed_url", ""), []).append(r)
        order = sorted(by_seed)
        rank = {s: 0 for s in order}
        while len(keep) < args.max_pages:
            progressed = False
            for s in order:
                k = rank[s]
                if k < len(by_seed[s]) and len(keep) < args.max_pages:
                    keep.append(by_seed[s][k])
                    rank[s] = k + 1
                    progressed = True
            if not progressed:
                break
        all_recs = sorted(keep, key=lambda r: r["file"])
    test_dir = out / "test"
    (test_dir / "images").mkdir(parents=True, exist_ok=True)
    # remove images not kept (if rerun / cap)
    kept_files = {r["file"] for r in all_recs}
    for p in (test_dir / "images").glob("real_*.jpg"):
        if f"images/{p.name}" not in kept_files:
            p.unlink()
    with open(test_dir / "labels.jsonl", "w") as f:
        for r in all_recs:
            r.pop("seed_url", None)
            f.write(json.dumps(r) + "\n")
    n_boxes = [len(r["boxes"]) for r in all_recs]
    c = Counter(b["type"] for r in all_recs for b in r["boxes"])
    domains = Counter(urlparse(r["url"]).netloc for r in all_recs)
    summary = {
        "out": str(test_dir),
        "images": len(all_recs),
        "boxes_per_image_min_mean_max": [min(n_boxes), round(sum(n_boxes) / max(1, len(n_boxes)), 2), max(n_boxes)],
        "class_counts": dict(c),
        "domains": dict(domains),
        "unique_urls": len({r["url"] for r in all_recs}),
        "time_s": round(time.time() - t0, 1),
    }
    print(json.dumps(summary, indent=2))
    (test_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("saved", test_dir / "labels.jsonl")


if __name__ == "__main__":
    main()
