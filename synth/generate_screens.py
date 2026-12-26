#!/usr/bin/env python3
"""DOM-grounded synthetic UI screenshot generator.

Renders randomized, realistic HTML/CSS app screens in headless Chromium and
extracts pixel-exact ground truth from the DOM (`getBoundingClientRect()` on
elements tagged `data-ui`). No manual labelling, no external assets.

Classes: button, input, icon, text, card.

Output layout:
  <out>/<split>/images/000000.jpg ...
  <out>/<split>/labels.jsonl   one JSON per line:
      {"file":"images/000000.jpg","width":1920,"height":1080,
       "boxes":[{"type":"button","box":[x1,y1,x2,y2],"click":[cx,cy]}, ...]}

Usage:
  python synth/generate_screens.py --n-train 1600 --n-val 160 --out data/synth
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ICON_PATHS = [
    "M3 12l2-2m0 0l7-7 7 7M5 10v10a1 1 0 001 1h3m10-11l2 2m-2-2v10a1 1 0 01-1 1h-3m-6 0a1 1 0 001-1v-4a1 1 0 011-1h2a1 1 0 011 1v4a1 1 0 001 1h0",
    "M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z",
    "M10 3v2m4-2v2M4 9h2m-2 4h2m12-4h2m-2 4h2M6 6l1.5 1.5M18 6l-1.5 1.5M6 18l1.5-1.5M18 18l-1.5-1.5",
    "M12 21a9 9 0 100-18 9 9 0 000 18zm0-14v5l3 2",
    "M4.318 6.318a4.5 4.5 0 000 6.364L12 20.364l7.682-7.682a4.5 4.5 0 00-6.364-6.364L12 7.636l-1.318-1.318a4.5 4.5 0 00-6.364 0z",
    "M15 17h5l-1.4-1.4A2 2 0 0118 14.2V11a6 6 0 10-12 0v3.2c0 .5-.2 1-.6 1.4L4 17h5m6 0v1a3 3 0 11-6 0v-1m6 0H9",
    "M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z",
    "M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2m-6 9l2 2 4-4",
    "M3 3h2l.4 2M7 13h10l4-8H5.4M7 13L5.4 5M7 13l-2.293 2.293c-.63.63-.184 1.707.707 1.707H17m0 0a2 2 0 100 4 2 2 0 000-4zm-8 2a2 2 0 11-4 0 2 2 0 014 0z",
    "M4 6h16M4 12h16M4 18h16",
    "M9 19V6l12-3v13M9 19c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2zm12-3c0 1.105-1.343 2-3 2s-3-.895-3-2 1.343-2 3-2 3 .895 3 2z",
    "M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z",
    "M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z",
    "M12 6V4m0 2a2 2 0 100 4m0-4a2 2 0 110 4m-6 8a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4m6 6v10m6-2a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4",
    "M8 7V3m8 4V3m-9 8h10M5 21h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v12a2 2 0 002 2z",
    "M3 8l7.89 5.26a2 2 0 002.22 0L21 8M5 19h14a2 2 0 002-2V7a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z",
    "M13 10V3L4 14h7v7l9-11h-7z",
    "M12 4v1m6 11h2m-6 0h-2v4m0-11v3m0 0h.01M12 12h4.01M16 20h4M4 12h4m12 0h.01M5 8h2a1 1 0 001-1V5a1 1 0 00-1-1H5a1 1 0 00-1 1v2a1 1 0 001 1zm14 0h2a1 1 0 001-1V5a1 1 0 00-1-1h-2a1 1 0 00-1 1v2a1 1 0 001 1zM5 20h2a1 1 0 001-1v-2a1 1 0 00-1-1H5a1 1 0 00-1 1v2a1 1 0 001 1z",
    "M7 8h10M7 12h4m1 8l-4-4H5a2 2 0 01-2-2V6a2 2 0 012-2h14a2 2 0 012 2v8a2 2 0 01-2 2h-3l-4 4z",
    "M5 13l4 4L19 7",
]

WORDS_NAV = ["Dashboard", "Projects", "Analytics", "Messages", "Calendar", "Settings",
             "Library", "Playlists", "Discover", "Inbox", "Files", "Team", "Billing", "Reports"]
WORDS_BTN = ["New Project", "Save changes", "Upgrade", "Get started", "Download", "Share",
             "Continue", "Add member", "Export", "Open", "Apply", "Send", "Sign in", "Learn more",
             "Create", "View all", "Subscribe", "Connect", "Manage", "Invite"]
WORDS_TITLE = ["Good morning, Alex", "Project overview", "Design system", "Your library",
               "Monthly report", "Recent activity", "Welcome back", "Workspace settings",
               "Team performance", "Now playing", "Sales dashboard", "Getting started"]
WORDS_TEXT = ["Last updated 2 minutes ago", "12 tasks remaining this week",
              "Everything is up to date", "Free plan · 3 of 10 projects used",
              "Shared with your team", "New update available", "3 new notifications",
              "Changes saved automatically", "Synced across all devices", "Members online"]
WORDS_INPUT = ["Search anything...", "Search projects", "Enter email address", "Type a message...",
               "Filter by name", "Search songs, artists...", "Find settings", "Add a comment"]

THEMES = [
    # bg1, bg2, panel, panel2, text, muted, border, accent
    ("#070b14", "#0f172a", "#111a2e", "#16223a", "#f1f5f9", "#94a3b8", "#243049", "#6366f1"),
    ("#0b0f10", "#111827", "#151d1f", "#1c282b", "#ecfeff", "#94a3b8", "#2b3a3f", "#22c55e"),
    ("#120b18", "#1c1126", "#1f162b", "#2a1d38", "#faf5ff", "#a1a1aa", "#3c2a4d", "#d946ef"),
    ("#0c1218", "#101b24", "#13212c", "#1a2c3a", "#e0f2fe", "#94a3b8", "#253b4d", "#0ea5e9"),
    ("#f7f8fb", "#eef1f7", "#ffffff", "#f4f6fb", "#0f172a", "#64748b", "#e2e8f0", "#2563eb"),
    ("#f5f2ee", "#ece7e1", "#ffffff", "#f7f4f0", "#1c1917", "#78716c", "#e7e5e4", "#ea580c"),
    ("#0e1116", "#161b22", "#1b222c", "#222b37", "#f0f6fc", "#8b949e", "#30363d", "#f78166"),
    ("#0a0f1c", "#101a35", "#121e3e", "#192850", "#eff6ff", "#93a4c8", "#263763", "#f59e0b"),
    ("#07110f", "#0d1f1a", "#112821", "#16352c", "#ecfdf5", "#86a89d", "#21443a", "#14b8a6"),
    ("#111013", "#1a181e", "#211f27", "#2a2733", "#f5f5f5", "#a3a3a3", "#38343f", "#f43f5e"),
]


def svg_icon(path, color="currentColor", size=22, sw=1.8):
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round" '
            f'stroke-linejoin="round"><path d="{path}"/></svg>')


def blob_bg(rng, dark):
    shapes = []
    n = rng.randint(2, 5)
    colors = ["#6366f1", "#ec4899", "#f59e0b", "#22d3ee", "#8b5cf6", "#10b981", "#f43f5e", "#3b82f6"]
    for _ in range(n):
        x = rng.randint(-15, 115)
        y = rng.randint(-15, 115)
        w = rng.randint(220, 700)
        h = rng.randint(220, 700)
        c = rng.choice(colors)
        o = rng.uniform(0.10, 0.34) if dark else rng.uniform(0.10, 0.24)
        blur = rng.randint(40, 120)
        shapes.append(
            f'<div style="position:absolute;left:{x}%;top:{y}%;width:{w}px;height:{h}px;'
            f'border-radius:50%;background:{c};opacity:{o:.2f};filter:blur({blur}px);'
            f'transform:translate(-50%,-50%)"></div>')
    if rng.random() < 0.55:
        # decorative image-like textured panel (distractor, unlabeled)
        x = rng.randint(0, 65)
        y = rng.randint(0, 65)
        w = rng.randint(300, 900)
        h = rng.randint(200, 650)
        c1 = rng.choice(["#1e3a8a", "#7c2d12", "#14532d", "#581c87", "#831843", "#0c4a6e"])
        c2 = rng.choice(["#f97316", "#06b6d4", "#a855f7", "#84cc16", "#f43f5e", "#eab308"])
        rot = rng.randint(0, 360)
        shapes.append(
            f'<div style="position:absolute;left:{x}%;top:{y}%;width:{w}px;height:{h}px;'
            f'border-radius:{rng.randint(8, 60)}px;opacity:{rng.uniform(0.16, 0.42):.2f};'
            f'background:conic-gradient(from {rot}deg, {c1}, {c2}, {c1});'
            f'filter:blur({rng.randint(0, 10)}px)"></div>')
    return "".join(shapes)


def page_css(theme, rng):
    bg1, bg2, panel, panel2, text, muted, border, accent = theme
    radius = rng.choice([8, 10, 12, 16, 20])
    font = rng.choice(["Inter, 'DejaVu Sans', system-ui, sans-serif",
                       "'DejaVu Sans', system-ui, sans-serif",
                       "'DejaVu Serif', Georgia, serif"])
    return f"""
*{{box-sizing:border-box}}
html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;
  font-family:{font};color:{text};background:linear-gradient(135deg,{bg1},{bg2});}}
.app{{position:absolute;inset:0;display:flex;flex-direction:column;}}
.side{{width:{rng.randint(210,280)}px;flex:none;padding:22px 16px;
  background:rgba(255,255,255,0.035);border-right:1px solid {border};
  display:flex;flex-direction:column;gap:10px;}}
.brand{{display:flex;align-items:center;gap:10px;font-weight:700;font-size:20px;padding:4px 8px 16px;}}
.nav{{display:flex;align-items:center;gap:12px;padding:{rng.randint(8,13)}px 12px;
  border-radius:{radius}px;color:{muted};font-size:15px;}}
.nav.active{{background:{accent}33;color:{text};font-weight:600;border:1px solid {accent}55;}}
.main{{flex:1;min-width:0;display:flex;flex-direction:column;overflow:hidden;}}
.top{{display:flex;align-items:center;gap:14px;padding:{rng.randint(16,24)}px {rng.randint(22,34)}px;
  border-bottom:1px solid {border};background:rgba(255,255,255,0.02);}}
.content{{flex:1;padding:{rng.randint(20,34)}px;overflow:hidden;display:flex;flex-direction:column;gap:{rng.randint(14,24)}px;}}
.card{{background:{panel};border:1px solid {border};border-radius:{radius}px;
  box-shadow:0 12px 34px rgba(0,0,0,{0.28 if bg1.startswith('#0') or bg1.startswith('#1') else 0.08});}}
.row{{display:flex;gap:{rng.randint(14,22)}px;}}
.col{{display:flex;flex-direction:column;gap:{rng.randint(10,18)}px;}}
.muted{{color:{muted};font-size:14px;}}
.title{{font-size:{rng.randint(24,34)}px;font-weight:750;letter-spacing:-0.5px;margin:0;}}
.sub{{font-size:{rng.randint(14,17)}px;color:{muted};margin:0;}}
input[data-ui]{{background:{panel2};border:1px solid {border};color:{text};
  border-radius:{max(6,radius-2)}px;padding:{rng.randint(9,14)}px {rng.randint(12,18)}px;
  font-size:{rng.randint(13,16)}px;outline:none;font-family:inherit;}}
button[data-ui]{{border:0;font-family:inherit;font-size:{rng.randint(13,16)}px;font-weight:600;
  padding:{rng.randint(9,14)}px {rng.randint(16,24)}px;border-radius:{max(7,radius-2)}px;
  display:inline-flex;align-items:center;justify-content:center;gap:8px;white-space:nowrap;}}
button.pri{{background:{accent};color:white;box-shadow:0 6px 18px {accent}44;}}
button.ghost{{background:transparent;color:{text};border:1px solid {border};}}
button.soft{{background:{accent}22;color:{text};border:1px solid {accent}55;}}
.icon{{display:inline-flex;align-items:center;justify-content:center;color:{text};}}
.iconbtn{{background:{panel2};border:1px solid {border};border-radius:{radius}px;padding:9px;display:inline-flex;align-items:center;justify-content:center;}}
.kpi{{font-size:{rng.randint(28,40)}px;font-weight:800;letter-spacing:-1px;}}
.pill{{padding:5px 11px;border-radius:99px;font-size:12px;font-weight:700;background:{accent}33;color:{text};}}
.bar{{height:8px;border-radius:99px;background:{panel2};overflow:hidden;}}
.bar>i{{display:block;height:100%;background:{accent};border-radius:99px;}}
.avatar{{width:38px;height:38px;border-radius:50%;background:linear-gradient(135deg,{accent},#f472b6);flex:none;}}
.thumb{{border-radius:{radius-4}px;background:linear-gradient(135deg,{accent},{rng.choice(['#f472b6','#38bdf8','#fb923c','#a78bfa'])});flex:none;}}
.mono{{font-family:'DejaVu Sans Mono',monospace;}}
"""


def random_icon(rng, size=None):
    return svg_icon(rng.choice(ICON_PATHS), size=size or rng.randint(18, 24))


def btn(rng, label=None, kind=None, icon=False, small=False):
    label = label or rng.choice(WORDS_BTN)
    kind = kind or rng.choice(["pri", "ghost", "soft"])
    pad = "7px 12px;font-size:12px" if small else ""
    ic = (svg_icon(rng.choice(ICON_PATHS), size=15, sw=2) if icon else "")
    return (f'<button data-ui="button" class="{kind}" style="{pad}">{ic}'
            f'<span>{label}</span></button>')


def iconbtn(rng):
    return (f'<button data-ui="button" class="iconbtn">'
            f'{svg_icon(rng.choice(ICON_PATHS), size=rng.randint(17,21))}</button>')


def inp(rng, w=None, placeholder=None):
    w = w or rng.randint(190, 440)
    ph = placeholder or rng.choice(WORDS_INPUT)
    return f'<input data-ui="input" style="width:{w}px" placeholder="{ph}">'


def txt(rng, text=None, tag="p", cls="sub", size=None):
    text = text or (rng.choice(WORDS_TITLE) if tag in ("h1", "h2", "h3") else rng.choice(WORDS_TEXT))
    style = f"font-size:{size}px" if size else ""
    if tag in ("h1", "h2", "h3"):
        return f'<{tag} data-ui="text" class="title" style="{style}">{text}</{tag}>'
    return f'<{tag} data-ui="text" class="{cls}" style="{style}">{text}</{tag}>'


def card_box(rng, inner, style="", w=None, pad=None):
    pad = pad if pad is not None else rng.randint(16, 24)
    wstyle = f"width:{w}px;flex:none;" if w else "flex:1;min-width:0;"
    return f'<div data-ui="card" class="card" style="{wstyle}padding:{pad}px;{style}">{inner}</div>'


def nav_items(rng, n=6):
    words = rng.sample(WORDS_NAV, k=min(n, len(WORDS_NAV)))
    out = []
    for i, w in enumerate(words):
        active = " active" if i == rng.randrange(n) else ""
        out.append(f'<div class="nav{active}"><span class="icon" data-ui="icon">{svg_icon(rng.choice(ICON_PATHS), size=19)}</span><span>{w}</span></div>')
    return "".join(out)


def make_dashboard(rng, W, H, theme):
    accent_idx = rng.randint(0, 3)
    sidebar = f'<aside class="side"><div class="brand"><div style="width:28px;height:28px;border-radius:8px;background:{theme[7]}"></div><span>Nimbus</span></div>{nav_items(rng, rng.randint(5,7))}<div style="flex:1"></div>{card_box(rng, txt(rng, "Pro plan · renews soon", size=13), pad=12)}</aside>'
    top = ('<header class="top">' + txt(rng, "Overview", tag="h2", size=20) +
           f'<div style="flex:1"></div>' + inp(rng, rng.choice([220, 280, 340]), "Search dashboard...") +
           iconbtn(rng) + iconbtn(rng) + '<div class="avatar"></div></header>')
    kpis = []
    for i in range(rng.randint(3, 4)):
        val = rng.choice(["$48.2k", "12,480", "3.4%", "892", "24.8k", "98.2%", "+18%"])
        name = rng.choice(["Revenue", "Active users", "Conversion", "Sessions", "Retention", "MRR"])
        inner = (f'<div class="row" style="justify-content:space-between;align-items:center">'
                 f'<span class="muted">{rng.choice(WORDS_TITLE[:3]) if False else name}</span>'
                 f'<span class="pill">+{rng.randint(2,24)}%</span></div>'
                 f'<div class="kpi">{val}</div><div class="bar"><i style="width:{rng.randint(35,92)}%"></i></div>')
        kpis.append(card_box(rng, inner, pad=rng.randint(16, 22)))
    top_row = '<div class="row">' + "".join(kpis) + "</div>"
    # chart card with svg bars/line
    n_bars = rng.randint(10, 18)
    bars = []
    bw = 100 / n_bars
    for i in range(n_bars):
        hgt = rng.randint(18, 92)
        bars.append(f'<rect x="{i*bw+0.8:.2f}%" y="{100-hgt}%" width="{bw*0.55:.2f}%" height="{hgt}%" rx="2" fill="{theme[7]}" opacity="{0.55+0.45*i/n_bars:.2f}"/>')
    chart_svg = (f'<svg viewBox="0 0 100 100" preserveAspectRatio="none" style="width:100%;height:190px">'
                 + "".join(bars) + '</svg>')
    chart_card = card_box(rng,
        f'<div class="row" style="justify-content:space-between;align-items:center">{txt(rng, "Weekly traffic", tag="h3", size=17)}{btn(rng, "Export", "ghost", small=True)}</div>{chart_svg}'
        f'<div class="row" style="justify-content:space-between"><span class="muted">Mon</span><span class="muted">Wed</span><span class="muted">Fri</span><span class="muted">Sun</span></div>',
        style="flex:1.7")
    # table/list card
    rows_html = []
    for i in range(rng.randint(3, 5)):
        rows_html.append(f'<div class="row" style="align-items:center;justify-content:space-between;padding:8px 0;border-bottom:1px solid {theme[6]}">'
                         f'<div class="row" style="align-items:center"><div class="thumb" style="width:30px;height:30px"></div><div><div style="font-size:14px;font-weight:650">{rng.choice(["Landing page", "Mobile app", "Checkout flow", "Onboarding", "Search"])} {i+1}</div><div class="muted" style="font-size:12px">{rng.choice(WORDS_TEXT[:4])}</div></div></div>'
                         f'<span class="pill">{rng.choice(["Live", "Draft", "Review"])}</span></div>')
    list_card = card_box(rng,
        f'<div class="row" style="justify-content:space-between;align-items:center">{txt(rng, "Recent projects", tag="h3", size=17)}<span class="pill">View all</span></div>{"".join(rows_html)}{btn(rng, "New Project", "pri", icon=True, small=True)}',
        style="flex:1")
    content = f'<main class="main">{top}<div class="content">{txt(rng, rng.choice(WORDS_TITLE), tag="h1", size=rng.randint(26,34))}{top_row}<div class="row" style="flex:1;min-height:0">{chart_card}{list_card}</div></div></main>'
    return sidebar + content


def make_music(rng, W, H, theme):
    sidebar = f'<aside class="side"><div class="brand"><div style="width:28px;height:28px;border-radius:50%;background:{theme[7]}"></div><span>Aurora</span></div>{nav_items(rng, rng.randint(5,7))}<div style="flex:1"></div>{txt(rng, "Liked songs", size=14)}<div class="bar"><i style="width:72%"></i></div></aside>'
    top = ('<header class="top">' + inp(rng, rng.randint(260, 420), "Search songs, artists...") +
           f'<div style="flex:1"></div>' + iconbtn(rng) + iconbtn(rng) + '<div class="avatar"></div></header>')
    hero = card_box(rng,
        f'<div class="row" style="align-items:center;gap:26px"><div class="thumb" style="width:{rng.randint(180,230)}px;height:{rng.randint(180,230)}px"></div>'
        f'<div class="col" style="gap:12px">{txt(rng, "Midnight Drive", tag="h1", size=rng.randint(34,48))}'
        f'{txt(rng, "Neon Waves · 24 tracks · 1h 42m", size=16)}'
        f'<div class="row">{btn(rng, "Play all", "pri", icon=True)}{btn(rng, "Shuffle", "ghost", icon=True)}{iconbtn(rng)}</div></div></div>',
        pad=26)
    # track list
    tracks = []
    for i in range(rng.randint(5, 7)):
        tracks.append(f'<div class="row" style="align-items:center;gap:14px;padding:8px 4px;border-bottom:1px solid {theme[6]}">'
                      f'<span class="muted" style="width:22px">{i+1}</span><div class="thumb" style="width:36px;height:36px"></div>'
                      f'<div style="flex:1;min-width:0"><div style="font-size:14px;font-weight:600">{rng.choice(["Neon Lights", "Afterglow", "Falling", "Echoes", "Solar", "Velvet Sky", "Horizon"])} {i+1}</div><div class="muted" style="font-size:12px">{rng.choice(["Neon Waves", "Kite", "Lumen", "Maya Sol"])}</div></div>'
                      f'<span class="muted">3:{rng.randint(10,59)}</span>{iconbtn(rng)}</div>')
    list_card = card_box(rng, f'<div class="row" style="justify-content:space-between;align-items:center">{txt(rng, "Tracks", tag="h3", size=18)}{btn(rng, "Shuffle", "soft", small=True)}</div>{"".join(tracks)}', style="flex:1")
    side_card = card_box(rng,
        f'<div class="row" style="justify-content:space-between;align-items:center">{txt(rng, "Up next", tag="h3", size=17)}<span class="pill">Queue</span></div>'
        f'<div class="thumb" style="width:100%;height:170px;margin:12px 0"></div>{txt(rng, "Neon Waves", size=16)}{txt(rng, "Kite · Afterglow", size=13)}'
        f'<div class="row" style="margin-top:12px">{btn(rng, "Follow", "pri", small=True)}{btn(rng, "Share", "ghost", small=True)}</div>',
        w=rng.randint(300, 370))
    player = card_box(rng,
        f'<div class="row" style="align-items:center;gap:18px;padding:2px 8px"><div class="thumb" style="width:58px;height:58px"></div>'
        f'<div style="flex:1;min-width:0"><div style="font-size:15px;font-weight:700">Midnight Drive</div><div class="muted" style="font-size:12px">Neon Waves</div><div class="bar" style="margin-top:8px"><i style="width:{rng.randint(25,80)}%"></i></div></div>'
        f'<div class="row" style="align-items:center">{iconbtn(rng)}{btn(rng, "Play", "pri", icon=True)}{iconbtn(rng)}</div></div>',
        pad=14)
    content = (f'<main class="main">{top}<div class="content">{hero}'
               f'<div class="row" style="flex:1;min-height:0">{list_card}{side_card}</div>{player}</div></main>')
    return sidebar + content


def make_ide(rng, W, H, theme):
    sidebar = f'<aside class="side"><div class="brand"><div style="width:28px;height:28px;border-radius:8px;background:{theme[7]}"></div><span>Codex</span></div>{nav_items(rng, rng.randint(5,7))}<div style="flex:1"></div>{btn(rng, "New Project", "pri", small=True)}</aside>'
    top = ('<header class="top">' + txt(rng, "foveawht-ui", tag="h2", size=19) + f'<div style="flex:1"></div>' + inp(rng, 260, "Search files...") + iconbtn(rng) + iconbtn(rng) + '<div class="avatar"></div></header>')
    tabs = "".join(f'<div class="row" style="align-items:center;gap:8px;padding:8px 14px;border-radius:10px;background:{theme[2] if i else theme[3]};font-size:13px">{svg_icon(ICON_PATHS[7], size=15)} {f}</div>' for i, f in enumerate(rng.sample(["model.py", "kernels.py", "train.py", "config.yaml", "README.md"], 3)))
    lines = []
    for i in range(rng.randint(10, 16)):
        indent = rng.randint(0, 5) * 18
        kw = rng.choice(["def ", "class ", "return ", "for ", "if ", "    ", "import ", "# "])
        code = kw + rng.choice(["forward(self, x):", "SpectralStem(nn.Module):", "tl.dot(h, x)", "router(x)", "top_k(scores, M)", "torch.zeros(", "self.head(x)", "y, cb, cr = rgb_to_ycocg(x)"])
        lines.append(f'<div class="mono" style="padding-left:{indent}px;font-size:13px;line-height:1.65;color:{rng.choice([theme[4], "#7dd3fc", "#fca5a5", "#86efac", theme[5]])}">{code}</div>')
    editor = card_box(rng, f'<div class="row" style="margin-bottom:12px">{tabs}</div>{"".join(lines)}', style="flex:1.6")
    term_lines = "".join(f'<div class="mono" style="font-size:13px;color:{theme[5] if i%2 else "#86efac"};line-height:1.6">{s}</div>' for i, s in enumerate([f"$ python train.py --epochs {rng.randint(8,30)}", f"epoch 1 loss {rng.uniform(.4,1.2):.3f}", "router pos-rate 0.061", "saved weights/best.pt", "$ python demo.py --image screen.png"]))
    term = card_box(rng, f'<div class="row" style="justify-content:space-between;align-items:center">{txt(rng, "Terminal", tag="h3", size=16)}<div class="row">{btn(rng, "Run", "pri", small=True)}{btn(rng, "Clear", "ghost", small=True)}</div></div>{term_lines}', style="flex:1")
    files = card_box(rng, f'{txt(rng, "Explorer", tag="h3", size=16)}' + "".join(f'<div class="row" style="align-items:center;gap:10px;padding:7px 4px;font-size:14px">{svg_icon(rng.choice(ICON_PATHS), size=16)}<span>{f}</span></div>' for f in ["foveawht_ui", "synth", "weights", "results", "demo.py"]), w=230)
    deploy_inner = (txt(rng, "Deploy", tag="h3", size=16) + inp(rng, 220, "Environment") +
                    '<div class="row" style="margin-top:10px">' +
                    btn(rng, "Deploy", "pri", small=True) + btn(rng, "Cancel", "ghost", small=True) + '</div>')
    deploy = card_box(rng, deploy_inner, pad=16)
    content = f'<div class="content"><div class="row" style="flex:1;min-height:0">{files}{editor}<div class="col" style="flex:1">{term}{deploy}</div></div></div>'
    return sidebar + top + content


def make_settings(rng, W, H, theme):
    sidebar = f'<aside class="side"><div class="brand"><div style="width:28px;height:28px;border-radius:8px;background:{theme[7]}"></div><span>Settings</span></div>{nav_items(rng, rng.randint(5,7))}</aside>'
    top = ('<header class="top">' + txt(rng, "Settings", tag="h2", size=20) + f'<div style="flex:1"></div>' + inp(rng, 280, "Find settings") + '<div class="avatar"></div></header>')
    cards = []
    for i in range(rng.randint(2, 3)):
        fields = []
        for _ in range(rng.randint(2, 3)):
            fields.append(f'<div class="row" style="justify-content:space-between;align-items:center;gap:20px"><div><div style="font-weight:650;font-size:15px">{rng.choice(["Display name", "Email address", "Workspace", "Password", "Notifications", "Theme"])}</div><div class="muted" style="font-size:12px">{rng.choice(WORDS_TEXT)}</div></div>{inp(rng, rng.randint(190,280), rng.choice(["alex@studio.co", "Alex Rivera", "Acme Workspace", "••••••••", "Dark"])) if rng.random()<0.65 else iconbtn(rng)}</div>')
        cards.append(card_box(rng, "".join(fields), pad=22))
    save = f'<div class="row">{btn(rng, "Save changes", "pri")}{btn(rng, "Cancel", "ghost")}</div>'
    content = f'<div class="main">{top}<div class="content">{txt(rng, "Workspace preferences", tag="h1", size=30)}{"".join(cards)}<div style="flex:1"></div>{save}</div></div>'
    return sidebar + content


def make_chat(rng, W, H, theme):
    sidebar = f'<aside class="side"><div class="brand"><div style="width:28px;height:28px;border-radius:8px;background:{theme[7]}"></div><span>Relay</span></div>{nav_items(rng, rng.randint(4,6))}<div style="flex:1"></div>{iconbtn(rng)}</aside>'
    top = ('<header class="top">' + txt(rng, "# product-design", tag="h2", size=19) + f'<div style="flex:1"></div>' + iconbtn(rng) + iconbtn(rng) + '<div class="avatar"></div></header>')
    msgs = []
    for i in range(rng.randint(4, 7)):
        mine = i % 2 == 1
        msgs.append(f'<div class="row" style="justify-content:{"flex-end" if mine else "flex-start"};gap:10px">'
                    f'{"<div class=avatar style=\"width:30px;height:30px\"></div>" if not mine else ""}'
                    f'<div class="col" style="gap:4px;max-width:62%;align-items:{"flex-end" if mine else "flex-start"}">'
                    f'<div style="font-size:12px;color:{theme[5]}">{rng.choice(["Maya", "Alex", "Sam", "Jordan"])} · 10:{rng.randint(10,59)}</div>'
                    f'<div class="card" style="padding:12px 15px;background:{theme[7]+"33" if mine else theme[2]};font-size:14px;line-height:1.45">{rng.choice(["The new router drops 90% of the background.", "Latency looks great on the 2K frame.", "Can we ship the delta cache today?", "I pushed the replay benchmark."])}</div></div></div>')
    composer = card_box(rng,
        f'<div class="row" style="align-items:center;gap:12px">{inp(rng, 620, "Type a message...")}{iconbtn(rng)}{btn(rng, "Send", "pri", icon=True)}</div>', pad=14)
    content = f'<div class="main">{top}<div class="content"><div class="col" style="flex:1;justify-content:flex-end;gap:14px">{"".join(msgs)}</div>{composer}</div></div>'
    return sidebar + content


def make_shop(rng, W, H, theme):
    top = ('<header class="top">' + txt(rng, "Market", tag="h2", size=24) + f'<div style="flex:1"></div>' + inp(rng, 380, "Search products...") + btn(rng, "Sell", "ghost") + btn(rng, "Cart", "pri", icon=True) + '<div class="avatar"></div></header>')
    hero = card_box(rng,
        f'<div class="row" style="align-items:center;gap:34px"><div class="col" style="flex:1;gap:14px">{txt(rng, "Autumn collection", tag="h1", size=rng.randint(38,54))}{txt(rng, "Curated objects for a calmer workspace. Free shipping this week.", size=17)}<div class="row">{btn(rng, "Shop now", "pri", icon=True)}{btn(rng, "Explore", "ghost")}</div></div><div class="thumb" style="width:{rng.randint(330,440)}px;height:{rng.randint(210,250)}px"></div></div>', pad=28)
    prods = []
    for i in range(rng.randint(3, 4)):
        inner = (f'<div class="thumb" style="width:100%;height:{rng.randint(120,160)}px"></div>'
                 f'<div style="margin-top:12px;font-weight:650;font-size:15px">{rng.choice(["Linen lamp", "Ceramic mug", "Oak desk tray", "Wool throw", "Glass carafe"])}</div>'
                 f'<div class="row" style="justify-content:space-between;align-items:center;margin-top:6px"><span class="muted">${rng.randint(18,120)}.00</span>{btn(rng, "Add to cart", "soft", small=True)}</div>')
        prods.append(card_box(rng, inner, pad=14))
    content = f'<div class="content">{hero}<div class="row">{"".join(prods)}</div><div class="row" style="align-items:center;justify-content:space-between"><span class="muted">Showing 1-{rng.randint(8,24)} of {rng.randint(30,180)} results</span><div class="row">{btn(rng, "Previous", "ghost", small=True)}{btn(rng, "Next", "pri", small=True)}</div></div></div>'
    return top + content


def make_landing(rng, W, H, theme):
    top = ('<header class="top">' + txt(rng, "Acme", tag="h2", size=23) + f'<div style="flex:1"></div>' + "".join(f'<span class="muted" style="font-size:14px;margin:0 8px">{w}</span>' for w in ["Product", "Solutions", "Pricing", "Docs"]) + btn(rng, "Sign in", "ghost", small=True) + btn(rng, "Get started", "pri", small=True) + '</header>')
    hero = card_box(rng,
        f'<div class="col" style="align-items:flex-start;gap:16px;max-width:65%">{txt(rng, "Build interfaces that understand themselves.", tag="h1", size=rng.randint(42,58))}{txt(rng, "A spectral vision backbone for native screens, agents and live interfaces.", size=18)}<div class="row">{btn(rng, "Get started", "pri", icon=True)}{btn(rng, "Learn more", "ghost")}</div></div>'
        f'<div class="row" style="gap:8px;margin-top:22px">{inp(rng, 260, "Enter email address")}<button data-ui="button" class="pri">Join waitlist</button></div>', pad=34)
    feats = []
    for i in range(3):
        feats.append(card_box(rng, f'<div class="iconbtn" data-ui="icon" style="margin-bottom:12px">{svg_icon(rng.choice(ICON_PATHS), size=22)}</div>{txt(rng, rng.choice(["Resolution bounded", "Zero-copy routing", "Live delta updates"]), tag="h3", size=17)}{txt(rng, rng.choice(WORDS_TEXT), size=14)}', pad=20))
    content = f'<div class="content">{hero}<div class="row">{"".join(feats)}</div></div>'
    return top + content


def make_modal(rng, W, H, theme):
    bg_app = make_dashboard(rng, W, H, theme)
    fields = "".join(f'<div class="col" style="gap:6px"><span class="muted" style="font-size:13px">{rng.choice(["Workspace name", "Email address", "Role", "Project name"])}</span>{inp(rng, 330, rng.choice(["Acme Studio", "alex@studio.co", "Editor", "New project"]))}</div>' for _ in range(rng.randint(2, 3)))
    modal = card_box(rng,
        f'{txt(rng, rng.choice(["Invite your team", "Create a project", "Share workspace"]), tag="h2", size=24)}{txt(rng, "They will get access to every shared project.", size=14)}<div class="col" style="gap:12px;margin-top:16px">{fields}</div>'
        f'<div class="row" style="justify-content:flex-end;margin-top:18px">{btn(rng, "Cancel", "ghost")}{btn(rng, rng.choice(["Invite", "Create", "Share"]), "pri")}</div>',
        style="width:480px;position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);background:" + theme[2] + ";box-shadow:0 30px 90px rgba(0,0,0,.55);z-index:5", w=480, pad=28)
    return (f'{bg_app}<div style="position:absolute;inset:0;background:rgba(0,0,0,0.55);z-index:4"></div>{modal}')


def make_page(rng, W, H):
    theme = rng.choice(THEMES)
    dark = theme[0].startswith("#0") or theme[0].startswith("#1")
    layout = rng.choice(["dashboard", "dashboard", "music", "music", "settings", "chat", "shop", "landing", "ide", "modal"])
    if layout == "dashboard":
        inner = make_dashboard(rng, W, H, theme)
    elif layout == "music":
        inner = make_music(rng, W, H, theme)
    elif layout == "settings":
        inner = make_settings(rng, W, H, theme)
    elif layout == "chat":
        inner = make_chat(rng, W, H, theme)
    elif layout == "shop":
        inner = make_shop(rng, W, H, theme)
    elif layout == "landing":
        inner = make_landing(rng, W, H, theme)
    elif layout == "ide":
        inner = make_ide(rng, W, H, theme)
    else:
        inner = make_modal(rng, W, H, theme)
    css = page_css(theme, rng)
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head>
<body><div style="position:absolute;inset:0;z-index:0;overflow:hidden">{blob_bg(rng, dark)}</div><div class="app" style="overflow:hidden;z-index:1;background:transparent">{inner}</div></body></html>"""
    return html, layout


EXTRACT_JS = """
() => {
  const W = innerWidth, H = innerHeight;
  const out = [];
  for (const el of document.querySelectorAll('[data-ui]')) {
    const r = el.getBoundingClientRect();
    const cs = getComputedStyle(el);
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity) < 0.12) continue;
    const x1 = Math.max(0, r.left), y1 = Math.max(0, r.top);
    const x2 = Math.min(W, r.right), y2 = Math.min(H, r.bottom);
    const w = x2 - x1, h = y2 - y1;
    if (w < 7 || h < 7) continue;
    const fullArea = Math.max(1, r.width * r.height);
    if ((w * h) < 0.55 * fullArea) continue;
    if (w * h < 120) continue;
    const type = el.dataset.ui;
    if (type === 'card' && w * h > 0.72 * W * H) continue;
    out.push({type, box: [x1, y1, x2, y2], click: [(x1+x2)/2, (y1+y2)/2]});
  }
  return out;
}
"""


def render_batch(args):
    """Worker: render a batch of (split, index, seed) tuples in one Chromium."""
    items, out_root, width, height, jpg_quality = args
    out_root = Path(out_root)
    records = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=os.environ.get("CHROME_PATH") or None,
                                     args=["--no-sandbox", "--disable-gpu", "--font-render-hinting=none"])
        page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
        for split, idx, seed in items:
            rng = random.Random(seed)
            html, layout = make_page(rng, width, height)
            page.set_content(html, wait_until="load")
            page.evaluate("() => document.fonts && document.fonts.ready")
            boxes = page.evaluate(EXTRACT_JS)
            w = int(page.evaluate("() => innerWidth"))
            h = int(page.evaluate("() => innerHeight"))
            # dedupe nearly identical boxes / clicks of same type
            ded = []
            for b in boxes:
                dup = False
                for d in ded:
                    if d["type"] == b["type"] and abs(d["box"][0]-b["box"][0]) < 2 and abs(d["box"][1]-b["box"][1]) < 2 and abs(d["box"][2]-b["box"][2]) < 2 and abs(d["box"][3]-b["box"][3]) < 2:
                        dup = True; break
                if not dup:
                    ded.append(b)
            data_dir = out_root / split
            (data_dir / "images").mkdir(parents=True, exist_ok=True)
            rel = f"images/{idx:06d}.jpg"
            page.screenshot(path=str(data_dir / rel), type="jpeg", quality=jpg_quality)
            records.append({"file": rel, "width": w, "height": h, "layout": layout,
                            "seed": seed,
                            "boxes": [{"type": b["type"],
                                       "box": [round(v, 1) for v in b["box"]],
                                       "click": [round(v, 1) for v in b["click"]]} for b in ded]})
        browser.close()
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--n-train", type=int, default=1600)
    ap.add_argument("--n-val", type=int, default=160)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--seed", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out)
    tasks = []
    for split, n, base in [("train", a.n_train, a.seed), ("val", a.n_val, a.seed + 500000)]:
        for i in range(n):
            tasks.append((split, i, base + i))
    # interleave splits? group contiguous chunks per worker for speed
    chunks = [tasks[i::a.workers] for i in range(a.workers)]
    payload = [(ch, str(out), a.width, a.height, a.quality) for ch in chunks]
    t0 = time.time()
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        all_records = pool.map(render_batch, payload)
    final = {"train": [], "val": []}
    # chunks correspond one-to-one with all_records (Pool.map preserves order)
    for ch, recs in zip(chunks, all_records):
        for (split, idx, seed), r in zip(ch, recs):
            assert r["seed"] == seed
            r["split"] = split
            final[split].append(r)
    for split, recs in final.items():
        recs.sort(key=lambda r: r["seed"])
        d = out / split
        with open(d / "labels.jsonl", "w") as f:
            for r in recs:
                r.pop("seed", None)
                f.write(json.dumps(r) + "\n")
        # stats
        n_boxes = [len(r["boxes"]) for r in recs]
        from collections import Counter
        c = Counter(b["type"] for r in recs for b in r["boxes"])
        print(f"{split}: {len(recs)} images, boxes/img min/mean/max = {min(n_boxes)}/{sum(n_boxes)/len(n_boxes):.1f}/{max(n_boxes)}, classes {dict(c)}")
    print(f"done in {time.time()-t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
