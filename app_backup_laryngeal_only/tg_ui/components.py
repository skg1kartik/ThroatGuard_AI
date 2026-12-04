"""Small, reusable HTML/SVG building blocks. All dynamic text is HTML-escaped."""
from __future__ import annotations

import base64
from html import escape as esc
from urllib.parse import quote
from typing import Iterable, Optional, Sequence

import streamlit as st

RESEARCH_NOTICE = ("Research use only. This result is not a clinical diagnosis and must not replace assessment by a "
                   "qualified healthcare professional.")

# 24x24 line icons (stroke = currentColor). Hand-drawn from basic primitives; no emoji anywhere in the UI.
_ICONS = {
    "home": '<path d="M3 11l9-8 9 8"/><path d="M5 10v10h5v-6h4v6h5V10"/>',
    "scan": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/><circle cx="12" cy="12" r="3"/>',
    "flask": '<path d="M9 3h6M10 3v6L5 19a1.5 1.5 0 0 0 1.3 2h11.4A1.5 1.5 0 0 0 19 19l-5-10V3"/><path d="M7.5 15h9"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8h.01"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "alert": '<path d="M12 3L2.5 20h19L12 3z"/><path d="M12 10v4.5M12 17.5h.01"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "shield": '<path d="M12 3l8 3v6c0 4.5-3.2 8-8 9-4.8-1-8-4.5-8-9V6l8-3z"/><path d="M9 12l2 2 4-4"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "eye": '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/>',
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="1.6"/><path d="M21 16l-5-5-8 9"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8l-5-5z"/><path d="M14 3v5h5"/>',
    "terminal": '<path d="M4 17l6-5-6-5M12 19h8"/>',
    "lock": '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
    "branch": '<circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="12" r="2"/><path d="M6 7v10M8 5h4a4 4 0 0 1 4 4v1"/>',
}


def icon(name: str, size: int = 18) -> str:
    """Icons are CSS masks (see icon_css) so they inherit `color` even though st.html strips inline <svg>."""
    if name not in _ICONS:
        name = "info"
    return f'<i class="tg-ic ic-{name}" style="width:{size}px;height:{size}px" aria-hidden="true"></i>'


def icon_css() -> str:
    rules = []
    for name, body in _ICONS.items():
        svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' "
               "stroke-linecap='round' stroke-linejoin='round'>" + body.replace('"', "'") + "</svg>")
        uri = "data:image/svg+xml," + quote(svg, safe="/:=' ")
        rules.append(f'.ic-{name}{{-webkit-mask:url("{uri}") center/contain no-repeat;mask:url("{uri}") center/contain no-repeat}}')
    return "".join(rules)


def svg_img(svg: str, alt: str, css_class: str = "", style: str = "") -> str:
    """Embed standalone SVG as a data-URI image (st.html would strip an inline <svg>)."""
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img class="{css_class}" style="{style}" src="{uri}" alt="{esc(alt)}">'


def html(markup: str) -> None:
    st.html(markup)


def pill(text: str, kind: str = "muted", ic: Optional[str] = None, title: Optional[str] = None) -> str:
    t = f' title="{esc(title)}"' if title else ""
    return f'<span class="tg-pill {kind}"{t}>{icon(ic, 13) if ic else ""}{esc(text)}</span>'


STATE_KIND = {  # status text -> pill colour
    "Ready for inference": "ok", "Implemented": "ok", "Present": "ok", "Configured": "info", "Available locally": "ok",
    "Evaluation available": "ok", "Checkpoint found": "info", "Checkpoint missing": "warn", "Not downloaded": "warn",
    "Evaluation pending": "warn", "Not implemented": "err", "Needs trained artifacts": "warn", "Not configured": "muted",
}


def state_pill(text: str, ic: Optional[str] = None) -> str:
    return pill(text, STATE_KIND.get(text, "muted"), ic)


def callout(kind: str, title: str, body: str = "", ic: Optional[str] = None, raw_body: bool = False) -> str:
    ic = ic or {"warn": "alert", "err": "alert", "info": "info", "ok": "check"}.get(kind, "info")
    b = body if raw_body else esc(body)
    return f'<div class="tg-callout {kind}" role="note">{icon(ic, 18)}<div><b>{esc(title)}</b>{(" " + b) if b else ""}</div></div>'


def disclaimer() -> str:
    return f'<div class="tg-disclaimer" role="note">{icon("shield", 18)}<div>{esc(RESEARCH_NOTICE)}</div></div>'


def section_head(title: str, desc: str = "", extra: str = "") -> str:
    d = f'<p class="tg-sub">{esc(desc)}</p>' if desc else ""
    return f'<div class="tg-section"><div class="tg-split"><div><h2 class="tg-h">{esc(title)}</h2>{d}</div>{extra}</div></div>'


def panel_head(title: str, desc: str = "") -> str:
    d = f'<p class="tg-sub">{esc(desc)}</p>' if desc else ""
    return f'<div><h3 class="tg-h" style="font-size:1.12rem">{esc(title)}</h3>{d}</div>'


def page_header(title: str, subtitle: str) -> None:
    html(f'<div style="padding:2.4rem 0 .4rem"><h1 style="font-size:clamp(1.9rem,3.6vw,2.7rem);letter-spacing:-.035em;line-height:1.08;margin:0 0 .7rem;font-weight:680">{esc(title)}</h1>'
         f'<p class="tg-sub" style="font-size:1.02rem;max-width:68ch;color:var(--text-2)">{esc(subtitle)}</p></div>')


def kv(items: Sequence[tuple]) -> str:
    """Definition grid. Items are (label, value) or (label, value, is_raw_html)."""
    cells = []
    for item in items:
        label, value = item[0], item[1]
        raw = bool(item[2]) if len(item) > 2 else False
        cells.append(f"<div><dt>{esc(str(label))}</dt><dd>{value if raw else esc(str(value))}</dd></div>")
    return f'<dl class="tg-kv" style="margin:0">{"".join(cells)}</dl>'


def stat(label: str, value: str, note: str = "") -> str:
    n = f'<div class="n">{esc(note)}</div>' if note else ""
    return f'<div class="tg-stat"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>{n}</div>'


def bar(fraction: float, kind: str = "", threshold: Optional[float] = None) -> str:
    f = max(0.0, min(1.0, float(fraction)))
    thr = f'<span class="thr" style="left:{max(0.0, min(1.0, threshold)) * 100:.1f}%"></span>' if threshold is not None else ""
    return (f'<div class="tg-bar {kind}" role="img" aria-label="{f:.1%}"><i style="width:{f * 100:.1f}%"></i>{thr}</div>')


def empty_state(title: str, body: str, ic: str = "info", extra: str = "") -> str:
    return f'<div class="tg-empty"><div class="ic">{icon(ic, 22)}</div><h3>{esc(title)}</h3><p>{esc(body)}</p>{extra}</div>'


def code_block(text: str) -> str:
    return f'<pre class="tg-pre"><code>{esc(text)}</code></pre>'


def pct(x: Optional[float], digits: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{digits}f}%"


# ---------------------------------------------------------------- brand + status
def brand_mark(size: int = 32) -> str:
    """Five nodes (the five backbones) converging on one fused node, inside a rounded tile."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 32 32" fill="none">'
            '<defs><linearGradient id="tgm" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2DD4BF"/><stop offset="1" stop-color="#9A9BFA"/></linearGradient></defs>'
            '<rect x=".75" y=".75" width="30.5" height="30.5" rx="9" fill="#0C1527" stroke="url(#tgm)" stroke-width="1.5"/>'
            '<path d="M16 7L24.56 13.22 21.29 23.28 10.71 23.28 7.44 13.22Z" stroke="#9A9BFA" stroke-opacity=".5" stroke-width=".9"/>'
            '<g stroke="#2DD4BF" stroke-opacity=".85" stroke-width="1"><path d="M16 16L16 7M16 16L24.56 13.22M16 16L21.29 23.28M16 16L10.71 23.28M16 16L7.44 13.22"/></g>'
            '<g fill="#9A9BFA"><circle cx="16" cy="7" r="1.9"/><circle cx="24.56" cy="13.22" r="1.9"/><circle cx="21.29" cy="23.28" r="1.9"/><circle cx="10.71" cy="23.28" r="1.9"/><circle cx="7.44" cy="13.22" r="1.9"/></g>'
            '<circle cx="16" cy="16" r="3.4" fill="#2DD4BF"/></svg>')
    return svg_img(svg, "ThroatGuard AI logo", style=f"width:{size}px;height:{size}px;display:block")


def brand() -> str:
    return f'<div class="tg-brand">{brand_mark(32)}<span class="tg-brand-name">ThroatGuard<b> AI</b></span></div>'


def status_pill(level: str, label: str, detail: str) -> str:
    return (f'<div class="tg-status tg-status-{esc(level)}" title="{esc(detail)}" role="status" aria-label="System status: {esc(label)}">'
            f'<i></i><span class="lbl">{esc(label)}</span></div>')


def hero_schematic() -> str:
    """Static architecture schematic (CSS/SVG). It illustrates the framework design and does NOT depict any model output."""
    nodes = [("EfficientNetV2-S", 48, "#2DD4BF"), ("ConvNeXt-T", 114, "#2DD4BF"), ("Swin-T", 180, "#9A9BFA"),
             ("ViT-B/16", 246, "#9A9BFA"), ("BEiT", 312, "#9A9BFA")]
    left, right, boxes = [], [], []
    for label, y, col in nodes:
        left.append(f'<path d="M134 180C174 180 174 {y} 214 {y}" fill="none" stroke="#2DD4BF" stroke-opacity=".42" stroke-width="1.4"/>')
        right.append(f'<path d="M338 {y}C392 {y} 396 180 426 180" fill="none" stroke="#9A9BFA" stroke-opacity=".42" stroke-width="1.4"/>')
        boxes.append(f'<rect x="214" y="{y - 17}" width="124" height="34" rx="9" fill="#111A2E" stroke="#2A3A5C"/>'
                     f'<circle cx="230" cy="{y}" r="3.2" fill="{col}"/>'
                     f'<text x="242" y="{y + 4}" font-size="11.5" font-weight="550" fill="#E7EDF8">{label}</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 372" font-family="Inter,Segoe UI,Arial,sans-serif">
<defs>
<pattern id="tgGrid" width="24" height="24" patternUnits="userSpaceOnUse"><path d="M24 0H0V24" fill="none" stroke="#fff" stroke-opacity=".035"/></pattern>
<radialGradient id="tgHeat" cx=".5" cy=".5" r=".5"><stop offset="0" stop-color="#2DD4BF" stop-opacity=".95"/><stop offset=".55" stop-color="#9A9BFA" stop-opacity=".55"/><stop offset="1" stop-color="#9A9BFA" stop-opacity="0"/></radialGradient>
</defs>
<rect width="640" height="372" rx="14" fill="url(#tgGrid)"/>
<rect x="22" y="124" width="112" height="112" rx="14" fill="#0F1A30" stroke="#2A3A5C"/>
<path d="M44 190c4-26 26-40 44-34s24 26 14 42-34 22-50 10c-6-4-9-10-8-18z" fill="none" stroke="#2DD4BF" stroke-opacity=".6" stroke-width="1.3"/>
<path d="M56 186c3-14 17-22 28-18s15 16 8 26-22 13-31 6c-4-3-6-8-5-14z" fill="none" stroke="#2DD4BF" stroke-opacity=".38" stroke-width="1.2"/>
<path d="M68 184c2-7 9-10 14-8s7 8 3 12-12 6-16 2c-2-2-2-4-1-6z" fill="#9A9BFA" fill-opacity=".28" stroke="#9A9BFA" stroke-opacity=".6"/>
<text x="78" y="262" font-size="12" fill="#8C9CB8" text-anchor="middle">Input image</text>
{''.join(left)}{''.join(right)}{''.join(boxes)}
<circle cx="452" cy="180" r="26" fill="#111A2E" stroke="#9A9BFA" stroke-width="1.4"/>
<text x="452" y="189" font-size="24" fill="#9A9BFA" text-anchor="middle" font-weight="500">&#931;</text>
<text x="452" y="228" font-size="11" fill="#8C9CB8" text-anchor="middle">Calibrated fusion</text>
<path d="M478 180H500" stroke="#2DD4BF" stroke-opacity=".7" stroke-width="1.4"/><path d="M500 175l7 5-7 5z" fill="#2DD4BF" fill-opacity=".85"/>
<rect x="510" y="136" width="118" height="88" rx="12" fill="#0F1A30" stroke="#2DD4BF" stroke-opacity=".4"/>
<circle cx="540" cy="180" r="19" fill="url(#tgHeat)"/>
<g font-size="10.5" fill="#B4C0D6"><text x="566" y="168">Class</text><text x="566" y="184">Uncertainty</text><text x="566" y="200">Heatmap</text></g>
<g font-size="10.5" fill="#8C9CB8"><circle cx="26" cy="350" r="3.2" fill="#2DD4BF"/><text x="35" y="354">CNN</text><circle cx="78" cy="350" r="3.2" fill="#9A9BFA"/><text x="87" y="354">Transformer</text></g>
</svg>'''
    img = svg_img(svg, "Schematic: an image feeds five backbone models whose calibrated outputs are fused into a research output")
    return (f'<figure class="tg-schematic" style="margin:0">{img}'
            '<figcaption>Architecture schematic. It illustrates the framework design only and does not depict a model result.</figcaption></figure>')
