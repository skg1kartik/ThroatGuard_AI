"""Design tokens and global CSS for the ThroatGuard AI dashboard (dark midnight theme, teal + violet accents)."""
from __future__ import annotations

import streamlit as st

CSS = r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;450;500;600;700&display=swap');

:root{
  --bg:#070B14; --surface:#0C1322; --surface-2:#111A2E; --surface-3:#16213A;
  --line:#1C2840; --line-strong:#2A3A5C;
  --text:#E7EDF8; --text-2:#B4C0D6; --muted:#8C9CB8;
  --teal:#2DD4BF; --teal-ink:#04130F; --teal-soft:rgba(45,212,191,.12); --teal-line:rgba(45,212,191,.38);
  --violet:#9A9BFA; --violet-soft:rgba(154,155,250,.13); --violet-line:rgba(154,155,250,.38);
  --green:#46DC9C; --green-soft:rgba(70,220,156,.12);
  --amber:#F4B84A; --amber-soft:rgba(244,184,74,.12); --amber-line:rgba(244,184,74,.38);
  --red:#F4736C; --red-soft:rgba(244,115,108,.12); --red-line:rgba(244,115,108,.38);
  --r-sm:8px; --r-md:12px; --r-lg:18px;
  --font:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI Variable','Segoe UI',Roboto,'Helvetica Neue',Arial,sans-serif;
}

/* ---------- base ---------- */
html,body,.stApp{font-family:var(--font)}
.stApp{
  background:
    radial-gradient(1100px 520px at 12% -8%, rgba(45,212,191,.075), transparent 62%),
    radial-gradient(900px 480px at 100% 0%, rgba(154,155,250,.07), transparent 58%),
    var(--bg);
  color:var(--text);
}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], footer,
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"]{display:none !important}
[data-testid="stMainBlockContainer"], .block-container{max-width:1240px;padding:0 1.5rem 4.5rem !important}
h1,h2,h3,h4{font-family:var(--font) !important;color:var(--text);letter-spacing:-.022em;font-weight:650}
p,li{line-height:1.65}
a{color:var(--teal)}
::selection{background:rgba(45,212,191,.28)}
*:focus-visible{outline:2px solid var(--teal) !important;outline-offset:2px;border-radius:6px}
[data-testid="stMarkdownContainer"] p{color:var(--text-2)}
.stCaption, [data-testid="stCaptionContainer"]{color:var(--muted) !important}
html{scroll-behavior:smooth}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto} *{transition:none !important;animation:none !important}}

/* ---------- header ---------- */
.st-key-tg_header{position:sticky;top:0;z-index:990;margin:0 -1.5rem 0;width:calc(100% + 3rem);max-width:none;padding:.7rem 1.5rem;
  background:rgba(7,11,20,.84);backdrop-filter:blur(16px);-webkit-backdrop-filter:blur(16px);border-bottom:1px solid var(--line)}
.st-key-tg_header [data-testid="stHorizontalBlock"]{flex-wrap:nowrap !important;align-items:center;gap:.5rem}
.st-key-tg_header [data-testid="stColumn"]{min-width:0 !important}
.tg-brand{display:flex;align-items:center;gap:.6rem;text-decoration:none;color:var(--text) !important;white-space:nowrap}
.tg-brand-name{font-weight:650;letter-spacing:-.02em;font-size:1.02rem;color:var(--text)}
.tg-brand-name b{color:var(--teal);font-weight:650}
.st-key-tg_nav_desktop{justify-content:center}
.st-key-tg_nav_desktop a, .st-key-tg_nav_mobile a{border-radius:9px;color:var(--muted) !important;text-decoration:none;padding:.42rem .8rem;transition:background .15s,color .15s}
.st-key-tg_nav_desktop a:hover, .st-key-tg_nav_mobile a:hover{background:var(--surface-2);color:var(--text) !important}
.st-key-tg_nav_desktop a p, .st-key-tg_nav_mobile a p{color:inherit !important;font-size:.9rem;font-weight:500}
.st-key-tg_nav_desktop a[aria-current="page"], .st-key-tg_nav_mobile a[aria-current="page"]{background:var(--teal-soft);color:var(--teal) !important;box-shadow:inset 0 0 0 1px var(--teal-line)}
.st-key-tg_hdr_right{justify-content:flex-end;align-items:center;flex-wrap:nowrap !important}
.st-key-tg_nav_mobile{display:none}
.tg-status{display:inline-flex;align-items:center;gap:.5rem;padding:.38rem .75rem;border-radius:999px;font-size:.78rem;font-weight:550;
  border:1px solid var(--line-strong);background:var(--surface);color:var(--text-2);white-space:nowrap;cursor:help}
.tg-status i{width:7px;height:7px;border-radius:50%;background:var(--muted);display:inline-block}
.tg-status-ready{border-color:rgba(70,220,156,.4);color:#9DF0C9}.tg-status-ready i{background:var(--green);box-shadow:0 0 0 3px rgba(70,220,156,.18)}
.tg-status-partial{border-color:var(--amber-line);color:#F8D58E}.tg-status-partial i{background:var(--amber);box-shadow:0 0 0 3px rgba(244,184,74,.16)}
.tg-status-not_ready{border-color:var(--red-line);color:#F9B4AF}.tg-status-not_ready i{background:var(--red);box-shadow:0 0 0 3px rgba(244,115,108,.16)}
@media (max-width:980px){
  .st-key-tg_header [data-testid="stColumn"]:last-child{flex:0 0 auto !important;width:auto !important}
  .st-key-tg_header [data-testid="stColumn"]:first-child{flex:1 1 auto !important;width:auto !important}
  .st-key-tg_header [data-testid="stColumn"]:nth-child(2){display:none}
  .st-key-tg_nav_mobile button{white-space:nowrap;min-width:max-content;padding:.35rem .7rem}
  .st-key-tg_nav_mobile button p{white-space:nowrap}
  .st-key-tg_nav_desktop{display:none !important}
  .st-key-tg_nav_mobile{display:block}
  .tg-status span.lbl{display:none}.tg-status{padding:.5rem}
}

/* ---------- buttons, page links ---------- */
.stButton>button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"]{border-radius:10px;font-weight:600;min-height:2.6rem;transition:background .15s,border-color .15s,transform .05s}
[data-testid="stBaseButton-secondary"]{background:var(--surface-2);border:1px solid var(--line-strong);color:var(--text)}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--teal-line);background:var(--surface-3);color:var(--text)}
[data-testid="stBaseButton-primary"]{background:var(--teal);border:1px solid var(--teal);color:var(--teal-ink)}
[data-testid="stBaseButton-primary"]:hover{background:#5BE3D1;border-color:#5BE3D1;color:var(--teal-ink)}
[data-testid="stBaseButton-primary"]:disabled,[data-testid="stBaseButton-secondary"]:disabled{opacity:1;cursor:not-allowed;background:var(--surface-2);border:1px solid var(--line);color:var(--muted)}
[data-testid="stBaseButton-primary"]:disabled p,[data-testid="stBaseButton-secondary"]:disabled p{color:var(--muted) !important}
[data-testid="stBaseButton-primary"] p{color:var(--teal-ink) !important;font-weight:650}
[data-testid="stBaseButton-secondary"] p{color:inherit !important}
.st-key-tg_hero_cta a[data-testid="stPageLink-NavLink"]{background:var(--surface-2);border:1px solid var(--line-strong);padding:.62rem 1.1rem;border-radius:11px;text-decoration:none}
.st-key-tg_hero_cta a[data-testid="stPageLink-NavLink"]:hover{border-color:var(--teal-line);background:var(--surface-3)}
.st-key-tg_hero_cta a[data-testid="stPageLink-NavLink"] p{color:var(--text) !important;font-weight:600}
.tg-btn{display:inline-flex;align-items:center;gap:.55rem;padding:.64rem 1.15rem;border-radius:11px;font-weight:650;font-size:.95rem;text-decoration:none !important;transition:background .15s,transform .05s}
.tg-btn-primary{background:var(--teal);color:var(--teal-ink) !important}
.tg-btn-primary:hover{background:#5BE3D1}
.tg-btn:active{transform:translateY(1px)}

/* ---------- inputs ---------- */
[data-testid="stFileUploaderDropzone"]{background:var(--surface);border:1.5px dashed var(--line-strong);border-radius:var(--r-md);padding:1.1rem;transition:border-color .15s,background .15s}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--teal-line);background:var(--surface-2)}
[data-testid="stFileUploaderDropzone"] small{color:var(--muted)}
[data-testid="stFileUploaderFile"]{background:transparent}
[data-testid="stSegmentedControl"] button{border-radius:9px !important}
[data-testid="stSegmentedControl"] [role="group"], [data-testid="stSegmentedControl"]>div>div{flex-wrap:wrap !important;gap:.25rem}
[data-testid="stSegmentedControl"] [kind="segmented_controlActive"], [data-testid="stSegmentedControl"] button[aria-checked="true"], [data-testid="stSegmentedControl"] button[aria-pressed="true"]{background:var(--teal-soft) !important;border-color:var(--teal-line) !important;color:var(--teal) !important}
[data-testid="stSlider"] label p, [data-testid="stToggle"] label p, [data-testid="stSegmentedControl"] label p, [data-testid="stSelectbox"] label p, [data-testid="stRadio"] label p{color:var(--text-2);font-weight:500}
[data-testid="stTabs"] button[role="tab"]{font-weight:550;color:var(--muted)}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--teal)}
[data-testid="stExpander"]{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-md)}
[data-testid="stExpander"] summary:hover{color:var(--teal)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:var(--r-md);overflow:hidden}
[data-testid="stAlert"]{border-radius:var(--r-md)}
[data-testid="stImage"] img{border-radius:var(--r-md);border:1px solid var(--line)}
[data-testid="stStatus"], [data-testid="stStatusWidget"]{border-radius:var(--r-md)}
[data-testid="stPopoverBody"]{background:var(--surface);border:1px solid var(--line-strong);border-radius:var(--r-md)}

/* ---------- layout primitives ---------- */
.tg-panel{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);padding:1.25rem 1.35rem}
.tg-panel.flat{background:transparent}
.tg-panel.accent{background:linear-gradient(180deg,rgba(45,212,191,.055),rgba(45,212,191,0) 60%),var(--surface);border-color:var(--teal-line)}
.tg-panel.warn{background:var(--amber-soft);border-color:var(--amber-line)}
.tg-panel.err{background:var(--red-soft);border-color:var(--red-line)}
.st-key-tg_workspace{background:var(--surface);border:1px solid var(--line);border-radius:22px;padding:1.5rem 1.6rem 1.6rem;box-shadow:0 24px 60px -30px rgba(0,0,0,.65), inset 0 1px 0 rgba(255,255,255,.03)}
.tg-h{font-size:1.28rem;font-weight:650;letter-spacing:-.022em;color:var(--text);margin:0}
.tg-sub{color:var(--muted);font-size:.92rem;margin:.3rem 0 0;max-width:62ch}
.tg-section{margin:3rem 0 1.1rem}
.tg-section .tg-h{font-size:1.45rem}
.tg-label{color:var(--text);font-weight:600;font-size:.88rem;margin-bottom:.4rem}
.tg-note{color:var(--muted);font-size:.82rem;line-height:1.55}
.tg-mt{margin-top:1rem}
.tg-row{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap}
.tg-split{display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;flex-wrap:wrap}
.tg-grid{display:grid;gap:.9rem}
.tg-grid.c2{grid-template-columns:repeat(2,minmax(0,1fr))}.tg-grid.c3{grid-template-columns:repeat(3,minmax(0,1fr))}.tg-grid.c4{grid-template-columns:repeat(4,minmax(0,1fr))}
@media (max-width:900px){.tg-grid.c3,.tg-grid.c4{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:600px){.tg-grid.c2,.tg-grid.c3,.tg-grid.c4{grid-template-columns:minmax(0,1fr)}}
.tg-ic{display:inline-block;vertical-align:-.18em;flex:none;background:currentColor}

/* ---------- hero ---------- */
.tg-hero{display:grid;grid-template-columns:minmax(0,1.02fr) minmax(0,1fr);gap:2.5rem;align-items:center;padding:2.8rem 0 1.6rem}
.tg-hero h1{font-size:clamp(2.2rem,4.6vw,3.55rem);line-height:1.04;letter-spacing:-.04em;font-weight:680;margin:0 0 1.1rem;color:var(--text)}
.tg-hero p.lead{font-size:1.08rem;color:var(--text-2);max-width:52ch;margin:0 0 1.5rem;line-height:1.62}
.tg-hero-badge{display:inline-flex;align-items:center;gap:.5rem;font-size:.8rem;font-weight:550;color:var(--text-2);border:1px solid var(--line-strong);background:var(--surface);padding:.3rem .7rem;border-radius:999px;margin-bottom:1.3rem}
.tg-facts{display:flex;gap:1.6rem;flex-wrap:wrap;margin-top:1.6rem;color:var(--muted);font-size:.86rem}
.tg-facts b{color:var(--text);font-weight:600}
.tg-facts span{display:inline-flex;align-items:center;gap:.45rem}
.tg-schematic{background:linear-gradient(180deg,rgba(17,26,46,.8),rgba(12,19,34,.8));border:1px solid var(--line);border-radius:var(--r-lg);padding:.5rem .5rem .2rem}
.tg-schematic img{width:100%;height:auto;display:block}
.tg-schematic figcaption{color:var(--muted);font-size:.76rem;padding:.2rem .9rem .7rem}
@media (max-width:900px){.tg-hero{grid-template-columns:minmax(0,1fr);gap:1.5rem;padding-top:1.8rem}}

/* ---------- pills, callouts ---------- */
.tg-pill{display:inline-flex;align-items:center;gap:.38rem;padding:.2rem .6rem;border-radius:999px;font-size:.76rem;font-weight:600;border:1px solid var(--line-strong);color:var(--text-2);background:var(--surface-2);white-space:nowrap}
.tg-pill.ok{color:#9DF0C9;border-color:rgba(70,220,156,.4);background:var(--green-soft)}
.tg-pill.warn{color:#F8D58E;border-color:var(--amber-line);background:var(--amber-soft)}
.tg-pill.err{color:#F9B4AF;border-color:var(--red-line);background:var(--red-soft)}
.tg-pill.info{color:var(--teal);border-color:var(--teal-line);background:var(--teal-soft)}
.tg-pill.violet{color:#C9CAFD;border-color:var(--violet-line);background:var(--violet-soft)}
.tg-pill.muted{color:var(--muted)}
.tg-callout{display:flex;gap:.8rem;align-items:flex-start;border-radius:var(--r-md);padding:.85rem 1rem;border:1px solid var(--line-strong);background:var(--surface-2);font-size:.9rem;line-height:1.55;color:var(--text-2)}
.tg-callout b{color:var(--text);font-weight:620}
.tg-callout .tg-ic{margin-top:.12rem}
.tg-callout.warn{background:var(--amber-soft);border-color:var(--amber-line)}.tg-callout.warn .tg-ic{color:var(--amber)}
.tg-callout.err{background:var(--red-soft);border-color:var(--red-line)}.tg-callout.err .tg-ic{color:var(--red)}
.tg-callout.info{background:var(--teal-soft);border-color:var(--teal-line)}.tg-callout.info .tg-ic{color:var(--teal)}
.tg-callout.ok{background:var(--green-soft);border-color:rgba(70,220,156,.4)}.tg-callout.ok .tg-ic{color:var(--green)}
.tg-callout code, .tg-note code, .tg-code{font-family:ui-monospace,'Cascadia Mono','SF Mono',Consolas,monospace;font-size:.82em;background:rgba(255,255,255,.06);padding:.08rem .35rem;border-radius:5px;color:var(--text)}
pre.tg-pre{font-family:ui-monospace,'Cascadia Mono','SF Mono',Consolas,monospace;font-size:.82rem;line-height:1.6;background:#060A12;border:1px solid var(--line);border-radius:var(--r-md);padding:.85rem 1rem;overflow-x:auto;color:#CFE0F5;margin:.6rem 0 0;white-space:pre}

/* ---------- key/value + stats + bars ---------- */
.tg-kv{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1rem 1.4rem}
.tg-kv div{min-width:0}
.tg-kv dt{color:var(--muted);font-size:.78rem;font-weight:500;margin:0 0 .15rem}
.tg-kv dd{color:var(--text);font-size:.95rem;font-weight:550;margin:0;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
.tg-stat{background:var(--surface-2);border:1px solid var(--line);border-radius:var(--r-md);padding:.85rem 1rem}
.tg-stat .l{color:var(--muted);font-size:.78rem;font-weight:500}
.tg-stat .v{color:var(--text);font-size:1.5rem;font-weight:650;letter-spacing:-.03em;font-variant-numeric:tabular-nums;margin-top:.15rem}
.tg-stat .n{color:var(--muted);font-size:.76rem;margin-top:.1rem}
.tg-bar{height:7px;border-radius:999px;background:var(--surface-3);overflow:hidden;position:relative}
.tg-bar>i{display:block;height:100%;border-radius:999px;background:linear-gradient(90deg,var(--teal),#6EE7D5)}
.tg-bar.violet>i{background:linear-gradient(90deg,#7F80F0,var(--violet))}
.tg-bar.dim>i{background:var(--line-strong)}
.tg-bar .thr{position:absolute;top:-2px;bottom:-2px;width:2px;background:var(--amber)}

/* ---------- result: primary ---------- */
.tg-result-head{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:2rem}
@media (max-width:900px){.tg-result-head{grid-template-columns:minmax(0,1fr)}}
.tg-pred{font-size:clamp(1.8rem,3.4vw,2.5rem);font-weight:680;letter-spacing:-.035em;line-height:1.1;margin:.3rem 0 .2rem;overflow-wrap:anywhere}
.tg-conf{font-size:.95rem;color:var(--text-2);font-variant-numeric:tabular-nums}
.tg-prob-row{display:grid;grid-template-columns:minmax(80px,.8fr) minmax(0,2fr) 52px;gap:.7rem;align-items:center;padding:.28rem 0;font-size:.88rem;color:var(--text-2)}
.tg-prob-row .p{text-align:right;font-variant-numeric:tabular-nums;color:var(--text)}
.tg-prob-row.top{color:var(--text);font-weight:600}

/* ---------- result: model comparison table ---------- */
.tg-mtable{width:100%;border-collapse:separate;border-spacing:0;font-size:.88rem}
.tg-mtable th{color:var(--muted);font-weight:500;text-align:left;padding:.5rem .7rem;border-bottom:1px solid var(--line);font-size:.78rem;white-space:nowrap}
.tg-mtable td{padding:.7rem .7rem;border-bottom:1px solid var(--line);color:var(--text-2);vertical-align:middle}
.tg-mtable tr:last-child td{border-bottom:0}
.tg-mtable td.n{font-variant-numeric:tabular-nums;color:var(--text);white-space:nowrap}
.tg-mtable tr.ens td{background:var(--teal-soft);color:var(--text)}
.tg-mtable tr.ens td:first-child{border-top-left-radius:10px;border-bottom-left-radius:10px}
.tg-mtable tr.ens td:last-child{border-top-right-radius:10px;border-bottom-right-radius:10px}
.tg-mtable .mname{color:var(--text);font-weight:600}
.tg-scroll{overflow-x:auto;max-width:100%}
.tg-cell-bar{display:flex;align-items:center;gap:.6rem;min-width:130px}
.tg-cell-bar .tg-bar{flex:1}

/* ---------- pipeline flow ---------- */
.tg-flow{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:.55rem;position:relative}
.tg-stage{position:relative;background:var(--surface);border:1px solid var(--line);border-radius:var(--r-md);padding:.85rem .8rem .9rem}
.tg-stage:not(:last-child):after{content:"";position:absolute;right:-.56rem;top:1.65rem;width:.56rem;height:1px;background:var(--line-strong)}
.tg-stage .nm{font-weight:620;font-size:.88rem;color:var(--text);line-height:1.25;margin:.55rem 0 .35rem}
.tg-stage .ds{font-size:.76rem;color:var(--muted);line-height:1.5}
.tg-stage .tg-pill{white-space:normal}
.tg-stage .st{display:flex;flex-direction:column;gap:.3rem;margin-top:.7rem;align-items:flex-start}
.tg-stage.done{border-color:rgba(45,212,191,.28)}
.tg-stage .num{width:24px;height:24px;border-radius:7px;display:grid;place-items:center;font-size:.76rem;font-weight:650;background:var(--teal-soft);color:var(--teal);border:1px solid var(--teal-line)}
.tg-stage.missing .num{background:var(--red-soft);color:var(--red);border-color:var(--red-line)}
@media (max-width:1100px){.tg-flow{grid-template-columns:repeat(4,minmax(0,1fr))}.tg-stage:after{display:none !important}}
@media (max-width:640px){.tg-flow{grid-template-columns:repeat(2,minmax(0,1fr))}}

/* ---------- model rows ---------- */
.tg-model{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1.2fr) minmax(0,1fr);gap:1.4rem;padding:1.15rem 0;border-bottom:1px solid var(--line)}
.tg-model:last-child{border-bottom:0}
.tg-model .nm{font-size:1.08rem;font-weight:650;letter-spacing:-.02em;color:var(--text)}
.tg-model .fam{color:var(--violet);font-size:.82rem;font-weight:550;margin:.1rem 0 .4rem}
.tg-model .rl{color:var(--text-2);font-size:.88rem;line-height:1.55}
.tg-spec{display:grid;grid-template-columns:auto 1fr;gap:.35rem .9rem;font-size:.84rem;align-content:start}
.tg-spec dt{color:var(--muted);margin:0}.tg-spec dd{margin:0;color:var(--text);overflow-wrap:anywhere}
@media (max-width:900px){.tg-model{grid-template-columns:minmax(0,1fr);gap:.8rem}}

/* ---------- dataset cards, steps ---------- */
.tg-ds{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);padding:1.2rem 1.3rem}
.tg-ds h3{font-size:1.08rem;margin:0 0 .15rem}
.tg-ladder{display:grid;gap:.5rem;margin-top:.9rem}
.tg-ladder .rw{display:flex;align-items:center;justify-content:space-between;gap:.8rem;font-size:.86rem;color:var(--text-2);padding:.42rem .65rem;border-radius:9px;background:var(--surface-2)}
.tg-ladder .rw .v{color:var(--text);font-variant-numeric:tabular-nums;text-align:right}
.tg-steps{counter-reset:s;display:grid;gap:.7rem}
.tg-step{display:grid;grid-template-columns:30px minmax(0,1fr) auto;gap:.9rem;align-items:start;padding:.85rem 1rem;border:1px solid var(--line);border-radius:var(--r-md);background:var(--surface)}
.tg-step:before{counter-increment:s;content:counter(s);width:28px;height:28px;border-radius:8px;display:grid;place-items:center;font-weight:650;font-size:.82rem;background:var(--surface-3);color:var(--text-2);border:1px solid var(--line-strong)}
.tg-step.done:before{background:var(--teal-soft);color:var(--teal);border-color:var(--teal-line)}
.tg-step .t{font-weight:620;color:var(--text);font-size:.92rem}
.tg-step .d{color:var(--muted);font-size:.82rem;margin-top:.15rem;line-height:1.5}
@media (max-width:640px){.tg-step{grid-template-columns:30px minmax(0,1fr)}.tg-step .tg-pill{grid-column:2}}

/* ---------- empty state ---------- */
.tg-empty{border:1px dashed var(--line-strong);border-radius:var(--r-lg);padding:2.2rem 1.5rem;text-align:center;background:linear-gradient(180deg,rgba(255,255,255,.015),transparent)}
.tg-empty .ic{width:46px;height:46px;border-radius:13px;background:var(--surface-2);border:1px solid var(--line-strong);display:grid;place-items:center;margin:0 auto .8rem;color:var(--muted)}
.tg-empty h3{font-size:1.05rem;margin:0 0 .3rem}.tg-empty p{color:var(--muted);max-width:56ch;margin:.1rem auto 0;font-size:.9rem}

/* ---------- preview card ---------- */
.tg-file{display:flex;justify-content:space-between;gap:1rem;align-items:flex-start;flex-wrap:wrap;margin:.7rem 0 .2rem}
.tg-file .nm{font-weight:600;color:var(--text);overflow-wrap:anywhere}
.tg-file .meta{color:var(--muted);font-size:.82rem;font-variant-numeric:tabular-nums}
.tg-disclaimer{display:flex;gap:.7rem;align-items:flex-start;padding:.8rem 1rem;border-radius:var(--r-md);background:var(--amber-soft);border:1px solid var(--amber-line);color:#F6DDA5;font-size:.86rem;line-height:1.55}
.tg-disclaimer .tg-ic{color:var(--amber);margin-top:.12rem}
.tg-footer{margin-top:4rem;padding-top:1.4rem;border-top:1px solid var(--line);color:var(--muted);font-size:.82rem;display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap}
.tg-prose h3{font-size:1.2rem;margin:0 0 .5rem}.tg-prose p{color:var(--text-2);max-width:68ch;margin:.4rem 0}
.tg-prose ul{color:var(--text-2);padding-left:1.15rem;max-width:68ch}.tg-prose li{margin:.3rem 0}
</style>
"""


def inject() -> None:
    """Inject the global stylesheet. Called once per script run from app/app.py."""
    from . import components
    st.html(CSS + "<style>" + components.icon_css() + "</style>")
