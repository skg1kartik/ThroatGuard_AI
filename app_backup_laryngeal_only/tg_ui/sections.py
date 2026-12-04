"""Sections shared by several pages."""
from __future__ import annotations

from html import escape as esc

from . import components as C
from . import data


def pipeline_flow(show_detail: bool = True) -> str:
    """Seven-stage flow. `Implemented` = the code exists in this repo; the second badge says whether the trained
    artefacts needed at run time are present on this machine."""
    cells = []
    for i, s in enumerate(data.stages(), 1):
        impl = C.state_pill("Implemented", "check") if s["implemented"] else C.state_pill("Not implemented", "x")
        art = ""
        if s["implemented"] and not s["artifacts_ready"]:
            art = C.pill("Needs weights", "warn", "alert", "Trained checkpoints or a fitted ensemble are not present on this machine.")
        note = f'<div class="ds" style="margin-top:.35rem">{esc(s["note"])}</div>' if show_detail and s.get("note") else ""
        detail = f'<div class="ds">{esc(s["detail"])}</div>' if show_detail else ""
        cells.append(f'<li class="tg-stage {"done" if s["implemented"] else "missing"}"><span class="num">{i}</span>'
                     f'<div class="nm">{esc(s["name"])}</div>{detail}{note}<div class="st">{impl}{art}</div></li>')
    return f'<ol class="tg-flow" style="list-style:none;margin:0;padding:0" aria-label="Analysis pipeline">{"".join(cells)}</ol>'
