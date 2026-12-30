"""Shared data, SVG figures, CSS and PDF rendering for the report and the viva guide.
Author: Shraddha Pandey (project: AI-Based Student Attendance Risk Prediction System)
"""
import html
import json
import os
import sqlite3
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
SITE = os.path.join(PROJECT, "attendance-risk-prediction")
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

INK, MUTED, GRID, NAVY = "#1c2530", "#5b6573", "#d9dde3", "#1f3a5f"
BLUE, ORANGE = "#2a6fb8", "#c2410c"      # validated: colour-blind safe pair
FEATURES = ["pct_so_far", "pct_last8", "all_courses_l8"]
esc = html.escape


# --------------------------------------------------------------------------- data
def load():
    db = sqlite3.connect(os.path.join(SITE, "attendance.db"))
    model = json.load(open(os.path.join(SITE, "model.json")))
    d = pd.read_sql("SELECT * FROM v_ml_dataset", db)
    train = d[d.final_label.notna()].reset_index(drop=True)
    y = train.final_label.astype(int)
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    pred = cross_val_predict(pipe, train[FEATURES], y, cv=StratifiedKFold(10, shuffle=True, random_state=42))
    rule = (train.pct_so_far < 75).astype(int)
    rep = pd.read_sql("SELECT * FROM risk_report", db)
    return dict(db=db, model=model, data=d, train=train, y=y, pred=pred, rule=rule, rep=rep)


def pct(x, n=1):
    return f"{x * 100:.{n}f}%"


# --------------------------------------------------------------------------- svg helpers
FONT = "Calibri, 'Segoe UI', Arial, sans-serif"


def svg(w, h, body, defs=""):
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" xmlns="http://www.w3.org/2000/svg" '
            f'font-family="{FONT}" role="img"><defs>{defs}</defs>{body}</svg>')


def text(x, y, s, size=11, fill=INK, anchor="start", weight="normal", style=""):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {style}>{esc(str(s))}</text>')


def line(x1, y1, x2, y2, stroke=GRID, w=1, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{w}"{d}/>'


ARROW = (f'<marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         f'<path d="M0 0L10 5L0 10z" fill="{MUTED}"/></marker>')


def box(x, y, w, h, title, sub, n=None, fill="#f4f6f9", stroke="#aab3c0"):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}" stroke="{stroke}"/>']
    out.append(text(x + w / 2, y + 27, title, 11, INK, "middle", "bold"))
    out.append(text(x + w / 2, y + 44, sub, 9.5, MUTED, "middle"))
    if n:
        out.append(f'<circle cx="{x + 12}" cy="{y + 12}" r="8.5" fill="{NAVY}"/>')
        out.append(text(x + 12, y + 15.5, n, 10, "#fff", "middle", "bold"))
    return "".join(out)


def fig_architecture():
    W, bw, gap, x0, bh = 640, 138, 28, 2, 62
    xs = [x0 + i * (bw + gap) for i in range(4)]
    r1, r2 = 14, 138
    row1 = [("Attendance tables", "3 base tables in Oracle"), ("Feature views", "SQL: mid-term % and trend"),
            ("features.csv", "export of v_ml_dataset"), ("Logistic regression", "Python, scikit-learn")]
    row2 = [("05_load_predictions.sql", "probabilities as INSERTs"), ("ML_PREDICTION", "table in Oracle"),
            ("generate_risk_report", "PL/SQL procedure"), ("RISK_REPORT + alerts", "view v_at_risk_students")]
    b = []
    for i, (t, s) in enumerate(row1):
        b.append(box(xs[i], r1, bw, bh, t, s, i + 1))
        if i < 3:
            b.append(line(xs[i] + bw, r1 + 31, xs[i + 1] - 1, r1 + 31, MUTED, 1.3).replace("/>", ' marker-end="url(#ar)"/>'))
    for i, (t, s) in enumerate(row2):
        b.append(box(xs[i], r2, bw, bh, t, s, i + 5, "#eef3fa", "#9db5d3" if i < 3 else "#9db5d3"))
        if i < 3:
            b.append(line(xs[i] + bw, r2 + 31, xs[i + 1] - 1, r2 + 31, MUTED, 1.3).replace("/>", ' marker-end="url(#ar)"/>'))
    cx4, cx5 = xs[3] + bw / 2, xs[0] + bw / 2
    ym = (r1 + bh + r2) / 2
    b.append(f'<path d="M{cx4} {r1 + bh} V{ym} H{cx5} V{r2 - 1}" fill="none" stroke="{MUTED}" stroke-width="1.3" marker-end="url(#ar)"/>')
    b.append(text(320, ym - 5, "predicted probability for every ongoing student-course pair", 9.5, MUTED, "middle", style='font-style="italic"'))
    b.append(text(2, 222, "Steps 1-3 and 5-8 run inside Oracle; step 4 is the only part that runs in Python.", 10, MUTED))
    return svg(W, 232, "".join(b), ARROW)


def fig_timeline():
    pitch, x0, y, h = 15.5, 10, 62, 26
    hatch = (f'<pattern id="ht" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
             f'<rect width="5" height="5" fill="#fff"/><line x1="0" y1="0" x2="0" y2="5" stroke="{MUTED}" stroke-width="1.6"/></pattern>')
    b = []
    for k in range(1, 41):
        x = x0 + (k - 1) * pitch
        fill = BLUE if k <= 24 else "url(#ht)"
        stroke = "none" if k <= 24 else MUTED
        b.append(f'<rect x="{x}" y="{y}" width="13.5" height="{h}" rx="1.5" fill="{fill}" stroke="{stroke}" stroke-width=".8"/>')
    xm = x0 + 24 * pitch - 1
    b.append(f'<path d="M{x0} 52 V44 H{xm - 3} V52" fill="none" stroke="{INK}"/>')
    b.append(text((x0 + xm) / 2, 36, "Classes 1 to 24: already happened", 11.5, INK, "middle", "bold"))
    b.append(text((x0 + xm) / 2, 22, "used to build the features", 10.5, MUTED, "middle"))
    xe = x0 + 40 * pitch - 2
    b.append(f'<path d="M{xm + 3} 52 V44 H{xe} V52" fill="none" stroke="{INK}"/>')
    b.append(text((xm + xe) / 2 + 2, 36, "Classes 25 to 40: still to come", 11.5, INK, "middle", "bold"))
    b.append(text((xm + xe) / 2 + 2, 22, "unknown today", 10.5, MUTED, "middle"))
    b.append(line(xm + 1, 56, xm + 1, 112, ORANGE, 1.6, "4 3"))
    b.append(text(xm - 6, 108, "Prediction point", 10.5, ORANGE, "end", "bold"))
    b.append(f'<path d="M{x0} 98 V106 H{xe} V98" fill="none" stroke="{MUTED}"/>')
    b.append(text((x0 + xe) / 2, 124, "Training label (past terms): attendance over all 40 classes, below 75% or not", 10.5, MUTED, "middle"))
    return svg(640, 134, "".join(b), hatch)


def entity(x, y, w, name, rows):
    rh = 17
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{22 + rh * len(rows)}" fill="#fff" stroke="#8d98a8"/>',
           f'<rect x="{x}" y="{y}" width="{w}" height="22" fill="{NAVY}"/>',
           text(x + w / 2, y + 15, name, 11.5, "#fff", "middle", "bold")]
    for i, (col, tag) in enumerate(rows):
        yy = y + 22 + rh * i
        out.append(line(x, yy, x + w, yy, "#e5e8ed"))
        out.append(text(x + 8, yy + 12.5, col, 10.5, INK))
        if tag:
            out.append(text(x + w - 8, yy + 12.5, tag, 9, ORANGE if "FK" in tag else NAVY, "end", "bold"))
    return "".join(out)


def fig_er():
    b = []
    st = [("student_id", "PK"), ("student_name", ""), ("department", ""), ("admission_year", "")]
    co = [("course_id", "PK"), ("course_name", ""), ("total_classes", ""), ("midterm_class", "")]
    at = [("student_id", "PK, FK"), ("course_id", "PK, FK"), ("class_no", "PK"), ("class_date", ""), ("status", "P / A")]
    b += [entity(6, 14, 150, "STUDENT", st), entity(484, 14, 150, "COURSE", co), entity(235, 14, 170, "ATTENDANCE", at)]
    b += [line(156, 60, 235, 60, MUTED, 1.3), line(405, 60, 484, 60, MUTED, 1.3)]
    for (x, s) in ((162, "1"), (221, "N"), (411, "N"), (470, "1")):
        b.append(text(x, 54, s, 11, INK, "middle", "bold"))
    b.append(text(196, 76, "marked in", 9.5, MUTED, "middle", style='font-style="italic"'))
    b.append(text(444, 76, "attended by", 9.5, MUTED, "middle", style='font-style="italic"'))
    mp = [("student_id", "PK, FK"), ("course_id", "PK, FK"), ("risk_prob", "")]
    rr = [("student_id", "PK, FK"), ("course_id", "PK, FK"), ("attendance_pct", ""), ("risk_prob", ""), ("risk_level", ""), ("generated_on", "")]
    b += [entity(60, 190, 190, "ML_PREDICTION", mp), entity(390, 190, 190, "RISK_REPORT", rr)]
    b.append(line(81, 120, 81, 190, MUTED, 1.3))
    b.append(line(559, 120, 559, 190, MUTED, 1.3))
    b.append(text(77, 160, "N", 11, INK, "end", "bold")); b.append(text(86, 134, "1", 11, INK, "start", "bold"))
    b.append(text(563, 160, "N", 11, INK, "start", "bold")); b.append(text(554, 134, "1", 11, INK, "end", "bold"))
    b.append(f'<path d="M250 222 H390" stroke="{MUTED}" stroke-width="1.3" marker-end="url(#ar)"/>')
    b.append(text(320, 214, "generate_risk_report", 10, MUTED, "middle", style='font-style="italic"'))
    b.append(text(320, 244, "(PL/SQL procedure)", 9.5, MUTED, "middle"))
    b.append(text(320, 338, "ML_PREDICTION and RISK_REPORT each also reference both STUDENT and COURSE through their composite key.", 10, MUTED, "middle"))
    return svg(640, 350, "".join(b), ARROW)


def axes(w, h, ml, mr, mt, mb, xlo, xhi, ylo, yhi, xticks, yticks, xfmt=str, yfmt=lambda v: f"{v:g}"):
    X = lambda v: ml + (v - xlo) / (xhi - xlo) * (w - ml - mr)
    Y = lambda v: h - mb - (v - ylo) / (yhi - ylo) * (h - mt - mb)
    o = []
    for v in yticks:
        o += [line(ml, Y(v), w - mr, Y(v), GRID, .8), text(ml - 8, Y(v) + 4, yfmt(v), 10, MUTED, "end")]
    o.append(line(ml, Y(ylo), w - mr, Y(ylo), "#8d98a8", 1))
    for v in xticks:
        o.append(text(X(v), h - mb + 16, xfmt(v), 10, MUTED, "middle"))
    return X, Y, o


def fig_lines(c):
    db = c["db"]
    a = pd.read_sql("SELECT student_id, course_id, class_no, (status='P') p FROM attendance WHERE student_id < 2000", db)
    lab = c["train"].set_index(["student_id", "course_id"]).final_label
    a["g"] = [lab[(s, k)] for s, k in zip(a.student_id, a.course_id)]
    g = (a.groupby(["g", "class_no"]).p.mean().unstack(0) * 100)
    sm = g.rolling(5, center=True, min_periods=3).mean()
    W, H = 640, 290
    X, Y, o = axes(W, H, 44, 120, 34, 34, 1, 40, 40, 100, [1, 5, 10, 15, 20, 25, 30, 35, 40], [40, 60, 80, 100], yfmt=lambda v: f"{v:g}%")
    o.append(line(X(24), Y(40), X(24), Y(100), MUTED, 1, "4 3"))
    o.append(text(X(24) - 5, Y(100) + 13, "prediction point", 10, MUTED, "end"))
    for col, name, colr in ((0.0, "Finished at 75% or above", BLUE), (1.0, "Finished below 75%", ORANGE)):
        pts = " ".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in sm[col].items())
        o.append(f'<polyline points="{pts}" fill="none" stroke="{colr}" stroke-width="2.2" stroke-linejoin="round"/>')
        last = sm[col].iloc[-1]
        o.append(f'<circle cx="{X(40):.1f}" cy="{Y(last):.1f}" r="3.6" fill="{colr}" stroke="#fff" stroke-width="1.5"/>')
        o.append(text(X(40) + 9, Y(last) + 4, f"{last:.0f}%", 11, INK, "start", "bold"))
    o.append(text(W / 2, H - 4, "Class number", 10.5, MUTED, "middle"))
    # legend
    o.append(f'<rect x="48" y="9" width="10" height="10" fill="{BLUE}"/>' + text(63, 18, "Finished at 75% or above (150 pairs)", 10.5, INK))
    o.append(f'<rect x="258" y="9" width="10" height="10" fill="{ORANGE}"/>' + text(273, 18, "Finished below 75% (150 pairs)", 10.5, INK))
    return svg(W, H, "".join(o)), g


def fig_levels(c):
    rep = c["rep"]
    rows = []
    for lv in ("HIGH", "MEDIUM", "LOW"):
        s = rep[rep.risk_level == lv]
        rows.append((lv, int((s.attendance_pct >= 75).sum()), int((s.attendance_pct < 75).sum())))
    W, H, ml, mr = 640, 170, 70, 60
    X, Y, o = axes(W, H, ml, mr, 36, 30, 0, 50, 0, 3, [0, 10, 20, 30, 40, 50], [], xfmt=str)
    top = 36
    bh, step = 28, 38
    o = [text(ml + (v / 50) * (W - ml - mr), H - 14, v, 10, MUTED, "middle") for v in (0, 10, 20, 30, 40, 50)]
    for v in (0, 10, 20, 30, 40, 50):
        xx = ml + v / 50 * (W - ml - mr)
        o.append(line(xx, top - 6, xx, top + 3 * step - 10, GRID, .8))
    o.append(text(W / 2, H - 1, "Student-course pairs", 10.5, MUTED, "middle"))
    for i, (lv, ab, be) in enumerate(rows):
        y = top + i * step
        o.append(text(ml - 10, y + 18, lv, 11.5, INK, "end", "bold"))
        x = ml
        for n, colr in ((ab, BLUE), (be, ORANGE)):
            if n:
                w = n / 50 * (W - ml - mr)
                o.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 2, 1):.1f}" height="{bh}" fill="{colr}"/>')
                if w > 22:
                    o.append(text(x + (w - 2) / 2, y + 19, n, 11, "#fff", "middle", "bold"))
                x += w
        o.append(text(x + 6, y + 19, f"total {ab + be}", 10.5, MUTED))
    o.append(f'<rect x="{ml}" y="9" width="10" height="10" fill="{BLUE}"/>' + text(ml + 15, 18, "at or above 75% today", 10.5, INK))
    o.append(f'<rect x="{ml + 170}" y="9" width="10" height="10" fill="{ORANGE}"/>' + text(ml + 185, 18, "already below 75% today", 10.5, INK))
    return svg(W, H, "".join(o)), rows


def fig_coef(c):
    m = c["model"]
    vals = m["coef"]
    names = ["Attendance so far", "Last 8 classes (this course)", "Last 8 classes (all courses)"]
    W, H, ml = 640, 150, 205
    zero = ml + 300
    sc = 300 / 3.0
    o = []
    for v in (-3, -2, -1, 0):
        xx = zero + v * sc
        o += [line(xx, 18, xx, 112, GRID, .8), text(xx, 128, v, 10, MUTED, "middle")]
    o.append(line(zero, 18, zero, 112, "#8d98a8", 1.2))
    for i, (n, v) in enumerate(zip(names, vals)):
        y = 24 + i * 30
        o.append(text(ml - 10, y + 15, n, 11, INK, "end"))
        o.append(f'<rect x="{zero + v * sc:.1f}" y="{y}" width="{abs(v) * sc:.1f}" height="20" fill="{BLUE}"/>')
        o.append(text(zero + v * sc - 6, y + 15, f"{v:.2f}", 11, INK, "end", "bold"))
    o.append(text(zero - 150, 146, "Weight: change in log-odds per standard deviation of attendance", 10, MUTED, "middle"))
    return svg(W, H, "".join(o))


def fig_hist(c):
    p = c["rep"].risk_prob.values
    counts, _ = np.histogram(p, bins=np.linspace(0, 1, 11))
    W, H = 640, 230
    X, Y, o = axes(W, H, 40, 12, 30, 40, 0, 1, 0, 50, [i / 10 for i in range(11)], [0, 10, 20, 30, 40, 50], xfmt=lambda v: f"{v:.1f}")
    for i, n in enumerate(counts):
        x0, x1 = X(i / 10), X((i + 1) / 10)
        o.append(f'<rect x="{x0 + 1:.1f}" y="{Y(n):.1f}" width="{x1 - x0 - 2:.1f}" height="{Y(0) - Y(n):.1f}" fill="{BLUE}"/>')
        o.append(text((x0 + x1) / 2, Y(n) - 5, n, 10.5, INK, "middle", "bold"))
    for v, t in ((0.4, "MEDIUM starts at 0.4"), (0.7, "HIGH starts at 0.7")):
        o.append(line(X(v), Y(50), X(v), Y(0), ORANGE, 1.4, "4 3"))
        o.append(text(X(v) + 5, Y(50) + 11, t, 10, ORANGE, "start", "bold"))
    o.append(text(W / 2, H - 4, "Predicted probability of finishing below 75%", 10.5, MUTED, "middle"))
    return svg(W, H, "".join(o)), counts


# --------------------------------------------------------------------------- css and render
def base_css(running_title, body_font, head_font):
    return f"""
@page {{ size: A4; margin: 22mm 20mm 22mm 20mm;
  @top-right {{ content: "{running_title}"; font: 8.5pt {body_font}; color: {MUTED}; letter-spacing: .02em;
                 border-bottom: .5pt solid {GRID}; padding-bottom: 3mm; width: 100%; text-align: right; }}
  @bottom-center {{ content: counter(page); font: 9pt {body_font}; color: {MUTED}; }} }}
@page :first {{ margin: 0; @top-right {{ content: none; border: 0; }} @bottom-center {{ content: none; }} }}
@page bare {{ @top-right {{ content: none; border: 0; }} @bottom-center {{ content: none; }} }}
* {{ box-sizing: border-box; }}
html {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
body {{ margin: 0; font: 10.5pt/1.55 {body_font}; color: {INK}; hyphens: auto; }}
h1, h2, h3 {{ font-family: {head_font}; color: {NAVY}; break-after: avoid; }}
p {{ margin: 0 0 .75em; orphans: 3; widows: 3; }}
code {{ font: 9pt Consolas, monospace; background: #eef0f3; padding: 0 3px; border-radius: 2px; }}
pre {{ font: 7.2pt/1.42 Consolas, monospace; background: #f5f6f8; border-left: 2.5pt solid {NAVY}; padding: 3mm 3mm;
       margin: 3mm 0 4mm; white-space: pre-wrap; word-break: break-word; hyphens: none; }}
pre.keep {{ break-inside: avoid; }}
table {{ border-collapse: collapse; width: 100%; margin: 3mm 0 5mm; font-size: 9.5pt; break-inside: avoid; }}
th {{ text-align: left; font-weight: bold; border-top: 1.2pt solid {INK}; border-bottom: .6pt solid {INK}; padding: 2mm 2.5mm; }}
td {{ padding: 1.7mm 2.5mm; border-bottom: .4pt solid {GRID}; vertical-align: top; }}
tr {{ break-inside: avoid; }}
table.last tbody tr:last-child td, table tbody tr:last-child td {{ border-bottom: 1.2pt solid {INK}; }}
td.n, th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
figure {{ margin: 4mm 0 6mm; break-inside: avoid; }}
figcaption, .cap {{ font-size: 9pt; color: {MUTED}; font-style: italic; margin-top: 1.5mm; }}
.cap {{ margin: 4mm 0 -2mm; font-weight: bold; font-style: normal; color: {INK}; break-after: avoid; }}
"""


def render_pdf(html_path, pdf_path):
    if os.path.exists(pdf_path):
        os.remove(pdf_path)
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--no-sandbox",
                    f"--print-to-pdf={pdf_path}", "file:///" + html_path.replace("\\", "/")],
                   check=True, capture_output=True, timeout=180)
    for _ in range(50):
        if os.path.exists(pdf_path) and os.path.getsize(pdf_path) > 1000:
            break
        time.sleep(0.2)
    time.sleep(0.5)
    return pdf_path
