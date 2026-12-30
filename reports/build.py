"""Builds the report PDF (and the viva guide PDF). Run: python build.py
Author: Shraddha Pandey"""
import os
import sys

import pypdf

from common import *

OUT = HERE


def norm(s):
    return " ".join(s.replace("\xa0", " ").split())


def page_map(pdf, toc, marker):
    pages = [[norm(l) for l in (p.extract_text() or "").splitlines()] for p in pypdf.PdfReader(pdf).pages]
    start = next(i for i, ls in enumerate(pages) if any(l.startswith(marker) for l in ls))   # first page after the contents
    out = {}
    for lvl, num, title, key in toc:
        for i in range(start, len(pages)):
            ls = pages[i]
            hit = any(l.replace(" ", "") == norm(key).replace(" ", "") for l in ls) if num or key.startswith("CHAPTER") else any(l.startswith(norm(key)[:14]) for l in ls)
            if hit:
                out[key] = i + 1
                break
    return out, len(pages)


def two_pass(name, builder, marker):
    html, toc = builder({})
    h1 = os.path.join(OUT, f"_{name}_pass1.html")
    open(h1, "w", encoding="utf-8").write(html)
    p1 = render_pdf(h1, os.path.join(OUT, f"_{name}_pass1.pdf"))
    pages, n = page_map(p1, toc, marker)
    missing = [t[3] for t in toc if t[3] not in pages]
    print(name, "pass 1:", n, "pages; TOC entries", len(toc), "missing", missing)
    html, toc = builder(pages)
    hf = os.path.join(OUT, f"_{name}.html")
    open(hf, "w", encoding="utf-8").write(html)
    final = render_pdf(hf, os.path.join(OUT, f"{name}.pdf"))
    pages2, n2 = page_map(final, toc, marker)
    assert pages2 == pages and n2 == n, "pagination moved between passes"
    for f in (h1, p1, hf):
        os.remove(f)
    w = pypdf.PdfWriter(clone_from=final)
    w.add_metadata({'/Title': name.replace('_', ' '), '/Author': 'Shraddha Pandey', '/Subject': 'DBMS Lab (PCCCS591)'})
    w.write(final)
    print(name, "final:", n2, "pages ->", final)
    return final


if __name__ == "__main__":
    which = sys.argv[1:] or ["report", "viva"]
    c = load()
    if "report" in which:
        import report
        two_pass("Project_Report_Attendance_Risk_Shraddha_Pandey", lambda pg: report.build(c, pg), "Short attendance is usually")
    if "viva" in which:
        import viva
        two_pass("Viva_Questions_Attendance_Risk_Shraddha_Pandey", lambda pg: viva.build(c, pg), viva.MARKER)
