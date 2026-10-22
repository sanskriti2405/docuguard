"""
OCR + document understanding.

1. RapidOCR reads all text boxes (pip install rapidocr-onnxruntime - no Tesseract needed).
2. Boxes are grouped into lines; "Label:" boxes are paired with the value to their right.
3. Tables are found from their column headers (ITEM/QTY/PRICE/AMOUNT, SUBJECT/MARKS).
   Short numbers that the detector missed are re-read by cropping the expected cell and zooming 3x.
The result is a list of fields with positions, used by the rule checks and by the explanation engine
("the PRICE in the 'Notebook' row").
"""
import re

import cv2
import numpy as np

_engine = None
TABLE_HEADERS = {"ITEM", "QTY", "PRICE", "AMOUNT", "SUBJECT", "MARKS"}
DOC_TITLES = {"MARKSHEET": "marksheet", "INVOICE": "invoice", "CERTIFICATE": "certificate",
              "IDENTITY": "id_card", "APPLICATION": "application"}


def engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def spaced(s):
    """OCR often drops spaces: 'StudentName' -> 'Student Name', 'CloudComputing' -> 'Cloud Computing'."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)


def norm(s):
    return re.sub(r"\s+", "", s).upper()


def read_cell(rgb, window, zoom=3):
    """Find the ink inside `window`, crop it tightly, zoom 3x and run the text recogniser.
    (The full-page detector often skips 1-2 character numbers; this never does.)"""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in window]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return "", 0.0, None
    g = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    ys, xs = np.nonzero(g < np.median(g) - 40)
    if len(xs) < 4:
        return "", 0.0, None
    tx0, tx1, ty0, ty1 = x0 + xs.min(), x0 + xs.max() + 1, y0 + ys.min(), y0 + ys.max() + 1
    crop = rgb[max(0, ty0 - 4):min(h, ty1 + 4), max(0, tx0 - 8):min(w, tx1 + 8)]
    crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    out = engine().text_recognizer([np.ascontiguousarray(crop[:, :, ::-1])])
    res = out[0] if isinstance(out, tuple) else out
    if not res:
        return "", 0.0, [float(tx0), float(ty0), float(tx1), float(ty1)]
    t, c = res[0]
    return str(t).strip(), float(c), [float(tx0), float(ty0), float(tx1), float(ty1)]


def read_document(rgb):
    """Returns dict(boxes, lines, kv, table, doc_type, text)."""
    res, _ = engine()(np.ascontiguousarray(rgb[:, :, ::-1]))
    boxes = []
    for b, t, c in (res or []):
        xs, ys = [p[0] for p in b], [p[1] for p in b]
        boxes.append(dict(text=spaced(str(t).strip()), box=[float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
                          conf=float(c)))
    boxes.sort(key=lambda d: ((d["box"][1] + d["box"][3]) / 2, d["box"][0]))
    # ---- lines
    lines = []
    for b in boxes:
        cy, hh = (b["box"][1] + b["box"][3]) / 2, b["box"][3] - b["box"][1]
        for ln in lines:
            if abs(ln["cy"] - cy) < 0.55 * max(hh, ln["h"]):
                ln["items"].append(b)
                break
        else:
            lines.append(dict(cy=cy, h=hh, items=[b]))
    for ln in lines:
        ln["items"].sort(key=lambda d: d["box"][0])
        ln["text"] = " ".join(d["text"] for d in ln["items"])
    full = "\n".join(ln["text"] for ln in lines)
    doc_type = None
    for key, val in DOC_TITLES.items():
        if key in norm(full[:200]):
            doc_type = val
            break

    # ---- key: value pairs
    kv = []
    for ln in lines:
        it = ln["items"]
        for k, b in enumerate(it):
            t = b["text"]
            if ":" in t:
                lab, _, rest = t.partition(":")
                if rest.strip():                         # "Remarks: Fee not paid" read as one box
                    kv.append(dict(label=lab.strip(), value=rest.strip(), box=b["box"], label_box=b["box"]))
                elif k + 1 < len(it):
                    v = it[k + 1]
                    if ":" not in v["text"] or norm(v["text"]).count(":") == 0:
                        kv.append(dict(label=lab.strip(), value=v["text"], box=v["box"], label_box=b["box"]))

    for f in kv:                                   # numbers are re-read from a tight zoomed crop
        if any(ch.isdigit() for ch in f["value"]):
            b = f["box"]
            t, c, tb_ = read_cell(rgb, [b[0] - 3, b[1] - 3, b[2] + 3, b[3] + 3])
            if t and sum(ch.isdigit() for ch in t) >= sum(ch.isdigit() for ch in f["value"]) - 1:
                f["value"], f["box"] = t, tb_ or b

    # ---- table
    table = None
    for li, ln in enumerate(lines):
        heads = [b for b in ln["items"] if norm(b["text"]) in TABLE_HEADERS]
        if len(heads) >= 2:
            cols = [dict(name=norm(b["text"]), x0=b["box"][0], x1=b["box"][2]) for b in heads]
            cols.sort(key=lambda c: c["x0"])
            rows = []
            for ln2 in lines[li + 1:]:
                first = ln2["items"][0]
                ft = norm(first["text"])
                if ft.endswith(":") or ":" in ft or ft in ("TOTAL",):
                    break
                label = first["text"]
                if first["box"][0] > cols[0]["x1"] + 40:            # row label was missed: read it from the ITEM column
                    label, _, _ = read_cell(rgb, [cols[0]["x0"] - 10, ln2["cy"] - ln2["h"] * 0.7,
                                                  cols[1]["x0"] - 40, ln2["cy"] + ln2["h"] * 0.7])
                    label = spaced(label) or f"row {len(rows) + 1}"
                row = dict(label=label, cy=ln2["cy"], h=ln2["h"], cells={})
                for ci, col in enumerate(cols[1:], 1):
                    left = col["x0"] - 30
                    right = cols[ci + 1]["x0"] - 12 if ci + 1 < len(cols) else col["x1"] + 70
                    win = [left, ln2["cy"] - ln2["h"] * 0.7, right, ln2["cy"] + ln2["h"] * 0.7]
                    t, c, tb_ = read_cell(rgb, win)
                    if t:
                        row["cells"][col["name"]] = dict(text=t, box=tb_, conf=c)
                rows.append(row)
            table = dict(columns=[c["name"] for c in cols], col_boxes=cols, rows=rows, header_y=ln["cy"])
            break
    return dict(boxes=boxes, lines=lines, kv=kv, table=table, doc_type=doc_type, text=full)


def to_number(s):
    if s is None:
        return None
    t = s.replace(",", "").replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1").replace("%", "")
    m = re.search(r"-?\d+(?:\.\d+)?", t)
    return float(m.group()) if m else None


def find_kv(doc, *names):
    for n in names:
        for f in doc["kv"]:
            if norm(f["label"]).rstrip(":") == norm(n):
                return f
    return None


def context_of(doc, box):
    """Human description of where `box` is: which field / table cell, and what text is there now."""
    x0, y0, x1, y1 = box
    cy = (y0 + y1) / 2
    inside = [b for b in doc["boxes"] if _overlap(b["box"], box) > 0.3]
    text_now = " ".join(b["text"] for b in sorted(inside, key=lambda b: b["box"][0]))
    tb = doc["table"]
    if tb:
        for row in tb["rows"]:
            for col, cell in row["cells"].items():
                if _overlap(cell["box"], box) > 0.25 or _overlap(box, cell["box"]) > 0.25:
                    return dict(kind="cell", column=col, row=row["label"], text=cell["text"],
                                where=f"the {col} in the '{row['label']}' row")
        for row in tb["rows"]:
            if abs(row["cy"] - cy) < row["h"] and x0 < tb["col_boxes"][0]["x1"] + 40:
                return dict(kind="row", column=None, row=row["label"], text=text_now or row["label"],
                            where=f"the '{row['label']}' row of the table")
    for f in doc["kv"]:
        if _overlap(f["box"], box) > 0.2 or _overlap(box, f["box"]) > 0.2:
            return dict(kind="field", column=None, row=f["label"], text=f["value"], where=f"the '{f['label']}' field")
    for f in doc["kv"]:
        if _overlap(f["label_box"], box) > 0.3:
            return dict(kind="field", column=None, row=f["label"], text=f["value"], where=f"the '{f['label']}' field")
    # free text or blank area: describe relative to the nearest line above / to the left
    near = None
    for ln in doc["lines"]:
        if ln["cy"] <= cy + 4:
            near = ln
    if inside:
        return dict(kind="text", column=None, row=None, text=text_now,
                    where=f"the text '{text_now}'" + (f" (next to '{near['text'][:30]}')" if near and text_now not in near["text"] else ""))
    if near:
        return dict(kind="blank", column=None, row=None, text="", where=f"a blank area just below/next to '{near['text'][:40]}'")
    return dict(kind="blank", column=None, row=None, text="", where="a blank area of the page")


def _overlap(a, b):
    """fraction of a covered by b"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area
