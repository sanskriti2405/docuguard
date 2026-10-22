"""
DocuGuard - synthetic dataset with INVISIBLE forgeries.

How a real forgery happens (and what this file imitates)
--------------------------------------------------------
1. A genuine document is printed and scanned / photographed.  The scan adds things nobody
   notices: a little blur from the lens, sensor noise, paper texture, and JPEG compression.
2. A forger opens that image in an editor and changes one field (a mark, an amount, a date...).
   A careful forger uses the SAME font, size, colour and position, so the change is invisible.
3. The forger saves the image again (a second JPEG compression).

The edited area does not carry the scan "fingerprint" of the rest of the page:
  * no (or the wrong kind of) sensor noise and paper texture,
  * a different JPEG compression history (compressed once instead of twice),
  * or, for copy-move, an exact duplicate of pixels from elsewhere on the page.
Humans cannot see these differences (they are 1-3 brightness levels out of 255), but they are
measurable - which is exactly what the DocuGuard detector looks for.

Forgery techniques
  retype      cover the old value with paper colour, type a new value in the same font
  copy_move   copy digit(s) from elsewhere on the SAME document over a digit (e.g. 64 -> 94)
  splice      paste the same field cut out of ANOTHER scanned document
  erase       remove a line (remark, item row) by painting paper over it
  insert      add new text into an empty space (e.g. "Distinction")

Usage:  python -m docuguard.generator OUT_DIR [N_PAIRS=1000] [SEED=42]
"""
import json
import os
import random
import sys
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 768, 512          # final image size (same as the original DocuGuard dataset)
S = 2                    # documents are drawn at 2x and shrunk -> natural anti-aliasing
DOC_TYPES = ["marksheet", "certificate", "invoice", "id_card", "application"]
TECHNIQUES = ["retype", "copy_move", "splice", "erase", "insert"]
TECH_P = [0.30, 0.20, 0.20, 0.15, 0.15]
N_TEMPLATES = 40
TECH_WORDS = {"retype": "cover-and-retype", "copy_move": "copy-move", "splice": "splice from another document",
              "erase": "erasure", "insert": "text insertion"}


def split_of_template(t):
    """Test documents use template designs the model has never seen (like the original notebook)."""
    return "train" if t < 28 else ("val" if t < 34 else "test")


# ----------------------------------------------------------------------------- fonts
def _font_paths():
    cands = []
    try:
        import matplotlib
        d = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")
        cands.append((os.path.join(d, "DejaVuSans.ttf"), os.path.join(d, "DejaVuSans-Bold.ttf")))
    except Exception:
        pass
    cands.append(("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))
    for r, b in cands:
        if os.path.exists(r) and os.path.exists(b):
            return r, b
    raise RuntimeError("DejaVu fonts not found (pip install matplotlib)")


FONT_REG, FONT_BOLD = _font_paths()


@lru_cache(maxsize=256)
def font(size, bold=False):
    """Font at the 2x drawing scale."""
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, int(round(size * S)))

# ----------------------------------------------------------------------------- content pools
FIRST = ["Aarav", "Aditi", "Riya", "Rahul", "Ananya", "Karan", "Neha", "Arjun", "Meera", "Kabir", "Ishita", "Rohan",
         "Sanya", "Vihaan", "Diya", "Kunal", "Tanvi", "Aditya", "Pooja", "Yash", "Simran", "Nikhil", "Priya", "Dev"]
LAST = ["Sharma", "Goel", "Patel", "Mehta", "Singh", "Kapoor", "Verma", "Gupta", "Malhotra", "Joshi", "Iyer", "Nair",
        "Reddy", "Bansal", "Arora", "Chopra", "Saxena", "Mishra"]
SUBJECTS = ["Computer Vision", "Machine Learning", "Data Science", "Cyber Security", "Artificial Intelligence",
            "Deep Learning", "Statistics", "Cloud Computing"]
ITEMS = ["Notebook", "USB Drive", "Keyboard", "Mouse", "Headphones", "Monitor", "Webcam", "Printer Ink",
         "Desk Lamp", "Power Bank"]
DEPTS = ["Computer Science", "Information Technology", "Data Science", "Electronics", "Management", "Engineering"]
COURSES = ["Python Programming", "Machine Learning", "Web Development", "Data Analytics", "Cloud Fundamentals"]
GRADES = ["A+", "A", "B+", "B", "C"]
HEADER_COLS = [(35, 45, 65), (28, 40, 72), (70, 30, 40), (25, 60, 50), (45, 45, 50), (20, 55, 95)]


def rname(r):
    return f"{r.choice(FIRST)} {r.choice(LAST)}"


def rdate(r, years=(2023, 2024, 2025, 2026)):
    return f"{r.randint(1, 28):02d}/{r.randint(1, 12):02d}/{r.choice(years)}"


def rid(r, prefix):
    return f"{prefix}-{r.randint(100000, 999999)}"


# ----------------------------------------------------------------------------- document model
class Doc:
    """A document = drawing primitives + text items.  Every value item knows which field it is,
    which row and which column it sits in - used later for ground truth explanations."""

    def __init__(self, doc_type, template_id, paper):
        self.doc_type, self.template_id, self.paper = doc_type, template_id, paper
        self.items, self.shapes = [], []
        self.slots = []             # empty places where a forger could insert text
        self.facts = {}             # semantic values (marks, totals...) used for consistency rules

    def text(self, text, x, y, size, bold=False, color=(30, 30, 30), kind="static", field=None, row=None, col=None):
        it = dict(id=len(self.items), text=str(text), x=float(x), y=float(y), size=size, bold=bold,
                  color=tuple(color), kind=kind, field=field, row=row, col=col)
        self.items.append(it)
        return it

    def by_field(self, field):
        for it in self.items:
            if it["field"] == field:
                return it
        return None


def template_style(t):
    r = random.Random(1000 + t)
    return dict(
        paper=(r.randint(242, 250), r.randint(241, 249), r.randint(234, 246)),
        header=r.choice(HEADER_COLS),
        hh=r.randint(66, 76),
        dx=r.randint(-6, 8), dy=(t % 4) * 3 + r.randint(-2, 4),
        fs=r.choice([15, 15, 16]),
        voff=r.randint(148, 172),
        cols=[r.randint(-8, 8) for _ in range(4)],
        rowh=r.randint(34, 40),
    )


def _header(doc, st, title, sub):
    doc.shapes.append(("rect", [0, 0, W, st["hh"]], st["header"], None, 0))
    doc.text(title, 30, 16, 28, True, (255, 255, 255))
    doc.text(sub, 30, st["hh"] - 24, 12, False, (215, 220, 232))


def _field(doc, st, label, value, x, y, field, kind="value", voff=None, vsize=None):
    fs = st["fs"]
    doc.text(label, x, y, fs, True, (40, 40, 40), kind="label")
    doc.text(value, x + (voff or st["voff"]), y, vsize or fs, False, (25, 25, 25), kind=kind, field=field,
             row=label.rstrip(":"))


def build_document(doc_type, template_id, seed, force_remark=False):
    r = random.Random(seed)
    st = template_style(template_id)
    doc = Doc(doc_type, template_id, st["paper"])
    dx, dy, fs = st["dx"], st["dy"], st["fs"]
    tname = f"Template {template_id:02d}"

    if doc_type == "marksheet":
        _header(doc, st, "UNIVERSITY MARKSHEET", f"Marksheet {tname}")
        _field(doc, st, "Student Name:", rname(r), 40 + dx, 92 + dy, "name")
        _field(doc, st, "Roll Number:", rid(r, "ROLL"), 40 + dx, 120 + dy, "roll")
        cx = 430 + st["cols"][0]
        y0 = 156 + dy
        doc.text("SUBJECT", 40 + dx, y0, fs, True, (20, 20, 20), kind="header")
        doc.text("MARKS", cx, y0, fs, True, (20, 20, 20), kind="header")
        subs = r.sample(SUBJECTS, 5)
        marks, y = [], y0 + 30
        for s in subs:
            m = r.randint(32, 98) if r.random() < 0.15 else r.randint(48, 98)
            marks.append(m)
            doc.text(s, 40 + dx, y, fs - 1, False, (20, 20, 20), kind="rowlabel")
            doc.text(str(m), cx, y, fs - 1, False, (20, 20, 20), kind="value", field=f"marks:{s}", row=s, col="MARKS")
            y += 32
        doc.shapes.append(("line", [35 + dx, y + 2, 730 + dx, y + 2], (100, 100, 100), 2))
        total = sum(marks)
        yt = y + 14
        _field(doc, st, "Total:", str(total), 40 + dx, yt, "total", voff=90)
        _field(doc, st, "Percentage:", f"{total / 5:.2f}%", 330 + dx, yt, "percentage", voff=120)
        res = "PASS" if min(marks) >= 40 else "FAIL"
        _field(doc, st, "Result:", res, 40 + dx, yt + 30, "result", voff=90)
        doc.slots.append(dict(x=330 + dx, y=yt + 30, size=fs, bold=True, texts=["Distinction", "Rank Holder", "Merit Award"]))
        if res == "FAIL" or force_remark or r.random() < 0.55:
            low = subs[int(np.argmin(marks))]
            txt = f"Remarks: Re-appear in {low}" if res == "FAIL" else r.choice(["Remarks: Fee dues pending", "Remarks: Provisional result", "Remarks: Attendance shortage"])
            doc.text(txt, 40 + dx, yt + 62, fs - 2, False, (60, 60, 60), kind="remark", field="remark", row="Remarks")
        doc.facts = dict(marks=marks, subjects=subs, total=total, percentage=round(total / 5, 2), result=res)

    elif doc_type == "certificate":
        _header(doc, st, "CERTIFICATE OF ACHIEVEMENT", f"Certificate {tname}")
        doc.text("This certificate is proudly presented to", 40 + dx, 100 + dy, 17, False, (50, 50, 50))
        doc.text(rname(r), 40 + dx, 130 + dy, 26, True, (20, 20, 20), kind="value", field="name", row="Presented to")
        doc.text("for successfully completing the course", 40 + dx, 176 + dy, 16, False, (50, 50, 50))
        doc.slots.append(dict(x=380 + dx, y=176 + dy, size=16, bold=False, texts=["with Honours", "with Distinction", "(Gold Medal)"]))
        _field(doc, st, "Course:", r.choice(COURSES), 40 + dx, 222 + dy, "course")
        _field(doc, st, "Grade:", r.choice(GRADES), 40 + dx, 252 + dy, "grade")
        _field(doc, st, "Certificate ID:", rid(r, "CERT"), 40 + dx, 282 + dy, "cert_id")
        _field(doc, st, "Date:", rdate(r), 40 + dx, 312 + dy, "date")
        doc.shapes.append(("rect", [540 + dx, 300 + dy, 690 + dx, 400 + dy], None, (80, 80, 80), 3))
        doc.shapes.append(("ellipse", [560 + dx, 312 + dy, 670 + dx, 388 + dy], None, (90, 60, 60), 2))
        doc.text("STAMP", 585 + dx, 340 + dy, 17, True, (90, 60, 60))
        if force_remark or r.random() < 0.5:
            doc.text(r.choice(["PROVISIONAL", "Subject to verification", "Duplicate copy"]), 40 + dx, 360 + dy, 15, False,
                     (70, 70, 70), kind="remark", field="remark", row="Remark")
        doc.facts = {}

    elif doc_type == "invoice":
        _header(doc, st, "TAX INVOICE", f"Invoice {tname}")
        _field(doc, st, "Invoice No:", rid(r, "INV"), 40 + dx, 92 + dy, "invoice_no")
        _field(doc, st, "Date:", rdate(r), 40 + dx, 120 + dy, "date")
        xs = [40 + dx, 420 + st["cols"][1], 540 + st["cols"][2], 650 + st["cols"][3]]
        y0 = 160 + dy
        for lbl, x in zip(["ITEM", "QTY", "PRICE", "AMOUNT"], xs):
            doc.text(lbl, x, y0, fs, True, (20, 20, 20), kind="header")
        n = r.randint(3, 5)
        names = r.sample(ITEMS, n)
        rows, y = [], y0 + 30
        rh = min(st["rowh"], 34) - 4
        for nm in names:
            q, p = r.randint(1, 5), r.randint(100, 1500)
            rows.append((nm, q, p, q * p))
            doc.text(nm, xs[0], y, fs - 2, False, (20, 20, 20), kind="rowlabel", field=f"item:{nm}", row=nm, col="ITEM")
            doc.text(str(q), xs[1] + 10, y, fs - 2, False, (20, 20, 20), kind="value", field=f"qty:{nm}", row=nm, col="QTY")
            doc.text(str(p), xs[2], y, fs - 2, False, (20, 20, 20), kind="value", field=f"price:{nm}", row=nm, col="PRICE")
            doc.text(str(q * p), xs[3], y, fs - 2, False, (20, 20, 20), kind="value", field=f"amount:{nm}", row=nm, col="AMOUNT")
            y += rh
        doc.shapes.append(("line", [35 + dx, y + 4, 730 + dx, y + 4], (100, 100, 100), 2))
        total = sum(rw[3] for rw in rows)
        doc.text("TOTAL:", 450 + dx, y + 18, fs, True, (30, 30, 30), kind="label")
        doc.text(str(total), xs[3], y + 18, fs, True, (20, 20, 20), kind="value", field="total", row="TOTAL")
        _field(doc, st, "Payment:", r.choice(["Due", "Due", "Paid"]), 40 + dx, y + 18, "payment", voff=95)
        doc.slots.append(dict(x=250 + dx, y=y + 18, size=fs, bold=True, texts=["PAID", "Received", "Settled"]))
        if force_remark or r.random() < 0.5:
            doc.text(r.choice(["Note: Late fee of 5% applies", "Note: Goods once sold not returnable", "Note: Payment due in 15 days"]),
                     40 + dx, y + 52, fs - 3, False, (70, 70, 70), kind="remark", field="remark", row="Note")
        doc.facts = dict(rows=rows, total=total)

    elif doc_type == "id_card":
        _header(doc, st, "STUDENT IDENTITY CARD", f"ID {tname}")
        px0, py0 = 40 + dx, 100 + dy
        doc.shapes.append(("rect", [px0, py0, px0 + 150, py0 + 180], (226, 230, 236), (80, 80, 80), 3))
        tone = r.randint(110, 170)
        doc.shapes.append(("ellipse", [px0 + 45, py0 + 30, px0 + 105, py0 + 100], (tone, tone - 10, tone - 25), None, 0))
        doc.shapes.append(("pieslice", [px0 + 20, py0 + 105, px0 + 130, py0 + 215], (60, 70, 95), 180, 360))
        x0 = 230 + dx
        _field(doc, st, "Name:", rname(r), x0, 110 + dy, "name", voff=140)
        _field(doc, st, "Student ID:", rid(r, "STU"), x0, 150 + dy, "student_id", voff=140)
        _field(doc, st, "Department:", r.choice(DEPTS), x0, 190 + dy, "department", voff=140)
        _field(doc, st, "Valid Until:", rdate(r, (2026, 2027, 2028)), x0, 230 + dy, "valid_until", voff=140)
        doc.slots.append(dict(x=x0, y=270 + dy, size=fs, bold=True, texts=["Hostel: Yes", "Library: Unlimited", "Bus Pass: Yes"]))
        doc.shapes.append(("rect", [40 + dx, 320 + dy, 190 + dx, 400 + dy], None, (80, 80, 80), 2))
        pts, xx = [], 55 + dx
        while xx < 175 + dx:
            pts.append((xx, 360 + dy + r.randint(-14, 14)))
            xx += r.randint(6, 12)
        doc.shapes.append(("poly", pts, (20, 30, 90), 2))
        if force_remark or r.random() < 0.5:
            doc.text(r.choice(["TEMPORARY CARD", "Not valid for travel", "Renewal pending"]), x0, 330 + dy, fs - 1, True,
                     (90, 50, 50), kind="remark", field="remark", row="Remark")
        doc.facts = {}

    elif doc_type == "application":
        _header(doc, st, "APPLICATION FORM", f"Application {tname}")
        y = 100 + dy
        for label, value, field in [("Full Name:", rname(r), "name"), ("Application ID:", rid(r, "APP"), "application_id"),
                                    ("Date:", rdate(r), "date"), ("Department:", r.choice(DEPTS), "department"),
                                    ("Email:", "student@example.com", "email"),
                                    ("Status:", r.choice(["Submitted", "Pending", "Rejected", "Under review"]), "status")]:
            _field(doc, st, label, value, 40 + dx, y, field, voff=170)
            y += 42
        doc.slots.append(dict(x=400 + dx, y=y - 42, size=fs, bold=True, texts=["(Fee waived)", "Approved by Dean", "Priority"]))
        doc.shapes.append(("rect", [40 + dx, y + 10, 250 + dx, y + 60], None, (80, 80, 80), 2))
        pts, xx = [], 55 + dx
        while xx < 235 + dx:
            pts.append((xx, y + 35 + r.randint(-12, 12)))
            xx += r.randint(6, 12)
        doc.shapes.append(("poly", pts, (20, 30, 90), 2))
        if force_remark or r.random() < 0.5:
            doc.text(r.choice(["Remarks: Fee not paid", "Remarks: Documents incomplete", "Remarks: Late submission"]),
                     300 + dx, y + 25, fs - 1, False, (70, 70, 70), kind="remark", field="remark", row="Remarks")
        doc.facts = {}
    return doc

# ----------------------------------------------------------------------------- rendering
def render(doc, overrides=None, removed=(), extra=()):
    """Draw the clean document. Returns float32 RGB (H, W, 3) and layout (bbox + character edges per item)."""
    overrides = overrides or {}
    img = Image.new("RGB", (W * S, H * S), doc.paper)
    d = ImageDraw.Draw(img)
    for shp in doc.shapes:
        k = shp[0]
        if k == "rect":
            _, b, fill, outline, wdt = shp
            d.rectangle([v * S for v in b], fill=fill, outline=outline, width=wdt * S if outline else 0)
        elif k == "line":
            _, b, fill, wdt = shp
            d.line([v * S for v in b], fill=fill, width=wdt * S)
        elif k == "ellipse":
            _, b, fill, outline, wdt = shp
            d.ellipse([v * S for v in b], fill=fill, outline=outline, width=wdt * S if outline else 0)
        elif k == "pieslice":
            _, b, fill, a0, a1 = shp
            d.pieslice([v * S for v in b], a0, a1, fill=fill)
        elif k == "poly":
            _, pts, fill, wdt = shp
            d.line([(x * S, y * S) for x, y in pts], fill=fill, width=wdt * S, joint="curve")
    layout = {}
    for it in list(doc.items) + list(extra):
        if it["id"] in removed:
            continue
        text = overrides.get(it["id"], it["text"])
        f = font(it["size"], it["bold"])
        xy = (it["x"] * S, it["y"] * S)
        d.text(xy, text, font=f, fill=it["color"])
        bb = d.textbbox(xy, text, font=f)
        asc, desc = f.getmetrics()
        edges = [(xy[0] + f.getlength(text[:i])) / S for i in range(len(text) + 1)]
        layout[it["id"]] = dict(bbox=[bb[0] / S, bb[1] / S, bb[2] / S, bb[3] / S], edges=edges, text=text,
                                top=it["y"], bottom=it["y"] + (asc + desc) / S)
    small = cv2.resize(np.asarray(img), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    return small, layout


# ----------------------------------------------------------------------------- scanner simulation
def random_scan_params(r):
    """q1 = JPEG quality of the scanner / scanning app.
    q2 = quality of the second save. The forger edits in an image editor and exports at its usual 'high quality'
    setting, which is above the scanner's quality (editors default to about 90-100). Genuine documents are re-saved
    exactly the same way, so 'saved twice' alone proves nothing. Low-quality re-sharing (e.g. WhatsApp) is tested
    separately as a robustness study (evaluate.py --launder)."""
    q1 = r.randint(70, 92)
    return dict(noise=r.uniform(1.6, 3.6), blur=r.uniform(0.42, 0.8), texture=r.uniform(0.6, 1.6),
                illum=r.uniform(0.0, 6.0), contrast=r.uniform(0.94, 1.05), bright=r.uniform(-5, 4),
                q1=q1, q2=min(98, q1 + r.randint(4, 12)))


def jpeg(img_u8, q):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), buf


def scan(clean, p, noise_seed):
    """Lens blur + paper texture + uneven light + sensor noise + first JPEG compression (Q1).
    Noise depends only on noise_seed, so a re-rendered document gets exactly the same noise."""
    g = np.random.default_rng(noise_seed)
    img = cv2.GaussianBlur(clean, (0, 0), p["blur"])
    tex = g.normal(0, 1, (H // 4 + 2, W // 4 + 2)).astype(np.float32)
    tex = cv2.resize(tex, (W + 8, H + 8), interpolation=cv2.INTER_CUBIC)[:H, :W]
    tex = cv2.GaussianBlur(tex, (0, 0), 1.2)
    tex *= p["texture"] / (tex.std() + 1e-6)
    gx = np.linspace(-1, 1, W)[None, :] * g.uniform(-1, 1)
    gy = np.linspace(-1, 1, H)[:, None] * g.uniform(-1, 1)
    light = (gx + gy) * p["illum"]
    bright = img / 255.0
    img = img + (tex + light)[..., None] * (0.35 + 0.65 * bright)
    n = g.normal(0, 1, (H, W, 1)).astype(np.float32) + 0.35 * g.normal(0, 1, (H, W, 3)).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.55)            # demosaicing makes real sensor noise slightly correlated
    n *= p["noise"] / (n[..., 0].std() + 1e-6)
    img = img + n * (0.55 + 0.45 * bright)
    img = (img - 128.0) * p["contrast"] + 128.0 + p["bright"]
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return jpeg(img, p["q1"])[0]

# ----------------------------------------------------------------------------- forger toolbox
def _ibox(b, pad=0):
    x0, y0, x1, y1 = b
    return [max(0, int(np.floor(x0 - pad))), max(0, int(np.floor(y0 - pad))),
            min(W, int(np.ceil(x1 + pad))), min(H, int(np.ceil(y1 + pad)))]


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def paper_color(img, box, ring=4):
    x0, y0, x1, y1 = box
    X0, Y0, X1, Y1 = max(0, x0 - ring), max(0, y0 - ring), min(W, x1 + ring), min(H, y1 + ring)
    patch = img[Y0:Y1, X0:X1].reshape(-1, 3).astype(np.float32)
    inner = np.zeros((Y1 - Y0, X1 - X0), bool)
    inner[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
    ringpx = patch[~inner.reshape(-1)]
    gray = ringpx.mean(1)
    keep = ringpx[gray > np.percentile(gray, 35)]          # drop ink pixels
    return np.median(keep if len(keep) else ringpx, axis=0)


def ink_color(img, box):
    """Colour of the darkest stroke pixels of existing text (what an eyedropper would pick)."""
    x0, y0, x1, y1 = box
    px = img[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    g = px.mean(1)
    return np.median(px[g <= np.percentile(g, 3)], axis=0)


def text_alpha(text, size, bold, x, y, box):
    """Anti-aliased text coverage (0..1) inside box, drawn exactly like the original renderer."""
    bx0, by0, bx1, by1 = box
    m = Image.new("L", ((bx1 - bx0) * S, (by1 - by0) * S), 0)
    ImageDraw.Draw(m).text(((x - bx0) * S, (y - by0) * S), text, font=font(size, bold), fill=255)
    return cv2.resize(np.asarray(m), (bx1 - bx0, by1 - by0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def text_box(text, size, bold, x, y):
    f = font(size, bold)
    bb = ImageDraw.Draw(Image.new("L", (4, 4))).textbbox((x * S, y * S), text, font=f)
    return [bb[0] / S, bb[1] / S, bb[2] / S, bb[3] / S]


class Forger:
    """Edits a scanned document the way a careful human forger would."""

    def __init__(self, img, doc, layout, inkmask, p, r):
        self.img = img.astype(np.float32)
        self.orig = img
        self.doc, self.layout, self.inkmask, self.p, self.r = doc, layout, inkmask, p, r
        self.sigma_est = p["noise"] * r.uniform(0.8, 1.2)       # forger's guess of the page noise
        self.blur_est = p["blur"] * r.uniform(0.85, 1.15)
        self.edits = []
        self.mask = np.zeros((H, W), np.uint8)
        self.used = np.zeros((H, W), bool)

    # -- background fill (used by retype and erase)
    def fill(self, box, method):
        x0, y0, x1, y1 = box
        h, w = y1 - y0, x1 - x0
        base = paper_color(self.orig, box)
        g = np.random.default_rng(self.r.randrange(1 << 30))
        if method == "clone":
            src = self._blank_source(box)
            if src is not None:
                sx, sy = src
                self.img[y0:y1, x0:x1] = self.orig[sy:sy + h, sx:sx + w].astype(np.float32)
                return "clone"
            method = "flat_noise"
        if method == "inpaint":
            m = np.zeros((H, W), np.uint8)
            m[y0:y1, x0:x1] = 255
            cur = np.clip(self.img, 0, 255).astype(np.uint8)
            inp = cv2.inpaint(cur, m, 3, cv2.INPAINT_TELEA)
            self.img[y0:y1, x0:x1] = inp[y0:y1, x0:x1].astype(np.float32)
            return "inpaint"
        patch = np.empty((h, w, 3), np.float32)
        patch[:] = base
        if method == "flat_noise":
            patch += g.normal(0, self.sigma_est, (h, w, 1)) + g.normal(0, self.sigma_est * 0.3, (h, w, 3))
        self.img[y0:y1, x0:x1] = patch
        return method

    def _blank_source(self, box):
        """Find an ink-free paper patch of the same size nearby (clone-stamp tool)."""
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        hh = 80
        for dxx, dyy in [(w + 30, 0), (w + 60, 0), (-(w + 30), 0), (w + 120, 0), (0, h + 12), (0, -(h + 12)),
                         (-(w + 80), 0), (w + 200, 0), (0, h + 40)]:
            sx, sy = x0 + dxx, y0 + dyy
            if sx < 2 or sy < hh or sx + w > W - 2 or sy + h > H - 2:
                continue
            if self.inkmask[sy - 2:sy + h + 2, sx - 2:sx + w + 2].any() or self.used[sy:sy + h, sx:sx + w].any():
                continue
            return sx, sy
        return None

    def type_text(self, text, it, x=None, y=None, size=None, bold=None, box=None):
        """Type text with the same font/size/colour; match the scan blur like a careful forger."""
        x = it["x"] if x is None else x
        y = it["y"] if y is None else y
        size = it["size"] if size is None else size
        bold = it["bold"] if bold is None else bold
        tb = _ibox(text_box(text, size, bold, x, y), 3)
        box = tb if box is None else _union(box, tb)
        a = text_alpha(text, size, bold, x, y, box)
        blurred = True                      # a careful forger always softens the text to match the scan
        a = cv2.GaussianBlur(a, (0, 0), self.blur_est)
        x0, y0, x1, y1 = box
        # match darkness by eye: choose ink so the darkest strokes look like the reference text
        bg = self.img[y0:y1, x0:x1].reshape(-1, 3)
        a_hi = float(np.percentile(a[a > 0.05], 95)) if (a > 0.05).any() else 1.0
        paper = np.median(bg, axis=0)
        ink = paper - (paper - self.dark_ref) / max(a_hi, 0.3)
        ink = np.clip(ink, 0, 255)
        self.img[y0:y1, x0:x1] = self.img[y0:y1, x0:x1] * (1 - a[..., None]) + ink * a[..., None]
        return box, blurred

    def mark(self, box):
        x0, y0, x1, y1 = box
        self.mask[y0:y1, x0:x1] = 255
        self.used[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = True

    # -- techniques
    def retype(self, it, new, note=""):
        lay = self.layout[it["id"]]
        old_box = _ibox(lay["bbox"], 3)
        self.dark_ref = ink_color(self.orig, _ibox(lay["bbox"], 1))
        new_box = _ibox(text_box(new, it["size"], it["bold"], it["x"], it["y"]), 3)
        box = _union(old_box, new_box)
        method = self.r.choices(["flat_noise", "flat", "clone", "inpaint"], [0.35, 0.25, 0.25, 0.15])[0]
        used = self.fill(box, method)
        box, blurred = self.type_text(new, it, box=box)
        self.mark(box)
        self.edits.append(dict(technique="retype", field=it["field"], row=it["row"], col=it["col"], old=lay["text"],
                               new=new, box=box, fill=used, blur_matched=blurred, note=note))

    def copy_move(self, it, pos, src_it, src_pos):
        """Copy one character cell from src_it[src_pos] over it[pos]."""
        L, Ls = self.layout[it["id"]], self.layout[src_it["id"]]
        tx0, tx1 = L["edges"][pos], L["edges"][pos + 1]
        sx0, sx1 = Ls["edges"][src_pos], Ls["edges"][src_pos + 1]
        dxx, dyy = int(round(tx0 - sx0)), int(round(L["top"] - Ls["top"]))
        bx0, bx1 = int(np.floor(sx0 + 0.25)), int(np.ceil(sx1 - 0.25))
        by0, by1 = int(np.floor(Ls["top"])) - 1, int(np.ceil(Ls["bottom"])) + 1
        src = self.orig[by0:by1, bx0:bx1].astype(np.float32)
        box = [bx0 + dxx, by0 + dyy, bx1 + dxx, by1 + dyy]
        self.img[box[1]:box[3], box[0]:box[2]] = src
        self.mark(box)
        old = L["text"]
        new = old[:pos] + Ls["text"][src_pos] + old[pos + 1:]
        self.edits.append(dict(technique="copy_move", field=it["field"], row=it["row"], col=it["col"], old=old, new=new,
                               box=box, source_box=[bx0, by0, bx1, by1], source_field=src_it["field"] or src_it["kind"]))
        return new

    def splice(self, it, donor_img, donor_layout, donor_item):
        lay, dl = self.layout[it["id"]], donor_layout[donor_item["id"]]
        # the donor's field may sit on another table row: move it onto the target's row before pasting
        dx, dy = int(round(it["x"] - donor_item["x"])), int(round(it["y"] - donor_item["y"]))
        db = dl["bbox"]
        box = _union(_ibox(lay["bbox"], 4), _ibox([db[0] + dx, db[1] + dy, db[2] + dx, db[3] + dy], 4))
        x0, y0, x1, y1 = box
        sx0, sy0 = max(0, x0 - dx), max(0, y0 - dy)
        x1, y1 = x0 + min(x1 - x0, W - sx0), y0 + min(y1 - y0, H - sy0)
        box = [x0, y0, x1, y1]
        patch = donor_img[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)].astype(np.float32)
        src_box = [sx0, sy0, sx0 + (x1 - x0), sy0 + (y1 - y0)]
        gain = paper_color(self.orig, box) / np.maximum(paper_color(donor_img, src_box), 1)    # colour-match the paper
        self.img[y0:y1, x0:x1] = np.clip(patch * gain, 0, 255)
        self.mark(box)
        self.edits.append(dict(technique="splice", field=it["field"], row=it["row"], col=it["col"], old=lay["text"],
                               new=dl["text"], box=box))

    def erase(self, items, label):
        box = None
        for it in items:
            b = _ibox(self.layout[it["id"]]["bbox"], 3)
            box = b if box is None else _union(box, b)
        method = self.r.choices(["flat_noise", "flat", "clone", "inpaint"], [0.35, 0.2, 0.25, 0.2])[0]
        used = self.fill(box, method)
        self.mark(box)
        self.edits.append(dict(technique="erase", field=items[0]["field"], row=items[0]["row"], col=items[0]["col"],
                               old=" | ".join(self.layout[i["id"]]["text"] for i in items), new="", box=box, fill=used,
                               note=label))

    def insert(self, slot, text, ref_it):
        self.dark_ref = ink_color(self.orig, _ibox(self.layout[ref_it["id"]]["bbox"], 1))
        box, blurred = self.type_text(text, ref_it, x=slot["x"], y=slot["y"], size=slot["size"], bold=slot["bold"])
        self.mark(box)
        self.edits.append(dict(technique="insert", field="inserted_text", row=None, col=None, old="", new=text,
                               box=box, blur_matched=blurred))

    def result(self):
        return np.clip(np.round(self.img), 0, 255).astype(np.uint8)

# ----------------------------------------------------------------------------- choosing what to forge
def _bump_number(r, s):
    """A believable new value for a number (marks 64 -> 84, amount 1296 -> 1896 ...)."""
    if not s.isdigit():
        return s
    v = int(s)
    for _ in range(20):
        if len(s) <= 2:
            nv = min(99, v + r.randint(8, 35)) if v < 90 else v - r.randint(10, 30)
        else:
            k = r.randrange(len(s) - 1)                 # change one significant digit
            digits = list(s)
            digits[k] = str((int(digits[k]) + r.randint(1, 8)) % 10)
            if digits[0] == "0":
                digits[0] = "1"
            nv = int("".join(digits))
        if str(nv) != s:
            return str(nv)
    return str(v + 1)


def new_value(r, doc, it, rr):
    f = it["field"] or ""
    t = it["text"]
    if f == "total" and doc.doc_type == "marksheet":
        return str(min(495, int(t) + r.randint(15, 60)))
    if f.startswith(("marks:", "amount:", "price:")) or f == "total":
        return _bump_number(r, t)
    if f.startswith("qty:"):
        return str(min(9, int(t) + r.randint(1, 4)))
    if f == "percentage":
        v = float(t.rstrip("%"))
        return f"{min(99.0, v + r.uniform(4, 15)):.2f}%"
    if f in ("name",):
        while True:
            n = rname(rr)
            if n != t:
                return n
    if f in ("roll", "cert_id", "invoice_no", "student_id", "application_id"):
        pre, num = t.split("-")
        return f"{pre}-{_bump_number(r, num)}"
    if f in ("date", "valid_until"):
        d, m, y = t.split("/")
        return f"{d}/{m}/{int(y) + r.randint(1, 4)}" if f == "valid_until" else f"{r.randint(1, 28):02d}/{m}/{y}"
    if f == "result":
        return "PASS" if t == "FAIL" else "PASS*"
    if f == "grade":
        return "A+" if t != "A+" else "O"
    if f == "status":
        return "Approved"
    if f == "payment":
        return "Paid" if t != "Paid" else "Paid in full"
    if f in ("department", "course"):
        pool = DEPTS if f == "department" else COURSES
        return r.choice([p for p in pool if p != t])
    return t + "*"


def retype_targets(doc):
    return [it for it in doc.items if it["kind"] == "value" and it["field"] and it["field"] != "email"]


def dependents(doc, it, new, forger, r):
    """A 'smart' forger also fixes the totals so that the arithmetic still works (50%)."""
    f = it["field"]
    if r.random() > 0.5:
        return
    if doc.doc_type == "marksheet" and f.startswith("marks:"):
        marks = [int(forger_value(forger, doc.by_field(f"marks:{s}"))) for s in doc.facts["subjects"]]
        tot = sum(marks)
        forger.retype(doc.by_field("total"), str(tot), note="total updated to match")
        forger.retype(doc.by_field("percentage"), f"{tot / 5:.2f}%", note="percentage updated to match")
    elif doc.doc_type == "invoice" and f.split(":")[0] in ("qty", "price", "amount"):
        nm = f.split(":")[1]
        q = int(forger_value(forger, doc.by_field(f"qty:{nm}")))
        p = int(forger_value(forger, doc.by_field(f"price:{nm}")))
        if f.split(":")[0] != "amount":
            forger.retype(doc.by_field(f"amount:{nm}"), str(q * p), note="amount updated to match")
        tot = sum(int(forger_value(forger, doc.by_field(f"amount:{rw[0]}"))) for rw in doc.facts["rows"])
        forger.retype(doc.by_field("total"), str(tot), note="total updated to match")


def forger_value(forger, it):
    v = it["text"]
    for e in forger.edits:
        if e["field"] == it["field"] and e["technique"] != "erase":
            v = e["new"]
    return v


def digit_sources(doc, layout, it, pos):
    """Same-style characters elsewhere on the page that differ from it[pos] (for copy-move)."""
    cur = layout[it["id"]]["text"][pos]
    out = []
    for o in doc.items:
        if o["id"] == it["id"] or o["size"] != it["size"] or o["bold"] != it["bold"] or o["color"] != it["color"]:
            continue
        for j, ch in enumerate(layout[o["id"]]["text"]):
            if ch.isdigit() and ch != cur:
                out.append((o, j))
    return out


def check_consistency(doc, vals):
    """Do the printed numbers still add up?  vals: field -> current printed text (None = erased)."""
    try:
        if doc.doc_type == "marksheet":
            marks = [int(vals[f"marks:{s}"]) for s in doc.facts["subjects"]]
            tot = int(vals["total"])
            pct = float(vals["percentage"].rstrip("%"))
            return bool(sum(marks) == tot and abs(tot / 5 - pct) < 0.011)
        if doc.doc_type == "invoice":
            ok, s = True, 0
            for nm, *_ in doc.facts["rows"]:
                if vals.get(f"amount:{nm}") is None:
                    continue
                q, p, a = int(vals[f"qty:{nm}"]), int(vals[f"price:{nm}"]), int(vals[f"amount:{nm}"])
                ok &= (q * p == a)
                s += a
            return bool(ok and s == int(vals["total"]))
    except (ValueError, KeyError, TypeError):
        return False
    return True

# ----------------------------------------------------------------------------- one genuine/forged pair
def make_pair(pair_id, doc_type, template_id, seed, technique=None, want_oracle=False):
    r = random.Random(seed)
    doc = build_document(doc_type, template_id, seed, force_remark=(technique == "erase"))
    p = random_scan_params(r)
    noise_seed = r.randrange(1 << 30)
    clean, layout = render(doc)
    inkmask = (clean.mean(2) < np.mean(doc.paper) - 12)
    inkmask = cv2.dilate(inkmask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    orig = scan(clean, p, noise_seed)
    fg = Forger(orig, doc, layout, inkmask, p, r)
    technique = technique or r.choices(TECHNIQUES, TECH_P)[0]
    rr = random.Random(seed + 77)

    if technique == "copy_move":
        cands = []
        for it in doc.items:
            if it["kind"] == "value" and it["field"]:
                for pos, ch in enumerate(layout[it["id"]]["text"]):
                    if ch.isdigit() and digit_sources(doc, layout, it, pos):
                        cands.append((it, pos))
        if cands:
            it, pos = r.choice(cands)
            src_it, src_pos = r.choice(digit_sources(doc, layout, it, pos))
            new = fg.copy_move(it, pos, src_it, src_pos)
            if (it["field"] or "").split(":")[0] in ("marks", "qty", "price", "amount"):
                dependents(doc, it, new, fg, r)
        else:
            technique = "retype"

    if technique == "splice":
        targets = [it for it in retype_targets(doc) if it["field"] not in ("percentage",)]
        it = r.choice(targets)
        dseed = r.randrange(1 << 30)
        donor = build_document(doc_type, template_id, dseed)
        dit = donor.by_field(it["field"])
        if dit is None or dit["text"] == it["text"]:
            technique = "retype"
        else:
            dp = random_scan_params(random.Random(dseed))
            dp["noise"] = float(np.clip(p["noise"] * r.uniform(0.6, 1.5), 1.2, 4.2))
            dclean, dlay = render(donor)
            dimg = scan(dclean, dp, dseed + 5)
            fg.splice(it, dimg, dlay, dit)
            if (it["field"] or "").split(":")[0] in ("marks", "qty", "price", "amount"):
                dependents(doc, it, dit["text"], fg, r)

    if technique == "erase":
        remarks = [it for it in doc.items if it["kind"] == "remark"]
        if doc_type == "invoice" and (not remarks or r.random() < 0.4):
            nm = r.choice(doc.facts["rows"])[0]
            row_items = [doc.by_field(f"{k}:{nm}") for k in ("item", "qty", "price", "amount")]
            fg.erase(row_items, f"invoice row '{nm}' removed")
            if r.random() < 0.5:
                tot = sum(rw[3] for rw in doc.facts["rows"] if rw[0] != nm)
                fg.retype(doc.by_field("total"), str(tot), note="total updated to match")
        elif remarks:
            fg.erase([remarks[0]], "remark removed")
        else:
            technique = "retype"

    if technique == "insert":
        slot = r.choice(doc.slots)
        ref = min((it for it in doc.items if it["kind"] in ("value", "label")),
                  key=lambda it: abs(it["y"] - slot["y"]) + 0.01 * abs(it["x"] - slot["x"]))
        fg.insert(slot, r.choice(slot["texts"]), ref)

    if technique == "retype":
        it = r.choice(retype_targets(doc))
        new = new_value(r, doc, it, rr)
        fg.retype(it, new)
        if (it["field"] or "").split(":")[0] in ("marks", "qty", "price", "amount"):
            dependents(doc, it, new, fg, r)

    forged = fg.result()
    # printed values after the forgery -> are the numbers still consistent?
    vals = {it["field"]: it["text"] for it in doc.items if it["field"]}
    for e in fg.edits:
        if e["technique"] == "erase":
            if e["field"].startswith("item:"):
                nm = e["field"].split(":")[1]
                for k in ("item", "qty", "price", "amount"):
                    vals[f"{k}:{nm}"] = None
            else:
                vals[e["field"]] = None
        elif e["field"] in vals:
            vals[e["field"]] = e["new"]
    meta = dict(pair_id=pair_id, doc_type=doc_type, template_id=template_id, seed=seed, technique=technique,
                n_edits=len(fg.edits), edits=fg.edits, scan=p,
                consistent_after=check_consistency(doc, vals))

    oracle = None
    if want_oracle:   # the same document honestly printed with the new values (for the invisibility study)
        ov, removed, extra = {}, set(), []
        for e in fg.edits:
            if e["technique"] == "erase":
                for it in doc.items:
                    if it["field"] == e["field"] or (e["field"].startswith("item:") and it["row"] == e["row"]):
                        removed.add(it["id"])
            elif e["technique"] == "insert":
                slot = next(s for s in doc.slots if e["new"] in s["texts"])
                ref = min((it for it in doc.items if it["kind"] in ("value", "label")),
                          key=lambda it: abs(it["y"] - slot["y"]) + 0.01 * abs(it["x"] - slot["x"]))
                extra.append(dict(id=10_000, text=e["new"], x=slot["x"], y=slot["y"], size=slot["size"],
                                  bold=slot["bold"], color=ref["color"], kind="value", field=None, row=None, col=None))
            else:
                it = doc.by_field(e["field"])
                ov[it["id"]] = e["new"]
        oclean, _ = render(doc, ov, removed, extra)
        oracle = scan(oclean, p, noise_seed)
        meta["oracle_rescan"] = scan(oclean, p, noise_seed + 12345)   # the same honest document scanned again
    return orig, forged, fg.mask, meta, oracle, p["q2"], layout, doc

# ----------------------------------------------------------------------------- whole dataset
def plan(n_pairs, seed):
    r = random.Random(seed)
    jobs = []
    split_templates = {s: [t for t in range(N_TEMPLATES) if split_of_template(t) == s] for s in ("train", "val", "test")}
    n_split = {"train": int(n_pairs * 0.70), "val": int(n_pairs * 0.15)}
    n_split["test"] = n_pairs - n_split["train"] - n_split["val"]
    pid = 0
    for split in ("train", "val", "test"):
        for k in range(n_split[split]):
            doc_type = DOC_TYPES[k % len(DOC_TYPES)]
            tech = TECHNIQUES[int(np.searchsorted(np.cumsum(TECH_P), r.random()))]
            jobs.append(dict(pair_id=pid, split=split, doc_type=doc_type, template_id=r.choice(split_templates[split]),
                             seed=r.randrange(1 << 30), technique=tech, flip=r.random() < 0.5))
            pid += 1
    return jobs


def _save_jpeg(path, img_u8, q):
    cv2.imwrite(path, cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])


def build_job(args):
    job, out = args
    orig, forged, mask, meta, _, q2, _, _ = make_pair(job["pair_id"], job["doc_type"], job["template_id"], job["seed"],
                                                      job["technique"])
    rows = []
    names = ("b", "a") if job["flip"] else ("a", "b")       # file names never reveal which one is fake
    for img, is_forged, nm in ((orig, 0, names[0]), (forged, 1, names[1])):
        fn = f"doc_{job['pair_id']:04d}_{nm}"
        _save_jpeg(os.path.join(out, job["split"], "images", fn + ".jpg"), img, q2)
        m = mask if is_forged else np.zeros_like(mask)
        cv2.imwrite(os.path.join(out, job["split"], "masks", fn + ".png"), m)
        rows.append(dict(filename=fn + ".jpg", split=job["split"], pair_id=job["pair_id"], doc_type=job["doc_type"],
                         template_id=job["template_id"], is_forged=is_forged,
                         technique=meta["technique"] if is_forged else "none",
                         n_edits=meta["n_edits"] if is_forged else 0,
                         edits=json.dumps(meta["edits"]) if is_forged else "[]",
                         consistent=meta["consistent_after"] if is_forged else True,
                         noise_sigma=round(meta["scan"]["noise"], 2), blur=round(meta["scan"]["blur"], 2),
                         jpeg_q1=meta["scan"]["q1"], jpeg_q2=q2, seed=job["seed"]))
    return rows


def generate(out, n_pairs=1000, seed=42, workers=2):
    import pandas as pd
    from multiprocessing import Pool
    for s in ("train", "val", "test"):
        os.makedirs(os.path.join(out, s, "images"), exist_ok=True)
        os.makedirs(os.path.join(out, s, "masks"), exist_ok=True)
    jobs = plan(n_pairs, seed)
    try:
        from tqdm.auto import tqdm
    except ImportError:
        tqdm = lambda x, **k: x
    rows = []
    with Pool(workers) as pool:
        for rr in tqdm(pool.imap(build_job, [(j, out) for j in jobs], chunksize=8), total=len(jobs), desc="pairs"):
            rows += rr
    df = pd.DataFrame(rows).sort_values(["split", "filename"]).reset_index(drop=True)
    df.to_csv(os.path.join(out, "metadata.csv"), index=False)
    return df


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "docuguard_v2_dataset"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    sd = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    df = generate(out, n, sd)
    print(df.groupby(["split", "is_forged"]).size())
    print(df[df.is_forged == 1].technique.value_counts())
