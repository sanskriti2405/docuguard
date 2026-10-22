"""
Business-logic checks on the text read by OCR.  Each check returns a sentence a non-expert understands.
status: "pass" | "fail" | "skip"
"""
from datetime import datetime

from .ocr import find_kv, norm, to_number


def _check(name, status, message, boxes=()):
    return dict(name=name, status=status, message=message, boxes=[list(map(float, b)) for b in boxes])


def _valid_date(s):
    for fmt in ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            datetime.strptime(s.strip(), fmt)
            return True
        except ValueError:
            pass
    return False


def run_rules(doc):
    checks = []
    dt = doc["doc_type"]
    tb = doc["table"]

    if dt == "invoice" and tb:
        amounts, amount_boxes, n_ok, n_rows = [], [], 0, 0
        for row in tb["rows"]:
            c = row["cells"]
            q, p, a = (to_number(c.get(k, {}).get("text")) for k in ("QTY", "PRICE", "AMOUNT"))
            if a is not None:
                amounts.append(a)
                amount_boxes.append(c["AMOUNT"]["box"])
            if None in (q, p, a):
                continue
            n_rows += 1
            if abs(q * p - a) < 0.5:
                n_ok += 1
            else:
                checks.append(_check(f"row:{row['label']}", "fail",
                                     f"Row '{row['label']}': {q:g} x {p:g} = {q * p:g}, but the printed amount is {a:g}.",
                                     [c["QTY"]["box"], c["PRICE"]["box"], c["AMOUNT"]["box"]]))
        if n_rows:
            if n_ok == n_rows:
                checks.append(_check("rows", "pass", f"All {n_rows} item rows: quantity x price = amount."))
        tot = None
        for ln in doc["lines"]:
            for k, b in enumerate(ln["items"]):
                if norm(b["text"]).startswith("TOTAL") and k + 1 < len(ln["items"]):
                    nb = ln["items"][k + 1]
                    if to_number(nb["text"]) is not None:
                        tot = (to_number(nb["text"]), nb["box"])
        if tot and len(amounts) == len(tb["rows"]) and amounts:
            s = sum(amounts)
            if abs(s - tot[0]) < 0.5:
                checks.append(_check("total", "pass", f"The item amounts add up to the printed TOTAL ({tot[0]:g})."))
            else:
                checks.append(_check("total", "fail",
                                     f"The item amounts add up to {s:g}, but the printed TOTAL is {tot[0]:g} "
                                     f"(difference {tot[0] - s:+g}).", [tot[1]] + amount_boxes))

    if dt == "marksheet" and tb:
        marks, boxes = [], []
        for row in tb["rows"]:
            m = to_number(row["cells"].get("MARKS", {}).get("text"))
            if m is not None:
                marks.append(m)
                boxes.append(row["cells"]["MARKS"]["box"])
                if m > 100:
                    checks.append(_check(f"range:{row['label']}", "fail",
                                         f"'{row['label']}' shows {m:g} marks - more than the maximum of 100.",
                                         [row["cells"]["MARKS"]["box"]]))
        tot, pct = find_kv(doc, "Total"), find_kv(doc, "Percentage")
        complete = len(marks) == len(tb["rows"]) and marks
        if tot and complete and to_number(tot["value"]) is not None:
            t = to_number(tot["value"])
            if abs(sum(marks) - t) < 0.5:
                checks.append(_check("total", "pass", f"The subject marks add up to the printed Total ({t:g})."))
            else:
                checks.append(_check("total", "fail",
                                     f"The subject marks add up to {sum(marks):g}, but the printed Total is {t:g} "
                                     f"(difference {t - sum(marks):+g}).", [tot["box"]] + boxes))
            if pct and to_number(pct["value"]) is not None:
                p = to_number(pct["value"])
                exp = t / len(marks)
                if abs(exp - p) < 0.06:
                    checks.append(_check("percentage", "pass", f"Percentage {p:.2f}% matches Total / {len(marks)} subjects."))
                else:
                    checks.append(_check("percentage", "fail",
                                         f"Total {t:g} over {len(marks)} subjects is {exp:.2f}%, but the printed "
                                         f"percentage is {p:.2f}%.", [pct["box"], tot["box"]]))
        res = find_kv(doc, "Result")
        if res and complete:
            r = norm(res["value"])
            should = "PASS" if min(marks) >= 40 else "FAIL"
            if r.startswith(("PASS", "FAIL")):
                if r.startswith(should):
                    checks.append(_check("result", "pass", f"Result '{res['value']}' agrees with the marks."))
                else:
                    checks.append(_check("result", "fail",
                                         f"Result says '{res['value']}' but the lowest mark is {min(marks):g} "
                                         f"(pass mark 40), so it should be {should}.", [res["box"]]))

    # dates on any document
    for f in doc["kv"]:
        if "DATE" in norm(f["label"]) or "VALID" in norm(f["label"]):
            v = f["value"].replace(" ", "")
            if any(ch.isdigit() for ch in v):
                if _valid_date(v):
                    checks.append(_check(f"date:{f['label']}", "pass", f"'{f['label']}' {v} is a real calendar date."))
                else:
                    checks.append(_check(f"date:{f['label']}", "fail", f"'{f['label']}' {v} is not a valid date.", [f["box"]]))
    return checks
