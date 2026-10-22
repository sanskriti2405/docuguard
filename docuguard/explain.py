"""
Plain-language explanations: WHAT was tampered, HOW it was done, the EVIDENCE, and WHY you can't see it.
Pure text templates driven by measured numbers - no black box, every sentence can be traced to a number.
"""

TECH = {
    "retype": dict(name="Cover-and-retype",
                   how="The original value was painted over with paper colour and new text was typed on top in the "
                       "same font, size and colour as the rest of the document."),
    "copy_move": dict(name="Copy-move",
                      how="A character was copied from another place on this same document and pasted over the "
                          "original character, changing the value."),
    "splice": dict(name="Splice from another document",
                   how="This patch was cut out of a different scanned document (same design) and pasted here, then "
                       "its colour was adjusted to match the paper."),
    "erase": dict(name="Erasure",
                  how="Something that was printed here was removed by painting over it with paper-coloured pixels."),
    "insert": dict(name="Text insertion",
                   how="New text was typed into an empty part of the page. It was not there when the document was scanned."),
}


def _pct(x):
    return f"{abs(x) * 100:.0f}%"


def title_for(tech, ctx):
    k = ctx["kind"]
    if tech == "erase":
        return f"Something was erased near {ctx['where'].replace('a blank area just below/next to ', '')}" \
            if k == "blank" else f"Content was erased in {ctx['where']}"
    if tech == "insert":
        return f"Text '{ctx['text']}' was added" if ctx.get("text") else "Text was added to the page"
    if k == "cell":
        return f"{ctx['column'].title()} of '{ctx['row']}' was changed"
    if k == "field":
        return f"'{ctx['row']}' was changed"
    if k == "text":
        return f"Text '{ctx['text']}' was altered"
    return "An area of the page was altered"


def what_for(tech, ctx):
    if ctx["kind"] == "cell":
        s = f"The {ctx['column'].lower()} in the '{ctx['row']}' row, which now reads '{ctx['text']}'."
    elif ctx["kind"] == "field":
        s = f"The '{ctx['row']}' field, which now reads '{ctx['text']}'."
    elif ctx["kind"] == "text":
        s = f"The text '{ctx['text']}'."
    else:
        s = f"{ctx['where'][0].upper() + ctx['where'][1:]} - it looks like empty paper now."
    return s


def evidence_for(f, src_ctx, rule_msgs, tech=None):
    ev = []
    nr, cr, tr = f["noise_ratio"], f["corr_ratio"], f["texture_ratio"]
    gh = max(f["ghost_65"], f["ghost_75"], f["ghost_85"])
    if nr < 0.8:
        ev.append(f"Scanner noise here is {_pct(1 - nr)} weaker than on the rest of the page - the area is 'too clean' "
                  f"to have been scanned together with the page.")
    elif nr > 1.3:
        ev.append(f"Scanner noise here is {_pct(nr - 1)} stronger than on the rest of the page - it came from a "
                  f"different scan or was added by an editing tool.")
    if 0.8 <= nr <= 1.3 and cr < 0.45:
        ev.append("The grain looks like computer-generated random noise, not the scanner's own grain pattern "
                  f"(grain correlation only {cr:.2f}x the page's) - someone added noise to hide the edit.")
    if tr < 0.55:
        ev.append(f"The fine paper texture (fibres) is {_pct(1 - tr)} weaker than elsewhere - the paper here was repainted.")
    if gh > 1.35:
        ev.append(f"It reacts {gh:.1f}x more strongly to JPEG re-compression than the rest of the page, so its "
                  f"compression history is different: it was edited and saved after the page was scanned.")
    elif min(f["ghost_65"], f["ghost_75"]) < 0.7:
        ev.append("It reacts much less to JPEG re-compression than the rest of the page - a different compression history.")
    if f["cm_res"] > 0.6 and src_ctx and tech == "copy_move":
        ev.append(f"Its pixels, including the noise grains, match {src_ctx['where']} almost exactly "
                  f"({f['cm_res'] * 100:.0f}% noise match) - the same pixels appear twice on the page.")
    if f["sharp_ratio"] > 1.2:
        ev.append(f"Text edges are {_pct(f['sharp_ratio'] - 1)} sharper than the other printed text.")
    elif f["sharp_ratio"] < 0.82 and f["ink_frac"] > 0.05:
        ev.append(f"Text edges are {_pct(1 - f['sharp_ratio'])} softer than the other printed text.")
    if f["color_shift"] > 2.5:
        ev.append(f"The paper colour is slightly different from the paper around it (colour difference {f['color_shift']:.1f}).")
    ev += rule_msgs
    ev.append(f"The deep-learning heatmap marks this area with {f['p_max'] * 100:.0f}% tampering probability.")
    return ev


def why_invisible(tech, f, page_noise_levels):
    lv = max(0.5, page_noise_levels)
    if tech in ("retype", "insert"):
        return (f"Same font, size, colour and position as the real printing. The only difference is the scanner grain, "
                f"about {lv:.1f} brightness levels out of 255 - far below what the eye can notice.")
    if tech == "copy_move":
        return "The pasted character is a real character from this very page, so its shape, colour and grain look perfect."
    if tech == "splice":
        return ("It is a piece of a genuine scan of the same document design, so the font and layout match exactly and "
                "its colour was matched to the paper.")
    if tech == "erase":
        return (f"The area was filled with paper-coloured pixels; on screen it simply looks like empty paper. The "
                f"difference is in grain and texture of about {lv:.1f} brightness levels.")
    return "The change is smaller than what the human eye can detect."


def build_finding(i, tech, tech_p, conf, f, ctx, src_ctx, rule_msgs, box, src_box, page_noise_levels):
    t = TECH.get(tech, TECH["retype"])
    return dict(
        id=i, technique=tech, technique_name=t["name"], technique_confidence=round(float(tech_p) * 100, 1),
        confidence=round(float(conf) * 100, 1), title=title_for(tech, ctx), what=what_for(tech, ctx), how=t["how"],
        evidence=evidence_for(f, src_ctx, rule_msgs, tech), why_invisible=why_invisible(tech, f, page_noise_levels),
        field=dict(kind=ctx["kind"], label=ctx.get("row"), column=ctx.get("column"), text=ctx.get("text")),
        box=[int(v) for v in box], source_box=[int(v) for v in src_box] if src_box is not None else None,
        measurements={k: round(float(v), 3) for k, v in f.items()})


def summary_sentence(verdict, findings, fails):
    if verdict == "GENUINE":
        return ("No signs of tampering: the scanner noise, paper texture and compression history are consistent "
                "across the whole page" + (" and the numbers add up." if not fails else "."))
    parts = []
    for f in findings:
        t = f["title"][0].lower() + f["title"][1:]
        if t not in parts:
            parts.append(t)
    parts = parts[:3]
    if not parts and fails:
        return "The numbers printed on this document do not add up - at least one value was changed."
    s = "This document was edited after it was scanned: " + "; ".join(parts) + "."
    return s[0].upper() + s[1:]
