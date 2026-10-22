"""
DocuGuard analyser - the full pipeline used by the website, the API, training and the notebook.

    from docuguard.analyzer import DocuGuard
    dg = DocuGuard("models")
    report = dg.analyze_file("some_document.jpg")
    print(report["verdict"], report["summary"])
    for f in report["findings"]:
        print(f["title"], "-", f["how"])

Pipeline
  1. CV    forensic channels (noise residuals, JPEG ghosts)                              forensics.py
  2. DL    ForensicUNet (ONNX) -> tampering heatmap                                      model.py
  3. OCR   read every text box, the table and the key fields                             ocr.py
  4. CV    candidates = heatmap areas + every OCR text box; 40+ measurements each,
           compared with the other fields of the same page                               candidates.py, regions.py
  5. ML    gradient boosting scores every candidate ("was this field edited?")           forest.py
           random forest names the technique (retype / copy-move / splice / erase / insert)
  6. Rules arithmetic and date checks                                                    rules.py
  7. ML    page model turns all of this into the final verdict
  8. Words explanation per finding                                                       explain.py
"""
import base64
import io
import json
import os
import time

import cv2
import numpy as np
from PIL import Image

from . import explain, forest
from .candidates import candidate_boxes, candidate_features
from .forensics import compression_map, heat_colors, model_input, noise_level_map, page_jpeg_stats
from .regions import PageStats, find_regions

VERSION = "3.0"
MAX_SIDE = 1600
PAGE_FEATURES = ["c_max", "c_2nd", "c_top3", "c_n50", "c_n30", "u_top150", "u_top1000", "u_n50", "rule_fail",
                 "page_dc", "page_q2", "c_max_unet", "c_max_ocr"]


def _b64(img_rgb, fmt="JPEG", q=90):
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format=fmt, quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def ocr_boxes_of(doc):
    """All text boxes OCR found + all table cells (the places a forger would edit)."""
    if not doc:
        return []
    out = [b["box"] for b in doc["boxes"]]
    if doc.get("table"):
        for row in doc["table"]["rows"]:
            out += [cell["box"] for cell in row["cells"].values() if cell.get("box")]
    return out


def heat_stats(prob):
    flat = np.sort(prob.ravel())
    return dict(u_top150=float(flat[-150:].mean()), u_top1000=float(flat[-1000:].mean()), u_n50=float((prob > 0.5).sum()))


def page_features(hs, cand_p, cand_is_ocr, rule_fail, page_jpeg):
    """Page-level summary used by the final verdict model (same function in training and in the website)."""
    ps = sorted(cand_p, reverse=True) + [0.0, 0.0, 0.0]
    unet = [p for p, o in zip(cand_p, cand_is_ocr) if not o]
    ocr = [p for p, o in zip(cand_p, cand_is_ocr) if o]
    return dict(c_max=ps[0], c_2nd=ps[1], c_top3=float(np.mean(ps[:3])), c_n50=float(sum(p > 0.5 for p in cand_p)),
                c_n30=float(sum(p > 0.3 for p in cand_p)), rule_fail=float(rule_fail),
                page_dc=page_jpeg["page_dc"], page_q2=page_jpeg["page_q2"],
                c_max_unet=max(unet, default=0.0), c_max_ocr=max(ocr, default=0.0), **hs)


class DocuGuard:
    def __init__(self, model_dir="models", torch_model=None, threads=None):
        self.dir = model_dir
        p = lambda n: os.path.join(model_dir, n)
        self.cfg = json.load(open(p("config.json"))) if os.path.exists(p("config.json")) else {}
        self.torch_model = torch_model
        self.sess = None
        if torch_model is None:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads or int(os.environ.get("DOCUGUARD_THREADS", max(1, min(4, os.cpu_count() or 1))))
            self.sess = ort.InferenceSession(p("forensic_unet.onnx"), so, providers=["CPUExecutionProvider"])
        self.cand_model = forest.load(p("candidate.json")) if os.path.exists(p("candidate.json")) else None
        self.technique = forest.load(p("technique.json")) if os.path.exists(p("technique.json")) else None
        self.page_model = forest.load(p("page.json")) if os.path.exists(p("page.json")) else None

    # ------------------------------------------------------------------ deep learning heatmap
    def heatmap(self, rgb):
        x = model_input(rgb)[None]
        if self.torch_model is not None:
            import torch
            with torch.no_grad():
                lg = self.torch_model(torch.from_numpy(x)).numpy()
        else:
            lg = self.sess.run(None, {"forensics": x})[0]
        return 1 / (1 + np.exp(-lg[0, 0]))

    # ------------------------------------------------------------------ candidates
    def candidates(self, rgb, prob, doc, ps=None, page_jpeg=None):
        """Every area that could have been edited, with its measurements and (if trained) its score."""
        ps = ps or PageStats(rgb)
        page_jpeg = page_jpeg or page_jpeg_stats(rgb)
        unet = find_regions(prob, self.cfg.get("proposal_threshold", 0.3), self.cfg.get("min_area", 20))
        unet = sorted(unet, key=lambda b: -float(prob[b[1]:b[3], b[0]:b[2]].max()))[:8]
        boxes = candidate_boxes(unet, ocr_boxes_of(doc), *prob.shape)
        rows = candidate_features(ps, prob, boxes, page_jpeg)
        out = []
        for box, f, src in rows:
            p = float(self.cand_model.predict_proba(f)[1]) if self.cand_model else f["p_max"]
            tech, tconf = "retype", 0.0
            if self.technique and p >= 0.2:
                tp = self.technique.predict_proba(f)
                tech, tconf = self.technique.classes[int(np.argmax(tp))], float(tp.max())
            out.append(dict(box=[int(v) for v in box], feats=f, p=p, technique=tech, technique_p=tconf, source=src))
        return out, ps, page_jpeg

    # ------------------------------------------------------------------ everything
    def analyze(self, rgb, use_ocr=True, images=True):
        t0 = time.time()
        h0, w0 = rgb.shape[:2]
        note = None
        if max(h0, w0) > MAX_SIDE:
            s = MAX_SIDE / max(h0, w0)
            rgb = cv2.resize(rgb, (int(w0 * s), int(h0 * s)), interpolation=cv2.INTER_AREA)
            note = ("The image was shrunk to analyse it; shrinking weakens the invisible traces, so upload the "
                    "original file when possible.")
        prob = self.heatmap(rgb)
        self.last_prob = prob

        doc, checks = None, []
        if use_ocr:
            try:
                from .ocr import read_document
                from .rules import run_rules
                doc = read_document(rgb)
                checks = run_rules(doc)
            except Exception as e:          # OCR is optional - forensics still work without it
                note = (note + " " if note else "") + f"Text reading unavailable ({type(e).__name__})."
                doc = None
        cands, ps, pj = self.candidates(rgb, prob, doc)
        pf = page_features(heat_stats(prob), [c["p"] for c in cands], [c["feats"]["is_ocr"] for c in cands],
                           any(c["status"] == "fail" for c in checks), pj)
        p_page = float(self.page_model.predict_proba(pf)[1]) if self.page_model else pf["c_max"]
        thr = self.cfg.get("page_threshold", 0.5)
        verdict = "TAMPERED" if p_page >= thr else ("NEEDS REVIEW" if p_page >= thr - 0.15 else "GENUINE")
        findings = self.findings(cands, doc, checks, verdict, ps)
        fails = [c for c in checks if c["status"] == "fail"]
        report = dict(
            version=VERSION, verdict=verdict, tamper_probability=round(p_page * 100, 1),
            summary=explain.summary_sentence(verdict, findings, fails), findings=findings,
            checks=self._forensic_checks(cands) + [dict(name=c["name"], status=c["status"], message=c["message"])
                                                   for c in checks],
            document=dict(type=doc["doc_type"] if doc else None,
                          fields=[dict(label=f["label"], value=f["value"]) for f in doc["kv"]] if doc else [],
                          table=dict(columns=doc["table"]["columns"],
                                     rows=[dict(label=r["label"], cells={k: v["text"] for k, v in r["cells"].items()})
                                           for r in doc["table"]["rows"]]) if doc and doc["table"] else None),
            page=dict(width=int(rgb.shape[1]), height=int(rgb.shape[0]), noise_level=round(ps.page_noise, 3),
                      heatmap_peak=round(float(prob.max()) * 100, 1)),
            note=note, seconds=None)
        if images:
            report["images"] = self.render_images(rgb, prob, findings)
        report["seconds"] = round(time.time() - t0, 2)
        return report

    def analyze_file(self, path, **kw):
        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"cannot read image {path}")
        return self.analyze(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), **kw)

    # ------------------------------------------------------------------ findings in words
    def findings(self, cands, doc, checks, verdict, ps):
        from .ocr import context_of
        fthr = self.cfg.get("finding_threshold", 0.5)
        keep = [c for c in cands if c["p"] >= fthr]
        if verdict != "GENUINE" and not keep and cands:
            keep = [max(cands, key=lambda c: c["p"])]
        keep = _merge_overlapping(sorted(keep, key=lambda c: -c["p"]))
        fails = [c for c in checks if c["status"] == "fail"]
        used_rules, seen, out = set(), {}, []
        for c in keep[:6]:
            ctx = context_of(doc, c["box"]) if doc else dict(kind="blank", where="this area", text="", row=None, column=None)
            if ctx["kind"] in ("cell", "field") and ctx["where"] in seen:     # same field twice -> one finding
                f0 = seen[ctx["where"]]
                b = f0["box"]
                f0["box"] = [min(b[0], c["box"][0]), min(b[1], c["box"][1]), max(b[2], c["box"][2]), max(b[3], c["box"][3])]
                continue
            is_copy = c["source"] is not None and c["feats"]["cm_res"] > 0.6 and c["technique"] == "copy_move"
            src_ctx = context_of(doc, c["source"]) if (doc and is_copy) else None
            msgs = []
            for k, ch in enumerate(fails):
                if any(_touch(c["box"], b) for b in ch["boxes"]):
                    msgs.append("Arithmetic check: " + ch["message"])
                    used_rules.add(k)
            out.append(explain.build_finding(len(out) + 1, c["technique"], c["technique_p"], c["p"], c["feats"], ctx,
                                             src_ctx, msgs, c["box"], c["source"] if is_copy else None,
                                             ps.page_noise * 1.25))
            seen[ctx["where"]] = out[-1]
        for k, ch in enumerate(fails):                      # number problems not explained by an area
            if k not in used_rules:
                out.append(dict(id=len(out) + 1, technique="inconsistency", technique_name="Numbers do not add up",
                                technique_confidence=None, confidence=None, title="The printed numbers are inconsistent",
                                what=ch["message"], how="At least one of these values was changed without updating the others.",
                                evidence=[ch["message"]],
                                why_invisible="Each number on its own looks normal; only the arithmetic reveals the change.",
                                field=dict(kind="rule", label=ch["name"], column=None, text=None),
                                box=_rule_box(ch), source_box=None, measurements={}))
        return out

    def _forensic_checks(self, cands):
        bad = [c for c in cands if c["p"] >= self.cfg.get("finding_threshold", 0.5)]
        out = []
        noise_bad = [c for c in bad if c["feats"]["noise_ratio"] < 0.8 or c["feats"]["noise_ratio"] > 1.3
                     or c["feats"]["corr_ratio"] < 0.45]
        out.append(dict(name="noise", status="fail" if noise_bad else "pass",
                        message=f"Scanner noise is NOT uniform: {len(noise_bad)} area(s) have the wrong grain."
                        if noise_bad else "Scanner noise and paper grain are uniform across the page."))
        comp_bad = [c for c in bad if max(c["feats"]["ghost_65"], c["feats"]["ghost_75"], c["feats"]["ghost_85"]) > 1.35]
        out.append(dict(name="compression", status="fail" if comp_bad else "pass",
                        message=f"{len(comp_bad)} area(s) have a different JPEG compression history." if comp_bad
                        else "JPEG compression history is the same everywhere."))
        cm_bad = [c for c in bad if c["feats"]["cm_res"] > 0.6 and c["technique"] == "copy_move"]
        out.append(dict(name="copy_move", status="fail" if cm_bad else "pass",
                        message="Duplicated pixels found (copy-move)." if cm_bad
                        else "No duplicated (copy-pasted) pixel areas found."))
        return out

    # ------------------------------------------------------------------ pictures for the website / app
    def render_images(self, rgb, prob, findings):
        heat = heat_colors(np.clip((prob - 0.2) / 0.8, 0, 1) * 0.75 + 0.25)
        a = np.clip((prob - 0.25) * 1.8, 0, 0.85)[..., None]           # colour only clearly suspicious pixels
        overlay = (rgb * (1 - a) + heat * a).astype(np.uint8)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        grain = np.clip(128 + 14 * (g - cv2.GaussianBlur(g, (0, 0), 1.2)), 0, 255).astype(np.uint8)
        grain_img = cv2.cvtColor(grain, cv2.COLOR_GRAY2RGB)
        nmap, _ = noise_level_map(rgb)
        noise_img = heat_colors(np.abs(np.log2(np.clip(nmap, 0.05, 20))), 0, 1.5)
        cmap = compression_map(rgb)
        comp_img = heat_colors(np.abs(np.log2(np.clip(cmap, 0.05, 20))), 0, 1.5)
        ann = rgb.copy()
        for f in findings:
            if f.get("box") is None:
                continue
            x0, y0, x1, y1 = f["box"]
            cv2.rectangle(ann, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (220, 30, 45), 2)
            cv2.putText(ann, str(f["id"]), (x0 - 3, max(12, y0 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 30, 45), 2,
                        cv2.LINE_AA)
            if f.get("source_box"):
                sx0, sy0, sx1, sy1 = f["source_box"]
                cv2.rectangle(ann, (sx0 - 2, sy0 - 2), (sx1 + 2, sy1 + 2), (240, 140, 0), 2)
                cv2.arrowedLine(ann, ((sx0 + sx1) // 2, (sy0 + sy1) // 2), ((x0 + x1) // 2, (y0 + y1) // 2),
                                (240, 140, 0), 2, tipLength=0.05)
        return dict(original=_b64(rgb), heatmap=_b64(overlay), noise=_b64(noise_img), compression=_b64(comp_img),
                    grain=_b64(grain_img, q=95), annotated=_b64(ann))


def _merge_overlapping(cands):
    """A heatmap area and an OCR box on the same spot are one finding (keep the higher score)."""
    out = []
    for c in cands:
        b = c["box"]
        if any(_iou(b, o["box"]) > 0.3 for o in out):
            continue
        out.append(c)
    return out


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _rule_box(c):
    """A failed row check points at the whole row; a failed total points at the total."""
    if not c["boxes"]:
        return None
    if c["name"].startswith("row:"):
        bs = c["boxes"]
        return [int(min(b[0] for b in bs)), int(min(b[1] for b in bs)), int(max(b[2] for b in bs)), int(max(b[3] for b in bs))]
    return [int(v) for v in c["boxes"][0]]


def _touch(a, b, pad=6):
    return not (a[2] + pad < b[0] or b[2] + pad < a[0] or a[3] + pad < b[1] or b[3] + pad < a[1])
