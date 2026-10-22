"""
Final evaluation on the held-out TEST split (template designs never seen in training).

    python -m docuguard.evaluate DATASET_DIR --models models --out results

Reports
  * document verdict: accuracy, precision, recall, F1, ROC-AUC, confusion matrix
  * recall per forgery technique, accuracy per document type, false alarms
  * localisation: pixel F1 / IoU of the heatmap, and "did a finding land on the real edit?"
  * explanation quality: correct technique named? correct field named?
  * arithmetic checks: how many inconsistent forgeries they caught, false alarms on genuine documents

Robustness study (--launder): every test image is first re-compressed at a LOW JPEG quality (60-80, like re-sharing
through a messaging app) before it is analysed. This washes out much of the evidence; the numbers are reported
separately as a known limitation.
"""
import argparse
import json
import os
import re
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from .analyzer import DocuGuard


def _norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="results")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--launder", action="store_true", help="re-compress every image at JPEG quality 60-80 first")
    a = ap.parse_args()
    tag = a.split + ("_laundered" if a.launder else "")
    os.makedirs(a.out, exist_ok=True)
    dg = DocuGuard(a.models)
    df = pd.read_csv(os.path.join(a.root, "metadata.csv"))
    te = df[df.split == a.split].reset_index(drop=True)
    if a.limit:
        te = te.head(a.limit)
    rows, t0 = [], time.time()
    pix_tp = pix_fp = pix_fn = 0
    ious = []
    for n, r in enumerate(te.itertuples()):
        path = os.path.join(a.root, r.split, "images", r.filename)
        if a.launder:
            q = 60 + (r.pair_id * 7 + r.is_forged * 3) % 21          # fixed quality per image, 60..80
            ok, buf = cv2.imencode(".jpg", cv2.imread(path), [cv2.IMWRITE_JPEG_QUALITY, q])
            rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            rep = dg.analyze(rgb, images=False)
        else:
            rep = dg.analyze_file(path, images=False)
        prob = dg.last_prob
        mask = cv2.imread(os.path.join(a.root, r.split, "masks", r.filename.replace(".jpg", ".png")), 0) > 127
        edits = json.loads(r.edits)
        rec = dict(filename=r.filename, doc_type=r.doc_type, technique=r.technique, is_forged=r.is_forged,
                   consistent=r.consistent, p=rep["tamper_probability"] / 100, verdict=rep["verdict"],
                   n_findings=len(rep["findings"]), rule_fail=any(c["status"] == "fail" for c in rep["checks"]
                                                                  if c["name"] not in ("noise", "compression", "copy_move")),
                   seconds=rep["seconds"])
        if r.is_forged:
            pm = prob > 0.5
            tp, fp, fn = int((pm & mask).sum()), int((pm & ~mask).sum()), int((~pm & mask).sum())
            pix_tp += tp; pix_fp += fp; pix_fn += fn
            ious.append(tp / max(1, tp + fp + fn))
            boxes = [f for f in rep["findings"] if f.get("box")]
            hit_any = False
            e0 = edits[0]
            match = None
            for e in edits:
                for f in boxes:
                    if _overlap(f["box"], e["box"]) > 0:
                        hit_any = True
                        if e is e0 and match is None:
                            match = f
            rec["located"] = hit_any
            rec["tech_pred"] = match["technique"] if match else None
            rec["tech_ok"] = (match is not None and match["technique"] == e0["technique"])
            # field naming: compare the row / column the explanation names with the ground truth
            if match and e0["technique"] in ("retype", "copy_move", "splice") and e0.get("row"):
                fl = match["field"]
                named = _norm(fl.get("label")) + "|" + _norm(fl.get("column"))
                gt_row = _norm(e0["row"])
                ok_row = gt_row and (gt_row in named or named.split("|")[0] in gt_row and len(named.split("|")[0]) > 2)
                ok_col = (not e0.get("col")) or _norm(e0["col"]) == _norm(fl.get("column"))
                rec["field_ok"] = bool(ok_row and ok_col)
                rec["value_read"] = _norm(fl.get("text")) == _norm(e0["new"])
            if any(e["technique"] == "copy_move" for e in edits):
                rec["copy_source_found"] = any(f.get("source_box") for f in boxes)
        rows.append(rec)
        if n % 50 == 0:
            print(f"  {n}/{len(te)}  {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, f"{tag}_predictions.csv"), index=False)
    thr = float(dg.cfg.get("page_threshold", 0.5))          # chosen on the validation split, never on test
    y, p = R.is_forged.values, R.p.values
    pred = (p >= thr).astype(int)
    F = R[R.is_forged == 1]
    G = R[R.is_forged == 0]
    res = dict(
        split=tag, n_documents=len(R),
        document_accuracy=accuracy_score(y, pred), precision=precision_score(y, pred), recall=recall_score(y, pred),
        f1=f1_score(y, pred), roc_auc=roc_auc_score(y, p),
        confusion_matrix_TN_FP_FN_TP=confusion_matrix(y, pred).ravel().tolist(),
        threshold=thr, false_alarm_rate=float((G.p >= thr).mean()),
        recall_by_technique=F.assign(ok=F.p >= thr).groupby("technique").ok.mean().round(3).to_dict(),
        accuracy_by_doc_type=R.assign(ok=(R.p >= thr) == (R.is_forged == 1)).groupby("doc_type").ok.mean().round(3).to_dict(),
        pixel_f1=2 * pix_tp / max(1, 2 * pix_tp + pix_fp + pix_fn), pixel_iou_mean=float(np.mean(ious)),
        finding_on_real_edit=float(F.located.mean()),
        technique_named_correctly=float(F[F.tech_pred.notna()].tech_ok.mean()),
        technique_confusion=pd.crosstab(F[F.tech_pred.notna()].technique, F[F.tech_pred.notna()].tech_pred).to_dict(),
        field_named_correctly=float(F.field_ok.dropna().mean()) if "field_ok" in F else None,
        changed_value_read_correctly=float(F.value_read.dropna().mean()) if "value_read" in F else None,
        copy_source_found=float(F.copy_source_found.dropna().mean()) if "copy_source_found" in F else None,
        arithmetic_caught_inconsistent=float(F[F.consistent == False].rule_fail.mean()) if (F.consistent == False).any() else None,  # noqa: E712
        arithmetic_false_alarms_on_genuine=float(G.rule_fail.mean()),
        seconds_per_document=float(R.seconds.mean()),
    )
    res = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}
    json.dump(res, open(os.path.join(a.out, f"{tag}_results.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = confusion_matrix(y, pred)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(cm, cmap="Purples")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16, color="black" if cm[i, j] < cm.max() * .6 else "white")
        ax.set_xticks([0, 1], ["Genuine", "Tampered"]); ax.set_yticks([0, 1], ["Genuine", "Tampered"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"DocuGuard - {tag.replace('_', ' ')} set")
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"{tag}_confusion_matrix.png"), dpi=130)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
