"""
Train the machine-learning stages on top of the trained U-Net.

    python -m docuguard.train_ml DATASET_DIR --models models

For every training and validation page it computes: the U-Net heatmap, OCR text boxes, every candidate area
(heatmap areas + text boxes) with its measurements, and the arithmetic checks.  Then it trains:

  candidate.json  gradient boosting: "was this area edited?"           (train pages)
  technique.json  random forest: retype / copy_move / splice / erase / insert   (edited areas of train pages)
  page.json       gradient boosting: final verdict from the page summary
                  (trained on OUT-OF-FOLD candidate scores of the train pages, so it sees realistic scores)
  config.json     thresholds
and prints validation accuracy.  The test split is not used here.
"""
import argparse
import json
import os
import pickle
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from .analyzer import PAGE_FEATURES, DocuGuard, heat_stats, page_features
from .candidates import CAND_FEATURES
from .forest import forest_to_json, gbm_to_json, logreg_to_json

_dg = None


def label_box(box, mask, edits):
    """Ground truth for a candidate: tampered if it overlaps an edit enough; technique of that edit."""
    x0, y0, x1, y1 = box
    area = max(1, (x1 - x0) * (y1 - y0))
    cov = float((mask[y0:y1, x0:x1] > 0).sum()) / area
    best, tech = 0.0, "none"
    for e in edits:
        ex0, ey0, ex1, ey1 = e["box"]
        ix = max(0, min(x1, ex1) - max(x0, ex0)); iy = max(0, min(y1, ey1) - max(y0, ey0))
        ov = ix * iy / max(1, (ex1 - ex0) * (ey1 - ey0))
        if ov > best:
            best, tech = ov, e["technique"]
    t = cov >= 0.15 or best >= 0.3
    return int(t), (tech if t else "none")


def _page(args):
    """Everything about one page (runs in a worker process)."""
    root, models, split, fn, is_forged, edits, ocr_cache = args
    global _dg
    if _dg is None:
        _dg = DocuGuard(models, threads=1)
        _dg.cand_model = _dg.technique = _dg.page_model = None          # raw measurements only
    rgb = cv2.cvtColor(cv2.imread(os.path.join(root, split, "images", fn)), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(os.path.join(root, split, "masks", fn.replace(".jpg", ".png")), 0)
    prob = _dg.heatmap(rgb)
    cached = os.path.join(ocr_cache, fn.replace(".jpg", ".pkl")) if ocr_cache else None
    if cached and os.path.exists(cached):
        c = pickle.load(open(cached, "rb"))
        doc, checks = c["doc"], c["checks"]
    else:
        from .ocr import read_document
        from .rules import run_rules
        doc = read_document(rgb)
        checks = run_rules(doc)
    cands, _, pj = _dg.candidates(rgb, prob, doc)
    edits = json.loads(edits)
    rows = []
    for c in cands:
        y, tech = label_box(c["box"], mask, edits)
        rows.append(dict(filename=fn, y=y, technique=tech, **c["feats"]))
    page = dict(filename=fn, split=split, is_forged=is_forged,
                rule_fail=float(any(ch["status"] == "fail" for ch in checks)), **heat_stats(prob), **pj)
    return rows, page


def collect(root, models, df, ocr_cache, workers):
    from multiprocessing import Pool
    jobs = [(root, models, r.split, r.filename, r.is_forged, r.edits, ocr_cache) for r in df.itertuples()]
    C, P, t0 = [], [], time.time()
    with Pool(workers) as pool:
        for n, (rows, page) in enumerate(pool.imap(_page, jobs, chunksize=4)):
            C += rows; P.append(page)
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)} pages  {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(C), pd.DataFrame(P)


def page_table(C, P, prob_col):
    rows = []
    for page in P.itertuples():
        cc = C[C.filename == page.filename]
        pf = page_features(dict(u_top150=page.u_top150, u_top1000=page.u_top1000, u_n50=page.u_n50),
                           cc[prob_col].tolist(), cc.is_ocr.tolist(), page.rule_fail,
                           dict(page_dc=page.page_dc, page_q2=page.page_q2))
        rows.append(dict(filename=page.filename, is_forged=page.is_forged, **pf))
    return pd.DataFrame(rows)


def cand_model():
    return GradientBoostingClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                      min_samples_leaf=20, init="zero", random_state=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--models", default="models")
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--ocr_cache", default="", help="optional folder with cached OCR results (speeds up re-runs)")
    ap.add_argument("--save_tables", default="", help="optional folder to save the candidate tables (CSV)")
    ap.add_argument("--load_tables", default="", help="re-use candidate tables saved earlier (skips measuring)")
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.root, "metadata.csv"))
    cfg = dict(proposal_threshold=0.3, min_area=20)
    json.dump(cfg, open(os.path.join(a.models, "config.json"), "w"))

    if a.load_tables:
        Ct, Pt, Cv, Pv = [pd.read_csv(os.path.join(a.load_tables, n + ".csv"))
                          for n in ("cands_train", "pages_train", "cands_val", "pages_val")]
    else:
        print("measuring candidates on train pages ...", flush=True)
        Ct, Pt = collect(a.root, a.models, df[df.split == "train"], a.ocr_cache, a.workers)
        print("measuring candidates on validation pages ...", flush=True)
        Cv, Pv = collect(a.root, a.models, df[df.split == "val"], a.ocr_cache, a.workers)
    if a.save_tables:
        os.makedirs(a.save_tables, exist_ok=True)
        for n, t in (("cands_train", Ct), ("pages_train", Pt), ("cands_val", Cv), ("pages_val", Pv)):
            t.to_csv(os.path.join(a.save_tables, n + ".csv"), index=False)
    print(f"candidates: train {len(Ct)} ({int(Ct.y.sum())} edited), val {len(Cv)} ({int(Cv.y.sum())} edited)", flush=True)

    # ---- 1. candidate model, with out-of-fold scores for the train pages
    X, y, grp = Ct[CAND_FEATURES].values, Ct.y.values, Ct.filename.values
    w = np.where(y == 1, 8.0, 1.0)
    oof = np.zeros(len(Ct))
    for k, (tr, te) in enumerate(GroupKFold(5).split(X, y, grp)):
        oof[te] = cand_model().fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
        print(f"  candidate model fold {k + 1}/5", flush=True)
    Ct["p"] = oof
    cm = cand_model().fit(X, y, sample_weight=w)
    Cv["p"] = cm.predict_proba(Cv[CAND_FEATURES].values)[:, 1]
    print("candidate AUC: train(out-of-fold) %.3f  val %.3f" % (roc_auc_score(y, oof), roc_auc_score(Cv.y, Cv.p)))

    # ---- 2. technique classifier on edited areas
    T = Ct[Ct.y == 1]
    tm = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=2, class_weight="balanced",
                                random_state=0, n_jobs=-1).fit(T[CAND_FEATURES].values, T.technique.values)
    Tv = Cv[Cv.y == 1]
    print("technique accuracy on validation edits: %.3f" % (tm.predict(Tv[CAND_FEATURES].values) == Tv.technique.values).mean())

    # ---- 3. page verdict model (logistic regression) on out-of-fold page summaries of the train pages;
    #         its decision threshold is chosen on the validation pages
    Gt, Gv = page_table(Ct, Pt, "p"), page_table(Cv, Pv, "p")
    mu, sd = Gt[PAGE_FEATURES].mean().values, Gt[PAGE_FEATURES].std().values + 1e-6
    pm = LogisticRegression(C=1.0, max_iter=5000).fit((Gt[PAGE_FEATURES].values - mu) / sd, Gt.is_forged.values)
    pv = pm.predict_proba((Gv[PAGE_FEATURES].values - mu) / sd)[:, 1]
    ths = np.linspace(0.3, 0.7, 41)
    thr = float(ths[int(np.argmax([accuracy_score(Gv.is_forged, pv >= t) for t in ths]))])
    print("VALIDATION: page AUC %.3f | accuracy %.3f at threshold %.2f (accuracy at 0.50: %.3f)"
          % (roc_auc_score(Gv.is_forged, pv), accuracy_score(Gv.is_forged, pv >= thr), thr,
             accuracy_score(Gv.is_forged, pv >= 0.5)))

    # finding threshold: candidate score above which an area is reported (chosen on train out-of-fold)
    fths = np.linspace(0.3, 0.8, 26)
    f1 = [((Ct.p >= t) & (Ct.y == 1)).sum() * 2 / max(1, (Ct.p >= t).sum() + Ct.y.sum()) for t in fths]
    cfg.update(page_threshold=round(thr, 3), finding_threshold=round(float(fths[int(np.argmax(f1))]), 2),
               val_page_auc=round(float(roc_auc_score(Gv.is_forged, pv)), 4),
               val_accuracy=round(float(accuracy_score(Gv.is_forged, pv >= thr)), 4))
    json.dump(gbm_to_json(cm, CAND_FEATURES), open(os.path.join(a.models, "candidate.json"), "w"))
    json.dump(forest_to_json(tm, CAND_FEATURES, tm.classes_), open(os.path.join(a.models, "technique.json"), "w"))
    json.dump(logreg_to_json(pm, PAGE_FEATURES, mu, sd), open(os.path.join(a.models, "page.json"), "w"))
    json.dump(cfg, open(os.path.join(a.models, "config.json"), "w"), indent=1)
    print("saved candidate.json, technique.json, page.json, config.json:", cfg, flush=True)


if __name__ == "__main__":
    main()
