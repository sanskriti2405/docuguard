"""
How invisible are the forgeries?  (numbers for the report / viva)

For each forged test document we re-create the SAME document honestly printed with the new value
(same scanner, same noise pattern) and compare it with the forgery inside the edited area:
  * mean pixel difference (brightness levels out of 255)
  * largest difference in local average brightness (what the eye would notice as a patch)
A difference of a few levels on light paper is below the human just-noticeable difference (about 1-2% contrast).

    python -m docuguard.invisibility DATASET_DIR --n 150 --out results
"""
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from . import generator as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n_pairs", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = {j["pair_id"]: j for j in G.plan(a.n_pairs, a.seed)}
    df = pd.read_csv(os.path.join(a.root, "metadata.csv"))
    te = df[(df.split == "test") & (df.is_forged == 1)].head(a.n)
    rows, crops = [], []
    for r in te.itertuples():
        j = jobs[r.pair_id]
        orig, forged, mask, meta, oracle, q2, _, _ = G.make_pair(j["pair_id"], j["doc_type"], j["template_id"], j["seed"],
                                                                j["technique"], want_oracle=True)
        f2 = G.jpeg(forged, q2)[0]
        o2 = G.jpeg(oracle, q2)[0]
        g_f = cv2.cvtColor(f2, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_o = cv2.cvtColor(o2, cv2.COLOR_RGB2GRAY).astype(np.float32)
        g_b = cv2.cvtColor(G.jpeg(meta["oracle_rescan"], q2)[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
        m = mask > 0
        if m.sum() < 10:
            continue
        mad = float(np.abs(g_f - g_o)[m].mean())
        mad_honest = float(np.abs(g_b - g_o)[m].mean())         # two honest scans of the same document
        lf, lo, lb = (cv2.GaussianBlur(g, (0, 0), 2.5) for g in (g_f, g_o, g_b))
        step = float(np.abs(lf - lo)[m].max())
        step_honest = float(np.abs(lb - lo)[m].max())
        paper = float(np.median(g_o[m]))
        rows.append(dict(technique=meta["technique"], doc_type=r.doc_type, mean_abs_diff=mad, honest_mean_abs_diff=mad_honest,
                         ratio_to_honest=mad / max(mad_honest, 1e-3), max_local_mean_diff=step, honest_local_diff=step_honest,
                         paper_level=paper, contrast_pct=100 * step / max(paper, 1)))
        if len(crops) < 6 and meta["technique"] in ("retype", "copy_move", "splice", "insert", "erase") and \
                meta["technique"] not in [c[2] for c in crops]:
            x0, y0, x1, y1 = meta["edits"][0]["box"]
            cx0, cy0, cx1, cy1 = max(0, x0 - 50), max(0, y0 - 18), min(768, x1 + 50), min(512, y1 + 18)
            o_c = G.jpeg(orig, q2)[0][cy0:cy1, cx0:cx1]
            crops.append((o_c, f2[cy0:cy1, cx0:cx1], meta["technique"], meta["edits"][0]))
    R = pd.DataFrame(rows)
    res = dict(n=len(R),
               honest_rescan_mean_abs_diff_median=round(float(R.honest_mean_abs_diff.median()), 2),
               forgery_vs_honest_ratio_median=round(float(R.ratio_to_honest.median()), 2),
               honest_local_diff_median=round(float(R.honest_local_diff.median()), 2),
               forgery_local_diff_median=round(float(R.max_local_mean_diff.median()), 2),
               mean_abs_diff_median=round(float(R.mean_abs_diff.median()), 2),
               mean_abs_diff_p90=round(float(R.mean_abs_diff.quantile(0.9)), 2),
               local_patch_contrast_pct_median=round(float(R.contrast_pct.median()), 2),
               local_patch_contrast_pct_p90=round(float(R.contrast_pct.quantile(0.9)), 2),
               by_technique=R.groupby("technique")[["mean_abs_diff", "honest_mean_abs_diff", "ratio_to_honest", "contrast_pct"]].median().round(2).to_dict())
    json.dump(res, open(os.path.join(a.out, "invisibility.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
    # figure: original vs forged crops at 4x zoom
    tiles = []
    for o_c, f_c, tech, e in crops:
        z = lambda im: cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        pair = np.hstack([z(o_c), np.full((o_c.shape[0] * 4, 12, 3), 255, np.uint8), z(f_c)])
        lab = np.full((34, pair.shape[1], 3), 255, np.uint8)
        txt = f"{tech}: '{e['old']}' -> '{e['new']}'   (left: genuine scan, right: forgery, 4x zoom)"
        cv2.putText(lab, txt[:110], (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 1, cv2.LINE_AA)
        tiles.append(np.vstack([lab, pair]))
    if tiles:
        wmax = max(t.shape[1] for t in tiles)
        sheet = np.vstack([cv2.copyMakeBorder(t, 0, 16, 0, wmax - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                           for t in tiles])
        cv2.imwrite(os.path.join(a.out, "invisible_forgeries_4x.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
