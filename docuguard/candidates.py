"""
Field-level candidates: every area that COULD have been edited, compared with the rest of its page.

Candidates = areas the U-Net flags  +  every text box found by OCR (forgers edit printed values).
Each candidate gets the 22 region measurements, extra heatmap statistics, and page-relative z-scores
("how unusual is this field compared with the other fields of the same document?").
"""
import numpy as np

from .regions import FEATURES, region_features

Z_FEATS = ["noise_ratio", "texture_ratio", "corr_ratio", "ghost_65", "ghost_75", "ghost_85", "sharp_ratio",
           "p_mean", "p_max", "p_top", "color_shift", "flat_frac"]
PAGE_CONTEXT = ["page_q2", "page_dc", "page_q1", "page_noise", "u_score"]
CAND_FEATURES = FEATURES + ["p_top", "p_ring", "is_ocr", "n_cand"] + [f"z_{k}" for k in Z_FEATS] + \
    [f"rank_{k}" for k in ("p_max", "p_top", "ghost_75", "noise_ratio")] + PAGE_CONTEXT


def _iou_frac(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def candidate_boxes(unet_boxes, ocr_boxes, H, W):
    """U-Net regions first; OCR text boxes that are not already covered by one of them."""
    out = [(list(map(int, b)), 0) for b in unet_boxes]
    for b in ocr_boxes:
        x0, y0, x1, y1 = b
        bb = [max(0, int(x0) - 3), max(0, int(y0) - 3), min(W, int(np.ceil(x1)) + 3), min(H, int(np.ceil(y1)) + 3)]
        if bb[2] - bb[0] < 6 or bb[3] - bb[1] < 6 or (bb[2] - bb[0]) * (bb[3] - bb[1]) > 0.15 * H * W:
            continue
        if any(_iou_frac(bb, u) > 0.6 for u, k in out if k == 0):
            continue
        out.append((bb, 1))
    return out


def candidate_features(ps, prob, cands, page_jpeg, copy_search_pmin=0.12):
    """Features for every candidate box; ps = regions.PageStats of the page, prob = U-Net heatmap,
    page_jpeg = forensics.page_jpeg_stats(rgb) (how many times / how strongly the page was compressed)."""
    rows = []
    u = float(np.sort(prob.ravel())[-150:].mean())
    H, W = prob.shape
    for box, is_ocr in cands:
        x0, y0, x1, y1 = box
        p = prob[y0:y1, x0:x1]
        pmax = float(p.max()) if p.size else 0.0
        f, src = region_features(ps, box, prob, copy_search=(pmax >= copy_search_pmin))
        flat = np.sort(p.ravel())[::-1]
        f["p_top"] = float(flat[:max(1, len(flat) // 5)].mean()) if flat.size else 0.0
        X0, Y0, X1, Y1 = max(0, x0 - 8), max(0, y0 - 8), min(W, x1 + 8), min(H, y1 + 8)
        ring = prob[Y0:Y1, X0:X1].copy()
        ring[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = np.nan
        f["p_ring"] = float(np.nanmean(ring)) if np.isfinite(ring).any() else 0.0
        f["is_ocr"] = float(is_ocr)
        rows.append((box, f, src))
    n = len(rows)
    if n:
        M = {k: np.array([r[1][k] for r in rows], float) for k in Z_FEATS}
        for k in Z_FEATS:
            v = M[k]
            med = np.median(v); mad = np.median(np.abs(v - med)) + 1e-3
            for j, r in enumerate(rows):
                r[1][f"z_{k}"] = float((v[j] - med) / mad)
        for k in ("p_max", "p_top", "ghost_75", "noise_ratio"):
            order = np.argsort(np.argsort(-M[k]))
            for j, r in enumerate(rows):
                r[1][f"rank_{k}"] = float(order[j]) / max(1, n - 1)
    for r in rows:
        r[1]["n_cand"] = float(n)
        r[1].update(page_q2=page_jpeg["page_q2"], page_dc=page_jpeg["page_dc"], page_q1=page_jpeg["page_q1"],
                    page_noise=ps.page_noise, u_score=u)
    return rows
