"""
Region evidence: turn each suspicious area into numbers a person can understand.

For every region the U-Net flags we measure (all relative to the SAME page):
  noise_ratio      scanner noise inside the region / on the rest of the page  (retyped text is too clean)
  texture_ratio    fine paper grain (fibres) inside / page
  corr_ratio       how 'smooth' the noise is (real sensor noise is slightly correlated, added noise is not)
  ghost_*          reaction to JPEG re-compression at 5 qualities, inside / page  (compression history)
  sharp_ratio      edge sharpness of the text inside / text on the page
  color_shift      paper colour difference to the surrounding paper
  cm_res, cm_gray  copy-move: best match of the region's pixels / noise pattern elsewhere on the page
These numbers feed a small ML model (random forest) that decides "really tampered?" and "which technique?",
and they are quoted in the plain-language explanation.
"""
import cv2
import numpy as np

from .forensics import ink_mask, jpeg_roundtrip_gray

GQ = (55, 65, 75, 85, 95)
FEATURES = ["area", "w", "h", "aspect", "p_mean", "p_max", "ink_frac", "noise_ratio", "noise_ratio_ring",
            "texture_ratio", "corr_ratio", "ghost_55", "ghost_65", "ghost_75", "ghost_85", "ghost_95",
            "ghost_ring_75", "sharp_ratio", "color_shift", "cm_res", "cm_gray", "flat_frac"]
# page context added for every region (where does this area stand compared with the page and the other areas?)
CONTEXT = ["page_q2", "page_dc", "page_q1", "page_noise", "u_score", "n_regs", "rank", "p_gap", "p_max_page"]
FEATURES_V2 = FEATURES + CONTEXT


class PageStats:
    """Everything computed once per page and reused for every region."""

    def __init__(self, rgb):
        self.rgb = rgb
        self.gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        self.gf = self.gray.astype(np.float32)
        self.ink = ink_mask(self.gray)
        self.near_ink = cv2.dilate(self.ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        self.paper = ~self.near_ink                          # clean paper, away from text edges
        self.rn = self.gf - cv2.GaussianBlur(self.gf, (0, 0), 1.2)       # fine noise (high-pass)
        self.absr = np.minimum(np.abs(self.rn), 12)
        self.tex = np.abs(cv2.GaussianBlur(self.gf, (0, 0), 1.5) - cv2.GaussianBlur(self.gf, (0, 0), 4.0))
        self.ghost = {q: np.abs(self.gf - jpeg_roundtrip_gray(rgb, q)) for q in GQ}
        gx, gy = cv2.Sobel(self.gf, cv2.CV_32F, 1, 0), cv2.Sobel(self.gf, cv2.CV_32F, 0, 1)
        self.grad = np.hypot(gx, gy)
        pp = self.paper
        self.page_noise = float(self.absr[pp].mean()) + 1e-3
        self.indep_diff = 2 * float(self.rn[pp].std()) * 2 / np.sqrt(np.pi) * 0.7 + 1e-3   # E|n1-n2| incl. edges
        self.page_tex = float(self.tex[pp].mean()) + 1e-3
        self.page_corr = abs(self._corr(None)) + 1e-3
        self.page_ghost = {q: float(self.ghost[q][pp].mean()) + 1e-3 for q in GQ}
        edges = self.ink & (self.grad > 60)
        self.page_sharp = float(np.median(self.grad[edges])) if edges.any() else 100.0
        self.lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        self.flat = (self.absr < 0.35) & pp

    def _corr(self, box):
        r = self.rn if box is None else self.rn[box[1]:box[3], box[0]:box[2]]
        m = self.paper if box is None else self.paper[box[1]:box[3], box[0]:box[2]]
        a, b = r[:, :-1], r[:, 1:]
        mm = m[:, :-1] & m[:, 1:]
        if mm.sum() < 30:
            return 0.0
        a, b = a[mm], b[mm]
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).mean() / (a.std() * b.std() + 1e-6))


def _ring(box, shape, pad=6):
    x0, y0, x1, y1 = box
    H, W = shape
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    m = np.zeros(shape, bool)
    m[Y0:Y1, X0:X1] = True
    m[y0:y1, x0:x1] = False
    return m


def copy_move_search(ps, box):
    """Does the content of `box` appear elsewhere on the page WITH THE SAME NOISE? (exact pixel copy)
    Real repeated characters look alike but their paper noise is independent; a copied patch carries
    the very same noise grains.  Returns (noise-pattern NCC, gray NCC, source box)."""
    x0, y0, x1, y1 = box
    h, w = y1 - y0, x1 - x0
    if h < 8 or w < 5:
        return 0.0, 0.0, None
    if h > 60 or w * h > 12000:                     # copied characters/values are small; skip big areas
        return 0.0, 0.0, None
    hh = min(h, 40)
    ww = int(min(w, max(6, round(hh * 0.5))))       # about one character wide
    best = (0.0, 0.0, None)
    G, R = ps.gf, ps.rn
    ys = list(range(y0, y1 - hh + 1, max(1, hh // 2)))
    xs = list(range(x0, x1 - ww + 1, 2))
    if len(ys) * len(xs) > 24:                      # at most 24 windows per region
        xs = xs[::int(np.ceil(len(ys) * len(xs) / 24))]
    for yy in ys:
        for xx in xs:
            tg = G[yy:yy + hh, xx:xx + ww]
            if tg.std() < 8:                       # blank paper: nothing distinctive to match
                continue
            res = cv2.matchTemplate(G, tg, cv2.TM_CCOEFF_NORMED)
            res[max(0, yy - hh):yy + hh, max(0, xx - ww):xx + ww] = -1
            flat = res.ravel()
            k = min(6, flat.size)
            idx = np.argpartition(flat, -k)[-k:]
            tr = R[yy:yy + hh, xx:xx + ww]
            for j in idx:
                sg = float(flat[j])
                if sg < 0.75:
                    continue
                my, mx = divmod(int(j), res.shape[1])
                cr = R[my:my + hh, mx:mx + ww]
                # two honest scans of the same character differ by two independent noise patterns;
                # a copied patch differs only by the final re-compression -> much smaller difference
                d = float(np.abs(tr - cr).mean()) / ps.indep_diff
                sr = float(np.clip(1.0 - d, -1, 1))
                if sr > best[0]:
                    best = (sr, sg, [int(mx - (xx - x0)), int(my - (yy - y0)), int(mx - (xx - x0) + w), int(my - (yy - y0) + h)])
    return best


def region_features(ps, box, prob=None, copy_search=True):
    x0, y0, x1, y1 = box
    H, W = ps.gray.shape
    sl = (slice(y0, y1), slice(x0, x1))
    area = (x1 - x0) * (y1 - y0)
    pin = ps.paper[sl]
    ring = _ring(box, (H, W)) & ps.paper
    f = {}
    f["area"], f["w"], f["h"] = area, x1 - x0, y1 - y0
    f["aspect"] = (x1 - x0) / max(1, y1 - y0)
    f["p_mean"] = float(prob[sl].mean()) if prob is not None else 0.0
    f["p_max"] = float(prob[sl].max()) if prob is not None else 0.0
    f["ink_frac"] = float(ps.ink[sl].mean())
    n_in = float(ps.absr[sl][pin].mean()) if pin.sum() > 10 else ps.page_noise
    f["noise_ratio"] = n_in / ps.page_noise
    n_ring = float(ps.absr[ring].mean()) if ring.sum() > 10 else ps.page_noise
    f["noise_ratio_ring"] = n_in / max(n_ring, 1e-3)
    f["texture_ratio"] = (float(ps.tex[sl][pin].mean()) if pin.sum() > 10 else ps.page_tex) / ps.page_tex
    f["corr_ratio"] = ps._corr(box) / ps.page_corr
    for q in GQ:
        g_in = float(ps.ghost[q][sl][pin].mean()) if pin.sum() > 10 else ps.page_ghost[q]
        f[f"ghost_{q}"] = g_in / ps.page_ghost[q]
    g_ring = float(ps.ghost[75][ring].mean()) if ring.sum() > 10 else ps.page_ghost[75]
    f["ghost_ring_75"] = (float(ps.ghost[75][sl][pin].mean()) if pin.sum() > 10 else g_ring) / max(g_ring, 1e-3)
    edges = ps.ink[sl] & (ps.grad[sl] > 60)
    f["sharp_ratio"] = (float(np.median(ps.grad[sl][edges])) / ps.page_sharp) if edges.sum() > 5 else 1.0
    if pin.sum() > 10 and ring.sum() > 10:
        f["color_shift"] = float(np.linalg.norm(np.median(ps.lab[sl][pin], 0) - np.median(ps.lab[ring], 0)))
    else:
        f["color_shift"] = 0.0
    sr, sg, src = copy_move_search(ps, box) if copy_search else (0.0, 0.0, None)
    f["cm_res"], f["cm_gray"] = sr, sg
    f["flat_frac"] = float(ps.flat[sl].mean() / max(ps.flat.mean(), 1e-3))
    return f, src


def find_regions(prob, thr=0.5, min_area=25, pad=2):
    """Connected areas of the heatmap above `thr` -> boxes (x0, y0, x1, y1)."""
    m = (prob > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    H, W = prob.shape
    out = []
    for k in range(1, n):
        x, y, w, h, a = st[k]
        if a < min_area or w * h > 0.2 * H * W:       # page-sized blobs are not a localised edit
            continue
        out.append([max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)])
    return out
