"""
Classical computer-vision forensics.  Everything here is plain OpenCV/NumPy (no learning).

These maps make INVISIBLE edits measurable:
  * noise residual  - what is left after removing the image content (scanner noise + paper grain).
                      A typed/painted patch is "too clean" or has the wrong kind of grain.
  * JPEG ghost      - re-save the page at several JPEG qualities and see how much each area changes.
                      Areas that were already compressed at that quality barely change; an area pasted
                      in later has a different compression history and changes differently.
All maps are divided by the page's own typical value, so the network and the explanation engine
look for areas that DISAGREE WITH THE REST OF THE SAME PAGE - not for absolute values.
"""
import cv2
import numpy as np

GHOST_Q = (60, 75, 90)
N_CHANNELS = 7          # gray + 3 residuals + 3 ghosts


def to_gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def residuals(gray_u8):
    g = gray_u8.astype(np.float32)
    r1 = g - cv2.medianBlur(gray_u8, 3).astype(np.float32)                     # median residual
    r2 = cv2.filter2D(g, -1, np.array([[-1, 2, -1]], np.float32) / 2)          # horizontal 2nd derivative
    r3 = cv2.filter2D(g, -1, np.array([[-1], [2], [-1]], np.float32) / 2)      # vertical 2nd derivative
    return r1, r2, r3


def _robust_scale(x):
    return float(np.median(np.abs(x - np.median(x))) * 1.4826) + 1e-3


def jpeg_roundtrip_gray(rgb, q):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY).astype(np.float32)


def ghost(rgb, gray_f, q, k=8):
    d = np.abs(gray_f - jpeg_roundtrip_gray(rgb, q))
    return cv2.blur(d, (k, k))


def model_input(rgb):
    """(7, H, W) float32 tensor for the U-Net."""
    gray = to_gray(rgb)
    gf = gray.astype(np.float32)
    ch = [gf / 255.0 - 0.5]
    for r in residuals(gray):
        ch.append(np.clip(r / _robust_scale(r), -6, 6) / 3.0)
    for q in GHOST_Q:
        gh = ghost(rgb, gf, q)
        ch.append(np.clip(np.log2((gh + 0.05) / (np.median(gh) + 0.05)), -3, 3) / 1.5)
    return np.stack(ch).astype(np.float32)


# ------------------------------------------------------------------ maps for the website / explanations
def ink_mask(gray_u8):
    """Text, lines and pictures (dark compared with the local paper)."""
    paper = cv2.medianBlur(gray_u8, 31).astype(np.int16)
    ink = (paper - gray_u8.astype(np.int16)) > 18
    return cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0


def noise_level_map(rgb, k=15):
    """Local scanner-noise strength on PAPER pixels, relative to the page (1.0 = normal)."""
    gray = to_gray(rgb)
    r1 = residuals(gray)[0]
    paper = (~ink_mask(gray)).astype(np.float32)
    num = cv2.boxFilter(np.abs(r1) * paper, -1, (k, k), normalize=False)
    den = cv2.boxFilter(paper, -1, (k, k), normalize=False)
    local = num / np.maximum(den, 1.0)
    valid = den > (k * k * 0.25)
    page = float(np.median(local[valid])) if valid.any() else float(np.median(local)) + 1e-3
    out = local / max(page, 1e-3)
    out[~valid] = 1.0
    return out, page


def compression_map(rgb):
    """JPEG-ghost inconsistency: how differently each area reacts to re-compression (1.0 = like the page)."""
    gray = to_gray(rgb)
    gf = gray.astype(np.float32)
    paper = (~ink_mask(gray)).astype(np.float32)
    best, best_var = None, -1
    for q in (55, 65, 75, 85):
        d = np.abs(gf - jpeg_roundtrip_gray(rgb, q))
        num = cv2.boxFilter(d * paper, -1, (15, 15), normalize=False)
        den = cv2.boxFilter(paper, -1, (15, 15), normalize=False)
        loc = num / np.maximum(den, 1.0)
        ok = den > 50
        rel = loc / (np.median(loc[ok]) + 1e-3) if ok.any() else loc
        v = float(np.var(np.clip(rel[ok], 0, 4))) if ok.any() else 0
        if v > best_var:
            best, best_var = np.where(ok, rel, 1.0), v
    return best


def heat_colors(x, lo=0.0, hi=1.0):
    """Turn a 0..1 map into an RGB heat image."""
    v = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.cvtColor(cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def page_jpeg_stats(rgb):
    """JPEG history of the whole page from its 'ghost curve': re-save at qualities 50..98 and measure the change.
    The deepest dip is the last save quality (Q2); an earlier, smaller dip means the page was saved twice (Q1).
    Tells the ML models how much the compression evidence can be trusted for this page."""
    gray = to_gray(rgb)
    gf = gray.astype(np.float32)
    paper = ~ink_mask(gray)
    qs = list(range(50, 99, 2))
    curve = np.array([float(np.abs(gf - jpeg_roundtrip_gray(rgb, q))[paper].mean()) for q in qs])
    k2 = int(np.argmin(curve))
    q2 = qs[k2]
    depth, q1 = 0.0, 0
    for k in range(1, k2 - 1):                       # earlier local minima = traces of a first save
        if curve[k] < curve[k - 1] and curve[k] < curve[k + 1]:
            d = (min(curve[k - 1], curve[k + 1]) - curve[k]) / (curve[k] + 1e-3)
            if d > depth:
                depth, q1 = float(d), qs[k]
    return dict(page_q2=float(q2), page_dc=depth, page_q1=float(q1), page_curve_min=float(curve[k2]),
                page_curve_slope=float(curve[max(0, k2 - 5)] - curve[k2]))
