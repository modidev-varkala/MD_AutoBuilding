"""Click-to-outline building extraction (numpy; SciPy used when available).

Pipeline (v2)
-------------
1. Colour model   - roofs are described by *chromaticity* (colour ratios, which stay
                    the same in sun and shade) plus a brightness window learned from
                    the roof around the click, not from the single clicked pixel.
                    This lets one click capture ALL roof facets.
2. Segmentation   - pixels matching the model; shadow gaps stay hard barriers, thin
                    bridges to neighbours/driveways are cut by a morphological
                    opening, holes (chimneys, vents) are filled.
3. Orientation    - building angle found by maximising the alignment of the outline
                    pixels with a rotated pixel grid (edge-histogram sharpness).
4. Regularising   - mask rotated to the building frame, small bumps/notches removed
                    with rectangular opening/closing, outline traced and simplified.
                    Every corner is exactly 90 degrees.
"""
import math

import numpy as np

try:  # optional, only used to speed things up
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover
    _ndi = None


class OutlineError(Exception):
    pass


# ============================================================== array helpers
def _gauss(a, sigma):
    """Gaussian blur of a 2-D or HxWxC float array."""
    if sigma <= 0:
        return a
    if _ndi is not None:
        if a.ndim == 2:
            return _ndi.gaussian_filter(a, sigma, mode='nearest')
        return np.stack([_ndi.gaussian_filter(a[..., i], sigma, mode='nearest')
                         for i in range(a.shape[2])], -1)
    rad = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()

    def conv(arr, axis):
        pad = [(0, 0)] * arr.ndim
        pad[axis] = (rad, rad)
        p = np.pad(arr, pad, mode='edge')
        out = np.zeros(arr.shape, np.float32)
        n = arr.shape[axis]
        for i, wgt in enumerate(k):
            sl = [slice(None)] * arr.ndim
            sl[axis] = slice(i, i + n)
            out += wgt * p[tuple(sl)]
        return out
    a = a.astype(np.float32)
    return conv(conv(a, 0), 1)


def _box_reduce(m, r, op):
    """Erosion (logical_and) / dilation (logical_or) with a (2r+1)x(2r+1) box."""
    if r <= 0:
        return m
    for axis in (1, 0):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(m, pad, mode='constant', constant_values=False)
        n = m.shape[axis]
        acc = None
        for i in range(2 * r + 1):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            v = p[tuple(sl)]
            acc = v.copy() if acc is None else op(acc, v)
        m = acc
    return m


def _erode(m, r):
    return _box_reduce(m, r, np.logical_and)


def _dilate(m, r):
    return _box_reduce(m, r, np.logical_or)


def _open(m, r):
    return _dilate(_erode(m, r), r)


def _close(m, r):
    # pad so closing does not eat into shapes touching the array border
    p = np.pad(m, r + 1, mode='constant', constant_values=False)
    p = _erode(_dilate(p, r), r)
    return p[r + 1:-(r + 1), r + 1:-(r + 1)]


def _grow(seed, allowed):
    cur = seed & allowed
    while True:
        p = np.pad(cur, 1)
        nxt = (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:] | cur) & allowed
        if np.array_equal(nxt, cur):
            return cur
        cur = nxt


def _nearest_true(mask, r, c):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise OutlineError('Nothing selected. Increase the colour tolerance (+ key).')
    i = np.argmin((ys - r) ** 2 + (xs - c) ** 2)
    return int(ys[i]), int(xs[i])


def _component(mask, r, c):
    r, c = _nearest_true(mask, r, c)
    if _ndi is not None:
        lab, _n = _ndi.label(mask)
        return lab == lab[r, c]
    seed = np.zeros_like(mask)
    seed[r, c] = True
    return _grow(seed, mask)


def _fill_holes(mask):
    if _ndi is not None:
        return _ndi.binary_fill_holes(mask)
    border = np.zeros_like(mask)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    bg = _grow(border & ~mask, ~mask)
    return ~bg


# ================================================================ colour model
def _features(rgb):
    """Luminance Y and two brightness-independent chroma channels."""
    f = _gauss(rgb.astype(np.float32), 0.8)
    s = f.sum(axis=2) + 1e-3
    y = s / 3.0
    c1 = (f[..., 0] - f[..., 2]) / s
    c2 = (f[..., 1] - 0.5 * (f[..., 0] + f[..., 2])) / s
    return y, c1, c2


def _model(rgb, seed):
    """Initial colour model around the click: (chroma1, chroma2, brightness)."""
    h, w = rgb.shape[:2]
    sx, sy = int(seed[0]), int(seed[1])
    y, c1, c2 = _features(rgb)
    p = (slice(max(0, sy - 3), sy + 4), slice(max(0, sx - 3), sx + 4))
    r1, r2 = float(np.median(c1[p])), float(np.median(c2[p]))
    rad = int(max(30, 0.26 * min(h, w)))
    yy, xx = np.ogrid[:h, :w]
    near = (yy - sy) ** 2 + (xx - sx) ** 2 <= rad * rad
    cand = near & (np.hypot(c1 - r1, c2 - r2) <= 0.05) & (y >= 0.35 * float(np.median(y[p])))
    if cand.sum() >= 30:
        return (y, c1, c2), (float(np.median(c1[cand])), float(np.median(c2[cand])),
                             float(np.median(y[cand])))
    return (y, c1, c2), (r1, r2, float(np.median(y[p])))


def _classify(feat, ref, tolerance):
    y, c1, c2 = feat
    r1, r2, ry = ref
    tol_c = 0.0012 * tolerance            # chroma radius   (30 -> 0.036)
    hi = math.exp(tolerance / 165.0)      # brightest facet (30 -> x1.20)
    lo = math.exp(-tolerance / 37.5)      # darkest allowed (30 -> x0.45): keeps shadow gaps out
    return (np.hypot(c1 - r1, c2 - r2) <= tol_c) & (y >= lo * ry) & (y <= hi * ry)


def _segment(rgb, seed, tolerance, cut):
    """Boolean roof mask for the roof under `seed` = (x, y).

    The reference colour/brightness is re-estimated from the roof found so far (up to 6 rounds),
    so the result does not depend on which roof facet (sunny/shaded) was clicked.
    """
    sx, sy = int(seed[0]), int(seed[1])
    feat, ref = _model(rgb, seed)
    y, c1, c2 = feat
    ry0 = ref[2]
    mask = None
    for _ in range(6):
        m = _open(_classify(feat, ref, tolerance), cut)
        m = _component(m, sy, sx)
        if mask is not None and int(m.sum()) <= int(mask.sum()) * 1.02:
            mask = m
            break
        mask = m
        ref = (float(np.median(c1[m])), float(np.median(c2[m])),
               float(np.clip(np.percentile(y[m], 60), 0.8 * ry0, 1.3 * ry0)))

    # Very bright, same-colour roof facets (strong sun) are only accepted where they
    # fill narrow gaps INSIDE the roof. They can never spread outwards, so a bright
    # driveway of similar colour next to the building is not captured.
    r1, r2, ry = ref
    lo = math.exp(-tolerance / 37.5)
    bright = (np.hypot(c1 - r1, c2 - r2) <= 0.0012 * tolerance) & (y >= lo * ry) & (y <= 2.2 * ry)
    rad = max(3, int(round(0.04 * math.sqrt(float(mask.sum())))))
    inside = _close(mask, rad)
    m = _open(mask | (inside & bright), cut)
    return _component(m, sy, sx)


# ================================================================== orientation
def _best_angle(mask):
    """Building direction in degrees, in (-45, 45], from outline/grid alignment."""
    ys, xs = np.nonzero(mask & ~_erode(mask, 1))
    if len(xs) < 8:
        return 0.0
    if len(xs) > 6000:
        sel = np.random.RandomState(1).choice(len(xs), 6000, replace=False)
        xs, ys = xs[sel], ys[sel]
    px, py = xs - xs.mean(), ys - ys.mean()

    def score(deg):
        a = math.radians(deg)
        u = px * math.cos(a) + py * math.sin(a)
        v = -px * math.sin(a) + py * math.cos(a)
        s = 0.0
        for t in (u, v):
            b = np.floor(t - t.min()).astype(int)
            s += float((np.bincount(b).astype(np.float64) ** 2).sum())
        return s

    best = max((score(d), d) for d in np.arange(-45.0, 45.0, 1.0))[1]
    ang = max((score(d), d) for d in np.arange(best - 1.0, best + 1.0001, 0.1))[1]
    if ang <= -45.0:
        ang += 90.0
    return float(ang)


# ==================================================================== geometry
def _trace(al):
    """Outer boundary of a binary mask as a list of (x, y) grid corners."""
    p = np.pad(al, 1)
    up, dn = p[:-2, 1:-1], p[2:, 1:-1]
    lf, rt = p[1:-1, :-2], p[1:-1, 2:]
    edges = {}

    def add(sel, fn):
        for r, c in zip(*np.nonzero(sel)):
            s, e = fn(int(c), int(r))
            edges.setdefault(s, []).append(e)

    add(al & ~up, lambda c, r: ((c, r), (c + 1, r)))
    add(al & ~rt, lambda c, r: ((c + 1, r), (c + 1, r + 1)))
    add(al & ~dn, lambda c, r: ((c + 1, r + 1), (c, r + 1)))
    add(al & ~lf, lambda c, r: ((c, r + 1), (c, r)))
    if not edges:
        raise OutlineError('Could not trace the outline.')
    start = min(edges)
    path, cur = [start], start
    while edges.get(cur):
        cur = edges[cur].pop()
        if cur == start:
            break
        path.append(cur)
    return path


def _clean(V):
    changed = True
    while changed and len(V) >= 3:
        changed = False
        out = []
        for p in V:
            if not out or out[-1] != p:
                out.append(p)
        if len(out) > 1 and out[0] == out[-1]:
            out.pop()
        n = len(out)
        res = []
        for i in range(n):
            a, b, c = out[i - 1], out[i], out[(i + 1) % n]
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross != 0:
                res.append(b)
        if len(res) != len(V):
            changed = True
        V = res
    return V


def _simplify(V, min_edge):
    """Collapse orthogonal steps shorter than min_edge; corners stay 90 degrees."""
    V = _clean([list(p) for p in V])
    for _ in range(20000):
        n = len(V)
        if n <= 4:
            break
        best, best_len = None, min_edge
        for i in range(n):
            a, b = V[i], V[(i + 1) % n]
            ln = abs(a[0] - b[0]) + abs(a[1] - b[1])
            if ln < best_len:
                best, best_len = i, ln
        if best is None:
            break
        i, j = best, (best + 1) % n
        a, b = V[i], V[j]
        k = 1 if a[0] == b[0] else 0
        mid = (a[k] + b[k]) / 2.0
        V[(i - 1) % n][k] = mid
        V[(j + 1) % n][k] = mid
        V = _clean([p for idx, p in enumerate(V) if idx not in (i, j)])
        if len(V) < 4:
            return None
    return V if len(V) >= 4 else None


def _rotate_mask(mask, a, cx, cy):
    """Resample `mask` into a frame rotated by angle `a` about (cx, cy).

    aligned[row, col] corresponds to frame coords (u0 + col, v0 + row).
    """
    h, w = mask.shape
    ca, sa = math.cos(a), math.sin(a)
    ys, xs = np.nonzero(mask)
    px, py = xs + 0.5, ys + 0.5
    u = (px - cx) * ca + (py - cy) * sa
    v = -(px - cx) * sa + (py - cy) * ca
    u0, v0 = math.floor(u.min()) - 3, math.floor(v.min()) - 3
    W = int(math.ceil(u.max())) - u0 + 4
    H = int(math.ceil(v.max())) - v0 + 4
    gu, gv = np.meshgrid(u0 + np.arange(W) + 0.5, v0 + np.arange(H) + 0.5)
    ix = np.floor(cx + gu * ca - gv * sa).astype(int)
    iy = np.floor(cy + gu * sa + gv * ca).astype(int)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    al = np.zeros((H, W), bool)
    al[ok] = mask[iy[ok], ix[ok]]
    return al, u0, v0


# ================================================================= main entry
def _build_mask(rgb, seed, tolerance):
    """Roof mask for one tolerance, or OutlineError if it is unusable / leaking."""
    h, w = rgb.shape[:2]
    sx, sy = int(seed[0]), int(seed[1])
    cut = max(1, int(round(min(h, w) / 160.0)))      # cuts thin bridges (3 px at a 500 px window)
    mask = _segment(rgb, (sx, sy), float(tolerance), cut)
    mask = _fill_holes(mask)
    area = int(mask.sum())
    if area < 30:
        raise OutlineError('Selected area is too small. Increase the colour tolerance (+ key).')
    if mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
        raise OutlineError('Selection reaches the edge of the capture window or leaks into '
                           'the surroundings. Decrease tolerance (- key) or zoom out.')
    if area > 0.6 * h * w:
        raise OutlineError('Selection is too large. Decrease the colour tolerance (- key).')
    return mask


def _auto_mask(rgb, seed, tolerance, auto=True):
    """Start at `tolerance`; if `auto`, step it up and keep the largest result that has
    not started to leak (error, or a sudden jump in area = spilled onto ground/neighbour)."""
    mask = _build_mask(rgb, seed, tolerance)
    if not auto:
        return mask
    for step in (8, 16, 24, 32):
        try:
            nxt = _build_mask(rgb, seed, tolerance + step)
        except OutlineError:
            break
        if nxt.sum() > 1.3 * mask.sum():
            break
        if nxt.sum() >= mask.sum():
            mask = nxt
    return mask


def _baseline_angle(p1, p2):
    """Building direction (degrees, in (-45, 45]) given by a wall drawn from p1 to p2."""
    d = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 90.0
    return d - 90.0 if d > 45.0 else d


def _mask_for_wall(rgb, p1, p2, tolerance, auto, flip=False):
    """Roof mask next to the wall p1-p2.

    Both sides of the wall are tried and only plausible roofs are kept (the open-ground side
    usually leaks or fills the window). If both are plausible the smaller one is taken;
    `flip` takes the other one. Returns the mask.
    """
    h, w = rgb.shape[:2]
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 6:
        raise OutlineError('The two points are too close together. Pick two corners of one wall.')
    nx, ny = -dy / length, dx / length
    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
    d = max(6.0, 0.02 * min(h, w))
    t = np.linspace(0.1, 0.9, 40)
    xi = np.clip(np.round(p1[0] + t * dx).astype(int), 0, w - 1)
    yi = np.clip(np.round(p1[1] + t * dy).astype(int), 0, h - 1)
    found, err = [], None
    for side in (1, -1):
        sx, sy = int(round(mx + side * nx * d)), int(round(my + side * ny * d))
        if not (0 <= sx < w and 0 <= sy < h):
            continue
        try:
            m = _auto_mask(rgb, (sx, sy), tolerance, auto)
        except OutlineError as e:
            err = e
            continue
        if _dilate(m, 3)[yi, xi].mean() >= 0.5:      # the roof must really run along the wall
            found.append((int(m.sum()), m))
    if not found:
        raise err or OutlineError('No roof found next to that wall. Pick two corners on the roof '
                                  'edge, or change the tolerance (+ / -).')
    found.sort(key=lambda f: f[0])
    return found[-1][1] if (flip and len(found) > 1) else found[0][1]


def _snap_wall(V, f1, f2, tol):
    """Put the polygon edge that matches the picked wall f1-f2 (frame coords) exactly on it,
    and its two corners on the picked corner points. All corners stay 90 degrees."""
    n = len(V)
    horiz = abs(f2[0] - f1[0]) >= abs(f2[1] - f1[1])
    k, o = (1, 0) if horiz else (0, 1)           # k: across the wall, o: along the wall
    line = (f1[k] + f2[k]) / 2.0
    lo, hi = min(f1[o], f2[o]), max(f1[o], f2[o])
    best, best_score = None, None
    for i in range(n):
        a, b = V[i], V[(i + 1) % n]
        if abs(a[k] - b[k]) > 1e-6:
            continue
        gap = abs(a[k] - line)
        ov = min(max(a[o], b[o]), hi) - max(min(a[o], b[o]), lo)
        if gap <= tol and ov > 0 and (best_score is None or (gap, -ov) < best_score):
            best, best_score = i, (gap, -ov)
    if best is None:
        return V
    i, j = best, (best + 1) % n
    V[i][k] = V[j][k] = line
    # corners -> picked corner points when close enough (their perpendicular neighbours follow)
    lo_pt, hi_pt = sorted((f1, f2), key=lambda p: p[o])
    first, second = (i, j) if V[i][o] <= V[j][o] else (j, i)
    for idx, pt, other in ((first, lo_pt, (first - 1) % n if first == i else (first + 1) % n),
                           (second, hi_pt, (second - 1) % n if second == i else (second + 1) % n)):
        if abs(V[idx][o] - pt[o]) <= tol:
            V[idx][o] = V[other][o] = pt[o]
    return V


def extract_outline(rgb, seed, tolerance=30.0, min_edge=6.0, auto=True, baseline=None, flip=False):
    """rgb: HxWx3 uint8 array. seed: (x, y) pixel of the click (ignored when `baseline` is given).

    baseline: optional ((x1, y1), (x2, y2)) = two corners of ONE wall picked by hand. It fixes
    the exact building direction and the position of that wall; the rest is captured
    automatically. `flip` selects the other side of the wall if the wrong side was taken.

    Returns dict(poly=[(x, y)...], rect=[(x, y)...], angle_deg=float, area_px=int)
    in continuous image pixel coordinates (top-left origin, y down).
    Raises OutlineError with a user-friendly message.
    """
    # 1+2. colour model -> mask; 3. orientation ---------------------------------
    if baseline:
        p1, p2 = baseline
        mask = _mask_for_wall(rgb, p1, p2, float(tolerance), auto, flip)
        deg = _baseline_angle(p1, p2)                 # direction given by the wall
    else:
        mask = _auto_mask(rgb, (int(seed[0]), int(seed[1])), float(tolerance), auto)
        deg = _best_angle(mask)                       # direction measured from the outline
    area = int(mask.sum())
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    ys, xs = np.nonzero(mask)
    cx, cy = float(xs.mean() + 0.5), float(ys.mean() + 0.5)

    # 4. regularise in the building frame ---------------------------------------
    al, u0, v0 = _rotate_mask(mask, a, cx, cy)
    k = max(1, int(round(min_edge / 2.0)))           # rectangular open/close removes bumps < ~min_edge
    al = _close(_open(al, k), k)
    al = _fill_holes(al)
    ry0, rx0 = np.nonzero(al)
    if len(ry0) == 0:
        raise OutlineError('Outline vanished while straightening. Decrease min edge in Settings.')
    al = _component(al, int(ry0.mean()), int(rx0.mean()))
    al = _dilate(al, 1)                              # give back the ~1 px lost to blur/thresholds

    def to_img(pt):
        uu, vv = u0 + pt[0], v0 + pt[1]
        return (cx + uu * ca - vv * sa, cy + uu * sa + vv * ca)

    def to_frame(pt):
        u = (pt[0] - cx) * ca + (pt[1] - cy) * sa
        v = -(pt[0] - cx) * sa + (pt[1] - cy) * ca
        return (u - u0, v - v0)

    ys2, xs2 = np.nonzero(al)
    x0, x1, y0, y1 = int(xs2.min()), int(xs2.max()) + 1, int(ys2.min()), int(ys2.max()) + 1
    rect = [to_img(p) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]

    poly = None
    try:
        V = _simplify(_trace(al), float(min_edge))
        if V and baseline:
            V = _snap_wall([list(p) for p in V], to_frame(baseline[0]), to_frame(baseline[1]),
                           max(3.0, 0.04 * math.sqrt(area)))
        if V:
            poly = [to_img(p) for p in V]
    except OutlineError:
        poly = None
    return {'poly': poly, 'rect': rect, 'angle_deg': deg, 'area_px': area}
