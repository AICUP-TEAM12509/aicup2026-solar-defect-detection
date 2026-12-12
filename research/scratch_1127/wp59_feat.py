"""WP59 (GPT round 12): neighbour-module thermal-pattern residual.  Single-image, label-free, no fitting.
Per frame: module pixels -> percentile rank (palette / span invariant); every module warped to a canonical 24x40 patch
(long axis vertical, orientation fixed by image geometry); reference = per-pixel median of its K nearest SIMILAR
modules (same orientation / size, itself excluded); residual scaled by the neighbours' per-pixel MAD.
Also a frame-wide reference (all similar modules, = old tmpl.py idea) for comparison."""
import numpy as np, cv2

W, H = 24, 40


def geom(pts):
    (cx, cy), (a, b), ang = cv2.minAreaRect(np.asarray(pts, np.float32))
    t = np.deg2rad(ang)
    if a >= b: L, S, th = a, b, t
    else: L, S, th = b, a, t + np.pi / 2
    th = th % np.pi
    if th > 3 * np.pi / 4: th -= np.pi
    return np.array([cx, cy]), L, S, th


def warp(img, c, L, S, th):
    u = np.array([np.cos(th), np.sin(th)]); v = np.array([-np.sin(th), np.cos(th)])
    # rows follow u (long axis), columns follow v
    src = np.float32([c - u * L / 2 - v * S / 2, c - u * L / 2 + v * S / 2, c + u * L / 2 - v * S / 2])
    dst = np.float32([[0, 0], [W - 1, 0], [0, H - 1]])
    M = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if L > H else cv2.INTER_LINEAR, borderValue=np.nan)


def rank_image(T, fg):
    out = np.zeros(T.shape, np.float32); v = T[fg].astype(np.float64)
    if len(v) < 10: return out
    o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(len(v))
    # ties -> mean rank
    sv = v[o]; _, first, cnt = np.unique(sv, return_index=True, return_counts=True)
    mean_r = first + (cnt - 1) / 2; r[o] = np.repeat(mean_r, cnt)
    out[fg] = (r / max(len(v) - 1, 1)).astype(np.float32); return out


def _feat(P, ref, scale):
    D = P - ref; sh = float(np.nanmedian(D)); Z = D / scale; Zc = (D - sh) / scale
    inner = Zc[2:-2, 2:-2]; inner = np.nan_to_num(inner, nan=-9)
    pk = float(inner.max()); a3 = 0.0
    if pk > 3:
        m = (np.nan_to_num(Zc, nan=-9) > 3).astype(np.uint8); n, lab = cv2.connectedComponents(m)
        y, x = np.unravel_index(np.argmax(np.pad(inner, 2, constant_values=-9)), Zc.shape); a3 = float((lab == lab[y, x]).mean())
    return dict(pk=pk, a3=a3, sh=sh, shz=float(sh / np.nanmedian(scale)), p95=float(np.nanpercentile(Zc, 95)),
                pkraw=float(np.nan_to_num(Z[2:-2, 2:-2], nan=-9).max()))


def frame_features(T, fg, polys, K=8, max_dist=4.0, ang_tol=np.deg2rad(12), floor=.02):
    """T: float image (palette index / grey), fg: bool mask of module pixels, polys: list of Nx2 point arrays.
    Returns list of dicts (NaN fields when not enough neighbours)."""
    R = rank_image(T, fg); n = len(polys)
    G = [geom(p) for p in polys]; C = np.array([g[0] for g in G]); Ls = np.array([g[1] for g in G]); Ss = np.array([g[2] for g in G])
    TH = np.array([g[3] for g in G]); A = Ls * Ss
    Rm = np.where(fg, R, np.nan).astype(np.float32)
    PATCH = np.stack([warp(Rm, *g) for g in G]) if n else np.zeros((0, H, W), np.float32)
    rmax = np.array([np.nanmax(p) if np.isfinite(p).any() else np.nan for p in PATCH])
    out = []
    for i in range(n):
        d = np.linalg.norm(C - C[i], axis=1); dth = np.abs((TH - TH[i] + np.pi / 2) % np.pi - np.pi / 2)
        sim = (np.arange(n) != i) & (dth < ang_tol) & (A / A[i] > .6) & (A / A[i] < 1.6)
        nb = np.flatnonzero(sim & (d < max_dist * Ls[i])); nb = nb[np.argsort(d[nb])][:K]
        row = dict(nn=len(nb), rmax=float(rmax[i]), nsim=int(sim.sum()))
        for tag, idx in (("n", nb), ("f", np.flatnonzero(sim))):
            if len(idx) < 3:
                row.update({f"{tag}_{k}": np.nan for k in ("pk", "a3", "sh", "shz", "p95", "pkraw")}); continue
            Q = PATCH[idx]; ref = np.nanmedian(Q, 0)
            Q = np.where((np.nanmean(np.abs(Q - ref), (1, 2)) <= np.nanmean(np.abs(Q[:, ::-1, ::-1] - ref), (1, 2)))[:, None, None], Q, Q[:, ::-1, ::-1])
            ref = np.nanmedian(Q, 0); mad = 1.4826 * np.nanmedian(np.abs(Q - ref), 0)
            scale = np.maximum(np.nan_to_num(mad, nan=1.0), max(floor, float(np.nanmedian(mad))))
            P = PATCH[i]; Pf = P[::-1, ::-1]
            if np.nanmean(np.abs(Pf - ref)) < np.nanmean(np.abs(P - ref)): P = Pf
            row.update({f"{tag}_{k}": v for k, v in _feat(P, ref, scale).items()})
        out.append(row)
    return out
