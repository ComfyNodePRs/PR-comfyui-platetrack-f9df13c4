"""Mask propagation from the reference frame using track data.

Two classical modes:
  * planar - warp the reference mask by ``inv(H_to_ref[i])`` (exact for rigid
    planes; one homography per frame).
  * grid   - a deformation-aware field: LK-track a regular lattice from the
    reference frame to each frame, fit a per-cell similarity, and blend those
    into a smooth dense frame->ref map that ``cv2.remap`` pulls the mask through.
    Falls back to the planar homography per control point where LK loses track,
    so it never does worse than planar on a rigid plane but bends with the
    surface when the subject isn't flat (a face, cloth, a bag).
"""

from __future__ import annotations

import cv2
import numpy as np

from .lk import lk_step
from .types import TrackData


def propagate_mask_planar(mask_ref: np.ndarray, track: TrackData):
    """Warp a reference-frame mask to every frame. Returns list of (H,W) float32 0-1."""
    w, h = track.plate_size
    m = mask_ref.astype(np.float32)
    out = []
    for i in range(track.frame_count):
        if i == track.reference_frame:
            out.append(m.copy())
            continue
        M = np.linalg.inv(track.H_to_ref[i])
        out.append(cv2.warpPerspective(m, M, (w, h), flags=cv2.INTER_LINEAR))
    return out


def _regular_grid(w: int, h: int, g: int):
    """(g+1)x(g+1) lattice of control points covering the frame. Returns pts, n_side."""
    xs = np.linspace(0.0, w - 1.0, g + 1)
    ys = np.linspace(0.0, h - 1.0, g + 1)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
    return pts, g + 1


def _grid_cells(n_side: int):
    """Index quads (TL,TR,BR,BL) into the lattice for each g x g cell."""
    cells = []
    for r in range(n_side - 1):
        for c in range(n_side - 1):
            tl = r * n_side + c
            cells.append([tl, tl + 1, tl + n_side + 1, tl + n_side])
    return cells


def _blend_field(P_src, P_dst, cells, H_src_to_dst, out_hw, coarse=160):
    """Dense map that ``cv2.remap`` needs: output-pixel (src space) -> dst coord.

    Per cell we fit a similarity mapping its ``src`` corners to its ``dst``
    corners, then blend the cells with a Gaussian partition of unity over the
    src-space cell centres. The global homography is folded in with a small
    weight so pixels far from every control point still get a sane value.
    """
    h, w = out_hw
    cw = max(2, min(coarse, w))
    ch = max(2, min(coarse, h))

    Ts, centers = [], []
    for cell in cells:
        src = P_src[cell].astype(np.float32)
        dst = P_dst[cell].astype(np.float32)
        A, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if A is None:
            A, _ = cv2.estimateAffine2D(src, dst, method=cv2.LMEDS)
        if A is None:
            continue
        Ts.append(A.astype(np.float64))
        centers.append(src.mean(axis=0))

    xs = np.linspace(0.0, w - 1.0, cw)
    ys = np.linspace(0.0, h - 1.0, ch)
    gx, gy = np.meshgrid(xs, ys)  # (ch, cw) src-space coords
    flat = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)], axis=0)  # (3, N)

    # Homography baseline (src -> dst) over the coarse grid, small weight.
    hom = cv2.perspectiveTransform(
        np.stack([gx.ravel(), gy.ravel()], axis=1).reshape(-1, 1, 2), H_src_to_dst
    ).reshape(-1, 2).T  # (2, N)
    w0 = 1e-3
    msum = hom * w0
    wsum = np.full(gx.size, w0)

    if Ts:
        span = max(w, h) / max(1, int(np.sqrt(len(cells))))
        two_sigma2 = 2.0 * (0.9 * span) ** 2
        for A, ctr in zip(Ts, centers):
            mapped = A @ flat  # (2, N)
            d2 = (gx.ravel() - ctr[0]) ** 2 + (gy.ravel() - ctr[1]) ** 2
            wt = np.exp(-d2 / two_sigma2)
            msum += mapped * wt
            wsum += wt

    field = (msum / wsum).reshape(2, ch, cw)
    mapx = cv2.resize(field[0].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    mapy = cv2.resize(field[1].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return mapx, mapy


def propagate_mask_grid(mask_ref: np.ndarray, frames, track: TrackData, grid: int = 6):
    """Deformation-aware propagation. Returns (masks list float32 0-1, confidence list).

    ``frames`` are grayscale uint8 at the SAME resolution as ``mask_ref`` (they
    need not match ``track.plate_size`` - the stored homographies are rescaled
    to the frame resolution here, so the caller may work at a track downscale).
    """
    h, w = frames[0].shape[:2]
    ref = track.reference_frame
    m_ref = mask_ref.astype(np.float32)

    pw, ph = track.plate_size
    S = np.diag([w / pw, h / ph, 1.0])
    Si = np.linalg.inv(S)

    P_ref, n_side = _regular_grid(w, h, grid)
    cells = _grid_cells(n_side)
    ref_gray = frames[ref]

    masks, confs = [], []
    for i in range(len(frames)):
        if i == ref:
            masks.append(m_ref.copy())
            confs.append(1.0)
            continue

        H_fi = S @ track.H_to_ref[i] @ Si  # frame-i -> ref, at frame resolution
        P_hom = cv2.perspectiveTransform(
            P_ref.reshape(-1, 1, 2), np.linalg.inv(H_fi)
        ).reshape(-1, 2)

        P_lk, good, _ = lk_step(ref_gray, frames[i], P_ref, fb_thresh=2.0)
        inside = good & (P_lk[:, 0] >= 0) & (P_lk[:, 0] < w) & (P_lk[:, 1] >= 0) & (P_lk[:, 1] < h)
        P_i = np.where(inside[:, None], P_lk, P_hom)

        mapx, mapy = _blend_field(P_i, P_ref, cells, H_fi, (h, w))
        warped = cv2.remap(
            m_ref, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
        )
        masks.append(warped)
        confs.append(round(0.5 * float(inside.mean()) + 0.5 * float(track.confidence[i]), 3))

    return masks, confs
