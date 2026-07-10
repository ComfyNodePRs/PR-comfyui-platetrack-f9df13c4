"""Optional Cutie VOS mask propagation (deep, import-guarded).

Cutie (https://github.com/hkchengrex/Cutie) is a pure-PyTorch video object
segmentation model - no CUDA required, though on CPU expect ~1-3 s/frame at
480p. It is *not* a dependency of the pack: this module lazy-imports it so the
core stays install-free, and the node surfaces a clear "install the optional
extra" message when it is missing.

    pip install -r requirements-optional.txt

Contract mirrors the classical propagators: a reference-frame mask + the frames
in, a per-frame soft mask + confidence out. Because Cutie is a forward VOS, a
mid-shot reference is handled with two passes (forward to the end, then a fresh
pass backward to the start).

NOTE: this wrapper is written against Cutie's documented ``InferenceCore`` API
but is untested on this CPU-only Python 3.14 machine (Cutie is not installed and
has no verified 3.14 wheels). Treat it as best-effort until exercised on a box
that has it.
"""

from __future__ import annotations

import numpy as np


def cutie_available() -> bool:
    try:
        import cutie  # noqa: F401
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def _load_processor(device):
    from cutie.inference.inference_core import InferenceCore
    from cutie.utils.get_default_model import get_default_model

    model = get_default_model()  # downloads weights on first use
    model = model.to(device).eval()
    return InferenceCore(model, cfg=model.cfg), model


def _to_image_tensor(frame_rgb, device):
    import torch

    t = torch.from_numpy(frame_rgb.astype(np.float32) / 255.0)
    return t.permute(2, 0, 1).contiguous().to(device)  # (3,H,W)


def _soft_object_mask(output_prob):
    """Object (foreground) probability channel as a (H,W) float32 0-1 array."""
    import torch

    with torch.no_grad():
        prob = output_prob.detach().float().cpu()
    # (num_objects+1, H, W): channel 0 is background, 1 is our single object.
    obj = prob[1] if prob.shape[0] > 1 else prob[0]
    return obj.numpy().astype(np.float32)


def _run_pass(processor, frames_rgb, order, mask_ref, ref_idx, device):
    import torch

    masks = {}
    confs = {}
    obj_mask = (mask_ref > 0.5).astype(np.int64)
    mask_t = torch.from_numpy(obj_mask).to(device)
    for step, i in enumerate(order):
        img = _to_image_tensor(frames_rgb[i], device)
        with torch.no_grad():
            if i == ref_idx:
                out = processor.step(img, mask_t, objects=[1])
            else:
                out = processor.step(img)
        soft = _soft_object_mask(out)
        masks[i] = soft
        hard = soft > 0.5
        confs[i] = float(soft[hard].mean()) if hard.any() else 0.0
    return masks, confs


def propagate_mask_cutie(mask_ref, frames_rgb, reference_frame: int = 0, device: str = "cpu",
                         progress=None):
    """Propagate ``mask_ref`` across ``frames_rgb`` with Cutie.

    frames_rgb: list of (H,W,3) uint8 RGB frames.
    mask_ref:   (H,W) float 0-1 mask at ``reference_frame``.
    Returns (masks list float32 0-1, confidence list float).
    """
    if not cutie_available():
        raise ImportError(
            "Cutie is not installed. Install the optional extra:\n"
            "  pip install -r requirements-optional.txt\n"
            "or use the classical PlateTrackMaskPropagate node instead."
        )
    n = len(frames_rgb)
    ref = reference_frame
    masks = [None] * n
    confs = [0.0] * n

    # Forward pass: reference -> end.
    proc_f, _ = _load_processor(device)
    fwd_order = list(range(ref, n))
    mf, cf = _run_pass(proc_f, frames_rgb, fwd_order, mask_ref, ref, device)
    for i in fwd_order:
        masks[i], confs[i] = mf[i], cf[i]
        if progress is not None:
            progress()

    # Backward pass: reference -> start (fresh processor, reversed order).
    if ref > 0:
        proc_b, _ = _load_processor(device)
        bwd_order = list(range(ref, -1, -1))
        mb, cb = _run_pass(proc_b, frames_rgb, bwd_order, mask_ref, ref, device)
        for i in range(ref):  # keep the forward result for the ref frame itself
            masks[i], confs[i] = mb[i], cb[i]
            if progress is not None:
                progress()

    return [np.clip(m, 0.0, 1.0) for m in masks], confs
