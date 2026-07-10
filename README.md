# comfyui-platetrack

VFX-grade 2D tracking for ComfyUI. Mocha/Nuke-style planar tracking, stabilize →
process → destabilize round-trips, corner-pin compositing, and mask propagation —
built on classical computer vision (OpenCV), so it runs fast on CPU. No GPU needed.

## Why

AI video workflows constantly need tracking: propagate a mask for inpainting, lock
a face for replacement, pin an insert onto a screen. Dedicated trackers (Mocha,
Nuke) are expensive and live outside your graph. PlateTrack puts a production-style
tracker directly into ComfyUI.

## Nodes

| Node | What it does |
|---|---|
| **Planar Track** | Track a textured planar region (wall, screen, sign, face). Outputs `TRACK_DATA`, an annotated preview, and the ROI as a propagated mask. |
| **Point Track (1-4)** | Track 1-4 explicit points; fits translation/similarity/affine/perspective. |
| **Track Stabilize** | Lock the tracked region in place (`crop_roi` gives a tight crop — ideal img2img payload). |
| **Track Destabilize** | Reapply the original motion to processed frames and composite over the plate. |
| **Corner Pin Composite** | Warp an insert (image or per-frame batch) onto the tracked plane, supersampled. |
| **Track to Mask** | Propagate any reference-frame mask along the track. |
| **Track to Transform** | Per-frame x/y/rotation/scale lists to drive other nodes. |
| **Export / Import Track** | Canonical `.platetrack.json` on disk. |

## The killer workflow: stabilized cleanup

```
Load Video ─┬─> Planar Track ──> Track Stabilize (crop_roi) ──> [inpaint / img2img] ──┐
            └──────────────────────────────────────────────> Track Destabilize <─────┘
```

Track a region, stabilize it into a motionless crop, run any generative process on
it, then destabilize: the result is composited back into the moving shot. The
round-trip is exact by construction (both directions use the same stored matrix).

## Install

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/edgarciavfx/comfyui-platetrack
pip install -r comfyui-platetrack/requirements.txt
```

If you already have `opencv-python` (some node packs ship it), skip the pip
install — do **not** install both `opencv-python` and `opencv-python-headless`.

## Tracking quality

- Pyramidal Lucas-Kanade with forward-backward validation, RANSAC/MAGSAC model
  fitting (translation / similarity / affine / homography).
- Every frame is ECC-refined against the *reference* frame, which kills the drift
  that plain frame-to-frame chaining accumulates.
- Per-frame confidence output; the preview quad turns yellow below 0.6 and red
  below 0.3 so drift is findable at a glance.
- Keyframe pins: pinned corners are honored exactly, blended in smoothly, and
  corrections persist forward like a Mocha manual keyframe.

Verified against synthetic ground truth: <0.5 px corner RMS on clean plates,
<1 px closure over a 240-frame loop, >40 dB stabilize round-trip PSNR.

## Correcting a track — the editor widget

Planar Track carries an editor right on the node. After you Queue once:

1. **Scrub** the tracked result on the timeline (drag the playhead, use ◀ ▶, or
   wheel over the strip). The heat-strip is per-frame confidence — green ≥ 0.6,
   yellow ≥ 0.3, red below — so drift is one glance away. The blue tick is the
   reference frame; diamonds are your keyframes.
2. **Pin** a bad frame by dragging any of the four corner handles to where they
   belong. That writes a keyframe (white quad) and dirties the node.
3. **Re-queue.** The tracker re-runs honoring the pin exactly and blending the
   correction into the surrounding frames, and the fix persists forward. That's
   the whole loop — **re-track = re-queue.** *Delete pin* removes a keyframe.

State lives in the node's `track_ui` STRING (hidden behind the editor), so it
saves inside the workflow JSON and restores on reload. You can still hand-author
it if you prefer — corner order is TL, TR, BR, BL in plate pixels:

```json
{"keyframes": {"143": [[512,288],[768,290],[770,470],[510,468]]}}
```

## Tests

The tracking core is pure numpy+OpenCV (no ComfyUI/torch imports):

```bash
pytest tests/            # ground-truth accuracy, drift, round-trip, masks, export
python scripts/run_headless.py   # end-to-end against a headless ComfyUI --cpu
```
