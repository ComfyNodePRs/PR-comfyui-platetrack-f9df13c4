#!/usr/bin/env python
"""End-to-end integration test against a headless ComfyUI (--cpu).

1. Symlinks this repo into ComfyUI's custom_nodes (if needed).
2. Renders a synthetic ground-truth clip into ComfyUI's input dir (MJPG AVI).
3. Boots ComfyUI, queues a LoadVideo -> PlanarTrack -> Stabilize -> Destabilize
   -> SaveImage workflow via /prompt.
4. Verifies the destabilized output matches the source plate.

Usage: run with the ComfyUI venv python:
    /path/to/ComfyUI/.venv/bin/python scripts/run_headless.py [--comfy /path/to/ComfyUI]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

from synth import make_clip  # noqa: E402

PORT = 8288
N_FRAMES = 16
SIZE = (640, 360)
ROI = dict(roi_x=192, roi_y=100, roi_width=256, roi_height=158)


def api(path, payload=None, timeout=10):
    url = f"http://127.0.0.1:{PORT}{path}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def api_raw(path, timeout=10):
    """Fetch raw bytes + content-type (for the editor's frame route)."""
    url = f"http://127.0.0.1:{PORT}{path}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read(), r.headers.get("Content-Type", "")


def build_prompt(video_name: str) -> dict:
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": video_name}},
        "2": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "3": {
            "class_type": "PlateTrackPlanar",
            "inputs": {
                "images": ["2", 0],
                **ROI,
                "reference_frame": 0,
                "motion_model": "homography",
                "downscale": "1",
                "ecc_refine": True,
                "track_ui": "{}",
            },
        },
        "4": {
            "class_type": "PlateTrackStabilize",
            "inputs": {"images": ["2", 0], "track_data": ["3", 0], "mode": "crop_roi", "padding": 16},
        },
        "5": {
            "class_type": "PlateTrackDestabilize",
            "inputs": {
                "images": ["4", 0],
                "track_data": ["4", 1],
                "feather": 2.0,
                "original_images": ["2", 0],
            },
        },
        "6": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "platetrack_destab"}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["3", 1], "filename_prefix": "platetrack_preview"}},
        "8": {
            "class_type": "PlateTrackExport",
            "inputs": {"track_data": ["3", 0], "format": "platetrack_json", "filename_prefix": "platetrack_test"},
        },
        # M3: deformation-aware grid mask propagation of the tracked ROI mask.
        "9": {
            "class_type": "PlateTrackMaskPropagate",
            "inputs": {
                "track_data": ["3", 0],
                "mask": ["3", 2],
                "mode": "grid",
                "images": ["2", 0],
                "downscale": "1",
                "grid_size": 6,
            },
        },
        "10": {"class_type": "MaskToImage", "inputs": {"mask": ["9", 0]}},
        "11": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "platetrack_grid_mask"}},
        # M4: compositor exports out of the same track.
        "12": {
            "class_type": "PlateTrackExport",
            "inputs": {
                "track_data": ["3", 0],
                "format": "nuke_cornerpin",
                "filename_prefix": "platetrack_test",
                "start_frame": 1,
            },
        },
        "13": {
            "class_type": "PlateTrackExport",
            "inputs": {
                "track_data": ["3", 0],
                "format": "ae_cornerpin",
                "filename_prefix": "platetrack_test",
                "fps": 24.0,
            },
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", default=str(Path.home() / "Projects/ComfyUI"))
    args = ap.parse_args()
    comfy = Path(args.comfy)

    link = comfy / "custom_nodes" / "comfyui-platetrack"
    if not link.exists():
        link.symlink_to(REPO)
        print(f"symlinked {link} -> {REPO}")

    frames, H_gt, _ = make_clip(motion="combined", n_frames=N_FRAMES, size=SIZE)
    video_name = "platetrack_test.avi"
    vw = cv2.VideoWriter(
        str(comfy / "input" / video_name), cv2.VideoWriter_fourcc(*"MJPG"), 24, SIZE
    )
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    vw.release()

    proc = subprocess.Popen(
        [sys.executable, "main.py", "--cpu", "--port", str(PORT)],
        cwd=comfy,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        for _ in range(120):
            time.sleep(2)
            if proc.poll() is not None:
                print(proc.stdout.read()[-4000:])
                sys.exit("ComfyUI exited during startup")
            try:
                api("/system_stats")
                break
            except OSError:
                continue
        else:
            sys.exit("ComfyUI did not come up in 240s")
        print("ComfyUI is up; queueing workflow")

        res = api("/prompt", {"prompt": build_prompt(video_name)})
        if "prompt_id" not in res:
            sys.exit(f"queue failed: {res}")
        pid = res["prompt_id"]

        for _ in range(300):
            time.sleep(2)
            hist = api(f"/history/{pid}")
            if pid in hist:
                break
        else:
            sys.exit("workflow did not finish in 600s")

        entry = hist[pid]
        status = entry.get("status", {})
        if status.get("status_str") != "success":
            print(json.dumps(status, indent=2)[-4000:])
            sys.exit("workflow failed")

        out_dir = comfy / "output"
        destab = sorted(out_dir.glob("platetrack_destab_*.png"))[-N_FRAMES:]
        assert len(destab) == N_FRAMES, f"expected {N_FRAMES} outputs, got {len(destab)}"

        # Round-trip fidelity: destabilized composite vs original plate.
        # MJPG encode + track + double warp: allow a loose bound, but it must
        # be far below the ~40 mean-abs-diff of an unrelated frame pair.
        diffs = []
        for i, p in enumerate(destab):
            got = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            diffs.append(np.abs(got.astype(np.float64) - frames[i].astype(np.float64)).mean())
        print(f"mean abs diff per frame: min {min(diffs):.2f} max {max(diffs):.2f}")
        assert max(diffs) < 8.0, f"destabilized output diverges from plate: {max(diffs):.2f}"

        track_json = sorted(out_dir.glob("platetrack_test*.platetrack.json"))
        assert track_json, "track JSON export missing"

        # M4 exporters: the .nk must be a complete CornerPin2D with one key
        # per frame on each curve; the AE text must carry all four pin blocks.
        nk = (out_dir / "platetrack_test_cornerpin.nk").read_text()
        assert nk.startswith("CornerPin2D {"), "nk export is not a CornerPin2D node"
        curves = re.findall(r"\{curve x1 ([^}]+)\}", nk)
        assert len(curves) == 8, f"expected 8 animated curves (x+y per pin), got {len(curves)}"
        assert all(len(c.split()) == N_FRAMES for c in curves), "nk curve key count != frame count"
        ae = (out_dir / "platetrack_test_ae_keyframes.txt").read_text()
        assert ae.startswith("Adobe After Effects 8.0 Keyframe Data")
        assert ae.count("Effects\tCorner Pin #1\t") == 4, "AE export missing pin blocks"
        assert ae.rstrip().endswith("End of Keyframe Data")
        print("Nuke/AE exports OK: 8 curves x %d keys, 4 AE pin blocks" % N_FRAMES)

        grid_masks = sorted(out_dir.glob("platetrack_grid_mask_*.png"))[-N_FRAMES:]
        assert len(grid_masks) == N_FRAMES, f"expected {N_FRAMES} grid masks, got {len(grid_masks)}"
        # The propagated mask must actually contain the region (not all black).
        gm0 = cv2.imread(str(grid_masks[0]), cv2.IMREAD_GRAYSCALE)
        assert (gm0 > 128).sum() > 500, "grid mask propagation produced an empty mask"
        print(f"grid mask propagation OK: {(gm0 > 128).sum()} px in frame 0")

        # M2 editor route: the tracker (node "3") should have cached scrub
        # frames; the widget fetches them from /platetrack/frame.
        body, ctype = api_raw("/platetrack/frame?node=3&i=0")
        assert ctype == "image/jpeg", f"frame route content-type {ctype!r}"
        assert body[:2] == b"\xff\xd8", "frame route did not return a JPEG"
        try:
            api_raw("/platetrack/frame?node=3&i=99999")
            sys.exit("frame route should 404 past the end of the shot")
        except urllib.error.HTTPError as e:
            assert e.code == 404, f"expected 404, got {e.code}"
        print(f"editor frame route OK: {len(body)} byte JPEG for frame 0")

        print("PASS: headless track -> stabilize -> destabilize -> export -> scrub route")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
