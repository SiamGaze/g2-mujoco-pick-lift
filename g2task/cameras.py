"""Helpers for the official G2 head / left-wrist / right-wrist RGB cameras.

The calibration in ``assets/camera_calibration.json`` comes from the official
Genie Sim example (``rgb_camera_calibration``); see ``vendor/PROVENANCE.md``.
The hand cameras are mounted on ``arm_{l,r}_end_link``, which is fused into
``arm_{l,r}_link7`` in our MuJoCo model, so their local poses are composed with
the fixed end-link transform from the URDF.
"""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from . import ROOT, config as C

# Fixed joint arm_{l,r}_end_joint from the official URDF:
#   parent arm_{l,r}_link7, origin xyz="0.09 0 0", rpy="pi -pi/2 0"
_T_END = np.eye(4)
_T_END[:3, :3] = Rotation.from_euler("xyz", [math.pi, -math.pi / 2, 0.0]).as_matrix()
_T_END[:3, 3] = [0.09, 0.0, 0.0]

_EXPECTED_MOUNT = {
    "head": "head_link3",
    "hand_left": "arm_l_end_link",
    "hand_right": "arm_r_end_link",
}
_MOUNT_BODY = {
    "head": "head_link3",
    "hand_left": "arm_l_link7",
    "hand_right": "arm_r_link7",
}


def load_calibration(path: str | Path | None = None) -> dict:
    path = Path(path) if path is not None else ROOT / C.CAMERA_CALIBRATION
    data = json.loads(path.read_text())
    if "cameras" not in data:
        raise ValueError(f"unexpected camera calibration file: {path}")
    return data


def vertical_fov_deg(intrinsics: dict) -> float:
    """MuJoCo fovy (vertical, degrees) consistent with an OpenCV pinhole."""
    return math.degrees(2.0 * math.atan(intrinsics["height"] / (2.0 * intrinsics["fy"])))


def camera_specs(calibration: dict | None = None) -> dict[str, dict]:
    """Return local camera poses (in the MuJoCo parent body frame) and FOVs."""
    calibration = calibration or load_calibration()
    specs: dict[str, dict] = {}
    for name in C.VIEW_CAMERAS:
        entry = calibration["cameras"][name]
        frame = entry["mount_frame"]
        if frame != _EXPECTED_MOUNT[name]:
            raise ValueError(f"{name}: unexpected mount frame {frame!r}")
        camera_to_mount = np.asarray(entry["camera_to_mount"], dtype=float)
        if name == "head":
            local = camera_to_mount.copy()  # head_link3 itself is the mount
        else:
            local = _T_END @ camera_to_mount
        q = Rotation.from_matrix(local[:3, :3]).as_quat()  # x y z w
        specs[name] = {
            "name": name,
            "body": _MOUNT_BODY[name],
            "pos": local[:3, 3].copy(),
            "quat": np.array([q[3], q[0], q[1], q[2]]),  # MuJoCo: w x y z
            "fovy": vertical_fov_deg(entry["intrinsics"]),
            "width": int(entry["intrinsics"]["width"]),
            "height": int(entry["intrinsics"]["height"]),
            "mount_frame": frame,
            "camera_to_mount": camera_to_mount,
            "intrinsics": entry["intrinsics"],
        }
    return specs


@functools.lru_cache(maxsize=8)
def _font(size: int):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def compose_three_view(
    images: dict[str, np.ndarray],
    labels: dict[str, str] | None = None,
    output_width: int = 1280,
    head_height: int = 720,
    wrist_height: int = 528,
) -> np.ndarray:
    """Head on top, hand_left/hand_right below, with no letterboxing.

    All rows fill the full output width.  The 16:10 head image is upscaled and
    center-cropped vertically to the 16:9 head row; the two wrist tiles fill
    their 640x528 rows exactly.  Individual camera videos remain uncropped.
    """
    order = ("head", "hand_left", "hand_right")
    missing = [k for k in order if k not in images]
    if missing:
        raise KeyError(f"missing camera images: {missing}")
    height = head_height + wrist_height
    canvas = Image.new("RGB", (output_width, height), (0, 0, 0))
    half_w = output_width // 2
    tiles = {
        "head": ((0, 0), (output_width, head_height)),
        "hand_left": ((0, head_height), (half_w, wrist_height)),
        "hand_right": ((half_w, head_height), (output_width - half_w, wrist_height)),
    }
    draw = ImageDraw.Draw(canvas)
    font = _font(18)
    for name in order:
        im = Image.fromarray(np.asarray(images[name], dtype=np.uint8))
        (x0, y0), (tw, th) = tiles[name]
        # cover: scale to fill the tile, then crop equally on the overflowing axis
        scale = max(tw / im.width, th / im.height)
        new_w = max(1, int(round(im.width * scale)))
        new_h = max(1, int(round(im.height * scale)))
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = max(0, (new_w - tw) // 2)
        top = max(0, (new_h - th) // 2)
        im = im.crop((left, top, left + tw, top + th))
        canvas.paste(im, (x0, y0))
        text = (labels or {}).get(name, name)
        draw.text((x0 + 6, y0 + 4), text, font=font, fill=(255, 255, 255),
                  stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(canvas)


def compose_four_view(
    images: dict[str, np.ndarray],
    labels: dict[str, str] | None = None,
    output_width: int = 1280,
    main_height: int = 720,
    head_height: int = 720,
    wrist_height: int = 528,
) -> np.ndarray:
    """Three-row composite: main, full-width head, then wrists side by side.

    Target layout at default sizes (1280x1968):
        +-----------------------------+
        |            main             |
        +-----------------------------+
        |            head             |
        +--------------+--------------+
        |  hand_left   |  hand_right  |
        +--------------+--------------+
    Every row fills the full width (no letterbox bars).  The 16:10 head image
    is upscaled and center-cropped vertically to 16:9; the wrist tiles fill
    their rows exactly.  Individual camera videos remain uncropped.
    """
    order = ("main", "head", "hand_left", "hand_right")
    missing = [k for k in order if k not in images]
    if missing:
        raise KeyError(f"missing camera images: {missing}")
    height = main_height + head_height + wrist_height
    canvas = Image.new("RGB", (output_width, height), (0, 0, 0))
    half_w = output_width // 2
    tiles = {
        "main": ((0, 0), (output_width, main_height)),
        "head": ((0, main_height), (output_width, head_height)),
        "hand_left": ((0, main_height + head_height), (half_w, wrist_height)),
        "hand_right": ((half_w, main_height + head_height), (output_width - half_w, wrist_height)),
    }
    draw = ImageDraw.Draw(canvas)
    font = _font(18)
    for name in order:
        im = Image.fromarray(np.asarray(images[name], dtype=np.uint8))
        (x0, y0), (tw, th) = tiles[name]
        scale = max(tw / im.width, th / im.height)
        new_w = max(1, int(round(im.width * scale)))
        new_h = max(1, int(round(im.height * scale)))
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = max(0, (new_w - tw) // 2)
        top = max(0, (new_h - th) // 2)
        im = im.crop((left, top, left + tw, top + th))
        canvas.paste(im, (x0, y0))
        text = (labels or {}).get(name, name)
        draw.text((x0 + 6, y0 + 4), text, font=font, fill=(255, 255, 255),
                  stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(canvas)
