"""Detect car license plates and blur them beyond recovery.

The detector is a YOLO11m fine-tuned on licence plates, exported to ONNX so we
only need onnxruntime at inference time - no torch, no ultralytics.
"""

from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/license-plate-v1m.onnx"))
MODEL_URL = os.getenv(
    "MODEL_URL",
    "https://huggingface.co/morsetechlab/yolov11-license-plate-detection"
    "/resolve/main/license-plate-finetune-v1m.onnx",
)
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.25"))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", "0.45"))

INPUT_SIZE = 640  # what the model was exported with
PAD_VALUE = 114  # ultralytics' letterbox grey

# A plate the model is sure about scores well above this. Below it, the photo is
# probably rotated (or we are looking at a false positive), so it is worth
# paying for two more inferences to check the sideways orientations.
CONFIDENT_SCORE = 0.5

# How much to grow each detected box, as a fraction of its size. Just enough to
# swallow the edge digits without smearing over the bumper around the plate.
BOX_PADDING = float(os.getenv("BOX_PADDING", "0.02"))

# How many mosaic blocks to lay across the plate. A plate carries 6-8 glyphs, so
# at this count no single block holds a readable character - but the patch still
# looks like a deliberate mask rather than a giant grey smear.
MOSAIC_BLOCKS = 12

# The detector leaves 5-10% of slack around the plate. We shave that off, but
# only where the pixels are flat - and never more than this share of a side, so
# a misread can not eat into the characters.
MAX_TRIM = 0.15
FLAT_RATIO = 0.18  # a row/column is "empty" below this share of the peak energy

_session: ort.InferenceSession | None = None
_session_lock = threading.Lock()


def get_session() -> ort.InferenceSession:
    global _session
    with _session_lock:
        if _session is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Model weights not found at {MODEL_PATH}. "
                    "Run: python -m hidenum.fetch_model"
                )
            _session = ort.InferenceSession(
                str(MODEL_PATH), providers=["CPUExecutionProvider"]
            )
        return _session


@dataclass
class Result:
    image: bytes  # JPEG bytes of the processed image
    plates_found: int


def _read_image(data: bytes) -> np.ndarray:
    """Decode bytes into a BGR array, honouring the EXIF orientation tag."""
    pil = Image.open(io.BytesIO(data))
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _encode_jpeg(image: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def _letterbox(image: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
    """Resize keeping the aspect ratio and pad to a square INPUT_SIZE canvas.

    Returns the canvas plus the scale and padding needed to map boxes back onto
    the original image.
    """
    height, width = image.shape[:2]
    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
    new_w, new_h = round(width * scale), round(height * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), PAD_VALUE, dtype=np.uint8)
    pad_x, pad_y = (INPUT_SIZE - new_w) / 2, (INPUT_SIZE - new_h) / 2
    top, left = int(round(pad_y - 0.1)), int(round(pad_x - 0.1))
    canvas[top : top + new_h, left : left + new_w] = resized

    return canvas, scale, left, top


def _trim_flat_edge(energy: np.ndarray, limit: int) -> int:
    """How many lines to drop from the start of a 1-D energy profile."""
    peak = energy.max()
    if peak <= 0:
        return 0
    threshold = peak * FLAT_RATIO
    trimmed = 0
    while trimmed < limit and energy[trimmed] < threshold:
        trimmed += 1
    return trimmed


def _tighten(image: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Pull the box in off the flat paint around the plate.

    Gradient magnitude picks out the characters and the plate's border while
    leaving bare bumper near zero, so this works whether the plate is dark on
    light or the other way round. Only fully flat edges are shaved, which keeps
    two-line plates intact - their upper line lights up and stops the trim.
    """
    x1, y1, x2, y2 = box
    roi = image[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    if h < 12 or w < 12:
        return box

    gray = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    energy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)) + np.abs(
        cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    )

    rows, cols = energy.sum(axis=1), energy.sum(axis=0)
    lim_y, lim_x = int(h * MAX_TRIM), int(w * MAX_TRIM)

    return (
        x1 + _trim_flat_edge(cols, lim_x),
        y1 + _trim_flat_edge(rows, lim_y),
        x2 - _trim_flat_edge(cols[::-1], lim_x),
        y2 - _trim_flat_edge(rows[::-1], lim_y),
    )


def detect_plates(image: np.ndarray) -> Tuple[List[Tuple[int, int, int, int]], float]:
    """Return xyxy boxes in image pixel coordinates, plus the best score seen."""
    canvas, scale, pad_x, pad_y = _letterbox(image)

    blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None]  # NHWC -> NCHW

    session = get_session()
    outputs = session.run(None, {session.get_inputs()[0].name: blob})

    # (1, 5, N) -> (N, 5): cx, cy, w, h, score. Single class, so no argmax.
    predictions = outputs[0][0].T
    scores = predictions[:, 4]
    keep = scores > CONF_THRESHOLD
    predictions, scores = predictions[keep], scores[keep]
    if len(predictions) == 0:
        return [], 0.0
    best_score = float(scores.max())

    cx, cy, w, h = predictions[:, 0], predictions[:, 1], predictions[:, 2], predictions[:, 3]
    # Undo the letterbox, then convert centre-form to corners.
    x1 = (cx - w / 2 - pad_x) / scale
    y1 = (cy - h / 2 - pad_y) / scale
    box_w, box_h = w / scale, h / scale

    candidates = np.stack([x1, y1, box_w, box_h], axis=1)
    indices = cv2.dnn.NMSBoxes(
        candidates.tolist(), scores.tolist(), CONF_THRESHOLD, IOU_THRESHOLD
    )
    if len(indices) == 0:
        return [], best_score

    img_h, img_w = image.shape[:2]
    boxes = []
    for i in np.array(indices).flatten():
        bx, by, bw, bh = candidates[i]
        raw = (
            int(max(0, bx)),
            int(max(0, by)),
            int(min(img_w, bx + bw)),
            int(min(img_h, by + bh)),
        )
        if raw[2] <= raw[0] or raw[3] <= raw[1]:
            continue

        # Snap onto the plate first, then add the safety margin - the other way
        # round the margin would just be trimmed straight back off.
        tx1, ty1, tx2, ty2 = _tighten(image, raw)
        pad_w, pad_h = (tx2 - tx1) * BOX_PADDING, (ty2 - ty1) * BOX_PADDING
        left = int(max(0, tx1 - pad_w))
        top = int(max(0, ty1 - pad_h))
        right = int(min(img_w, tx2 + pad_w))
        bottom = int(min(img_h, ty2 + pad_h))
        if right > left and bottom > top:
            boxes.append((left, top, right, bottom))
    return boxes, best_score


def _blur_region(image: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> None:
    """Destroy the contents of a region in place.

    Downscaling to a handful of pixels and scaling back throws the detail away
    for good, so no sharpening filter can bring the plate back. The Gaussian
    pass afterwards is purely cosmetic - it hides the mosaic blocks.
    """
    region = image[y1:y2, x1:x2]
    h, w = region.shape[:2]
    if h < 2 or w < 2:
        return

    block = max(1, w // MOSAIC_BLOCKS)
    small = cv2.resize(
        region,
        (max(1, w // block), max(1, h // block)),
        interpolation=cv2.INTER_AREA,
    )
    blurred = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # Just enough to take the hard edges off the blocks. Anything wider starts
    # bleeding the mask outwards and makes the patch look bigger than it is.
    kernel = max(3, (block // 2) | 1)
    blurred = cv2.GaussianBlur(blurred, (kernel, kernel), 0)

    image[y1:y2, x1:x2] = blurred


# Sideways orientations to fall back on, each with the rotation that undoes it.
# 90-degree rotations are lossless, so we can blur in the rotated frame and turn
# the photo back without touching the rest of the pixels.
_FALLBACK_ROTATIONS = [
    (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE),
    (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE),
]


def hide_plates(data: bytes) -> Result:
    """Return the photo with every detected licence plate blurred out.

    Photos that arrive sideways (rotated with no EXIF tag to say so) hide the
    plate from a detector trained on upright images, so when the upright pass
    comes back unconvincing we retry both sideways orientations and keep
    whichever the model is most confident about.
    """
    image = _read_image(data)

    boxes, score = detect_plates(image)
    if score < CONFIDENT_SCORE:
        best = (score, None, boxes)
        for rotation, undo in _FALLBACK_ROTATIONS:
            rotated = cv2.rotate(image, rotation)
            rotated_boxes, rotated_score = detect_plates(rotated)
            if rotated_score > best[0]:
                best = (rotated_score, (rotated, undo), rotated_boxes)

        _, winner, boxes = best
        if winner is not None:
            image, undo = winner
            for x1, y1, x2, y2 in boxes:
                _blur_region(image, x1, y1, x2, y2)
            return Result(image=_encode_jpeg(cv2.rotate(image, undo)), plates_found=len(boxes))

    for x1, y1, x2, y2 in boxes:
        _blur_region(image, x1, y1, x2, y2)

    return Result(image=_encode_jpeg(image), plates_found=len(boxes))
