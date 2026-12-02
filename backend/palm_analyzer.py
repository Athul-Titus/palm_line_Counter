import base64
import os
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageOps
from skimage.filters import sato
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, skeletonize

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "hand_landmarker.task")
PALM_LANDMARK_INDICES = [0, 1, 2, 5, 9, 13, 17]


class PalmNotFoundError(ValueError):
    """Raised when no hand/palm is detected in the uploaded image."""


def _load_and_resize_rgb(image_path: str, max_dim: int = 1000) -> np.ndarray:
    """Load an image with EXIF orientation applied and resize its longest edge to max_dim."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        scale = min(max_dim / max(w, h), 1.0)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
        return np.array(img)


def _create_palm_mask(rgb_image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Detect hand landmarks and return (eroded_palm_mask, palm_polygon, palm_width_px)."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"HandLandmarker model not found at {MODEL_PATH}")

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.4,
    )

    h, w, _ = rgb_image.shape
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    with mp_vision.HandLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.hand_landmarks:
        raise PalmNotFoundError("No palm detected. Please upload a clear, open-palm photo.")

    landmarks = result.hand_landmarks[0]
    palm_pts = np.array(
        [[int(landmarks[i].x * w), int(landmarks[i].y * h)] for i in PALM_LANDMARK_INDICES],
        dtype=np.int32,
    )

    # Estimate palm width from index MCP (5) to pinky MCP (17)
    idx_mcp = np.array([landmarks[5].x * w, landmarks[5].y * h])
    pnk_mcp = np.array([landmarks[17].x * w, landmarks[17].y * h])
    palm_width = float(np.linalg.norm(idx_mcp - pnk_mcp))
    palm_width = max(palm_width, 60.0)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [palm_pts], 255)

    # Erode inward so we ignore the outer hand silhouette and finger bases
    erode_px = max(9, int(palm_width * 0.08))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px))
    eroded_mask = cv2.erode(mask, kernel, iterations=1)

    return eroded_mask, palm_pts, palm_width


def analyze_palm_image(image_path: str) -> dict:
    """Analyze a palm image and return line_count, major_lines, minor_lines, and overlay_image."""
    rgb = _load_and_resize_rgb(image_path)
    palm_mask, palm_pts, palm_width = _create_palm_mask(rgb)

    # Use L channel from LAB for lighting-robust crease contrast across skin tones
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0]

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(l_channel)
    smoothed = cv2.GaussianBlur(enhanced, (3, 3), 0)

    # Sato ridge filter across fine-to-coarse scales highlights both major and tiny creases
    ridges = sato(
        smoothed.astype(np.float32) / 255.0,
        sigmas=[0.8, 1.2, 1.8, 2.6, 3.5],
        black_ridges=True,
    )

    roi_bool = palm_mask > 0
    roi_values = ridges[roi_bool]
    if roi_values.size == 0 or float(np.max(roi_values)) == 0.0:
        raise PalmNotFoundError("Could not isolate palm region. Please try a clearer photo.")

    # Lower adaptive threshold to capture fainter secondary and fine palm lines
    thresh = float(np.mean(roi_values) + 0.65 * np.std(roi_values))
    binary = (ridges > thresh) & roi_bool

    # Clean tiny skin-pore specks while preserving fine palm creases
    min_blob = max(8, int(palm_width * 0.03))
    cleaned = remove_small_objects(binary, max_size=min_blob - 1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(cleaned.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel) > 0

    skeleton = skeletonize(closed)

    # Split intersecting lines at junction points (pixels with >= 3 skeleton neighbors)
    skel_u8 = skeleton.astype(np.uint8)
    neighbor_kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbors = cv2.filter2D(skel_u8, cv2.CV_8U, neighbor_kernel, borderType=cv2.BORDER_CONSTANT)
    split_skeleton = skeleton & (neighbors <= 2)

    # Filter connected segments by minimum pixel length
    labeled = label(split_skeleton, connectivity=2)
    min_line_len = max(8, int(palm_width * 0.03))
    major_thresh = max(45, int(palm_width * 0.22))

    kept_mask = np.zeros_like(skeleton, dtype=np.uint8)
    major_lines = 0
    minor_lines = 0
    total_length = 0

    for prop in regionprops(labeled):
        if prop.area >= min_line_len:
            coords = prop.coords
            kept_mask[coords[:, 0], coords[:, 1]] = 255
            total_length += int(prop.area)
            if prop.area >= major_thresh:
                major_lines += 1
            else:
                minor_lines += 1

    line_count = major_lines + minor_lines

    # Build visual overlay image
    overlay = rgb.copy()
    cv2.polylines(overlay, [palm_pts], isClosed=True, color=(255, 255, 255), thickness=1)
    vis_lines = cv2.dilate(kept_mask, np.ones((3, 3), np.uint8), iterations=1)
    overlay[vis_lines > 0] = [0, 255, 220]  # Bright cyan palm lines

    bgr_overlay = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr_overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode overlay image.")

    overlay_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")

    return {
        "line_count": line_count,
        "major_lines": major_lines,
        "minor_lines": minor_lines,
        "total_length_px": total_length,
        "overlay_image": overlay_b64,
    }
