import base64
from collections.abc import Sequence

import cv2
import numpy as np


def _encode_png_data_uri(
    img: np.ndarray,
    is_rgb: bool = False,
    max_dim: int = 384,
) -> str:
    """Resize if needed and encode an OpenCV image array as a Base64 PNG data URI."""
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    to_encode = (
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if (is_rgb and img.ndim == 3)
        else img
    )
    ok, buffer = cv2.imencode(".png", to_encode)
    if not ok:
        raise RuntimeError("Failed to encode processed OpenCV stage to PNG.")

    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def extract_cv_metrics(
    image_rgb: np.ndarray,
    warp_src_pts: Sequence[Sequence[float]] | None = None,
) -> tuple[dict[str, float], dict[str, str]]:
    """Extract classical OpenCV metrics and 6 Base64 PNG visual stages.

    Normalizes input images to a 256 px max dimension so edge and gradient
    metrics remain consistent across upload resolutions.
    """
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (H, W, 3).")

    # Normalize working resolution so metrics are consistent across upload sizes.
    h0, w0 = image_rgb.shape[:2]
    target_dim = 256
    if max(h0, w0) != target_dim:
        scale = target_dim / float(max(h0, w0))
        new_w = max(1, round(w0 * scale))
        new_h = max(1, round(h0 * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        work_rgb = cv2.resize(image_rgb, (new_w, new_h), interpolation=interp)
    else:
        work_rgb = image_rgb

    hsv = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2HSV)

    # 1. Blue-pixel water proxy mask (HSV blue/cyan segmentation, H in [86, 140])
    lower_water = np.array([86, 40, 30], dtype=np.uint8)
    upper_water = np.array([140, 255, 255], dtype=np.uint8)
    water_mask = cv2.inRange(hsv, lower_water, upper_water)
    water_pct = float(np.mean(water_mask > 0) * 100.0)

    # 2. Green-pixel vegetation proxy mask (HSV green segmentation, H in [30, 85])
    lower_veg = np.array([30, 35, 25], dtype=np.uint8)
    upper_veg = np.array([85, 255, 255], dtype=np.uint8)
    vegetation_mask = cv2.inRange(hsv, lower_veg, upper_veg)
    vegetation_pct = float(np.mean(vegetation_mask > 0) * 100.0)

    # 3. Gaussian denoising + 3x3 sharpening kernel (visual enhancement stage)
    denoised_rgb = cv2.GaussianBlur(work_rgb, (3, 3), 0)
    sharpen_kernel = np.array(
        [
            [0, -1, 0],
            [-1, 5, -1],
            [0, -1, 0],
        ],
        dtype=np.float32,
    )
    sharpened_rgb = cv2.filter2D(denoised_rgb, -1, sharpen_kernel)

    # Use denoised grayscale for gradients and edges so sharpening doesn't amplify noise.
    denoised_gray = cv2.cvtColor(denoised_rgb, cv2.COLOR_RGB2GRAY)

    # 4. Sobel X/Y gradient magnitude + normalized vertical texture gradient
    blurred_gray = cv2.GaussianBlur(denoised_gray.astype(np.float32), (5, 5), 0)
    sobel_x = cv2.Sobel(blurred_gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(blurred_gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobel_x, sobel_y)

    sobel_magnitude_mean = float(np.mean(sobel_mag))
    sobel_mag_norm = np.empty_like(sobel_mag)
    cv2.normalize(sobel_mag, sobel_mag_norm, 0.0, 255.0, cv2.NORM_MINMAX)
    sobel_mag_uint8 = sobel_mag_norm.astype(np.uint8)

    # 1020 is the theoretical maximum 3x3 Sobel response on 8-bit grayscale input.
    row_profile = np.mean(np.abs(sobel_y), axis=1)
    texture_gradient = float(
        np.clip((np.mean(row_profile) / 1020.0) * 100.0, 0.0, 100.0)
    )

    # 5. Canny edge detection on denoised grayscale
    canny_edges = cv2.Canny(denoised_gray, threshold1=100, threshold2=200)
    edge_density = float(np.mean(canny_edges > 0))

    # 6. 4-point perspective warp (custom corners or simulated oblique-tilt correction)
    h, w = work_rgb.shape[:2]
    if warp_src_pts is not None:
        src_pts = np.array(warp_src_pts, dtype=np.float32)
        if src_pts.shape != (4, 2):
            raise ValueError("warp_src_pts must contain exactly 4 (x, y) points.")
    else:
        src_pts = np.array(
            [
                [0.06 * w, 0.08 * h],
                [0.94 * w, 0.04 * h],
                [0.04 * w, 0.96 * h],
                [0.92 * w, 0.92 * h],
            ],
            dtype=np.float32,
        )
    dst_pts = np.array(
        [
            [0.0, 0.0],
            [float(w - 1), 0.0],
            [0.0, float(h - 1)],
            [float(w - 1), float(h - 1)],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(src_pts, dst_pts)
    perspective_warped = cv2.warpPerspective(work_rgb, homography, (w, h))

    metrics = {
        "water_pct": round(float(np.clip(water_pct, 0.0, 100.0)), 4),
        "vegetation_pct": round(float(np.clip(vegetation_pct, 0.0, 100.0)), 4),
        "edge_density": round(float(np.clip(edge_density, 0.0, 1.0)), 4),
        "sobel_magnitude_mean": round(max(0.0, sobel_magnitude_mean), 4),
        "vertical_texture_gradient": round(texture_gradient, 4),
    }

    visuals = {
        "water_mask": _encode_png_data_uri(water_mask, is_rgb=False),
        "vegetation_mask": _encode_png_data_uri(vegetation_mask, is_rgb=False),
        "sharpened": _encode_png_data_uri(sharpened_rgb, is_rgb=True),
        "sobel_magnitude": _encode_png_data_uri(sobel_mag_uint8, is_rgb=False),
        "canny_edges": _encode_png_data_uri(canny_edges, is_rgb=False),
        "perspective_warped": _encode_png_data_uri(
            perspective_warped, is_rgb=True
        ),
    }

    return metrics, visuals
