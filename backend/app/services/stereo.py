import base64
import time

import cv2
import numpy as np


def _encode_png_data_uri(img: np.ndarray, is_rgb: bool = False) -> str:
    """Encode an OpenCV array as a Base64 PNG data URI."""
    to_encode = (
        cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if (is_rgb and img.ndim == 3)
        else img
    )
    ok, buffer = cv2.imencode(".png", to_encode)
    if not ok:
        raise RuntimeError("Failed to encode stereo heatmap to PNG.")

    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _compute_ssd_disparity(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    window_size: int,
    max_disparity: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute horizontal disparity map and minimum SSD cost."""
    t0 = time.perf_counter()
    h, w = left_gray.shape
    max_disp = min(max_disparity, max(1, w // 4))

    left_f = left_gray.astype(np.float32)
    right_f = right_gray.astype(np.float32)

    min_cost = np.full((h, w), np.inf, dtype=np.float32)
    best_disp = np.zeros((h, w), dtype=np.float32)

    for d in range(max_disp + 1):
        if d == 0:
            shifted_right = right_f
        else:
            shifted_right = np.empty_like(right_f)
            shifted_right[:, :d] = right_f[:, :1]
            shifted_right[:, d:] = right_f[:, : w - d]

        sq_diff = (left_f - shifted_right) ** 2
        ssd_cost = cv2.boxFilter(
            sq_diff,
            ddepth=-1,
            ksize=(window_size, window_size),
            normalize=False,
            borderType=cv2.BORDER_REPLICATE,
        )

        # Mask left-border occluded columns where right[x - d] is out of bounds.
        if d > 0:
            ssd_cost[:, :d] = np.inf

        better = ssd_cost < min_cost
        min_cost = np.where(better, ssd_cost, min_cost)
        best_disp = np.where(better, float(d), best_disp)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return best_disp, elapsed_ms, min_cost


def _confidence_mask(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    disp: np.ndarray,
    min_cost: np.ndarray,
    window_size: int,
    max_disparity: int,
    max_rms: float = 20.0,
) -> np.ndarray:
    """Filter unreliable matches via left-right consistency and RMS error threshold."""
    disp_r, _, _ = _compute_ssd_disparity(
        right_gray[:, ::-1],
        left_gray[:, ::-1],
        window_size=window_size,
        max_disparity=max_disparity,
    )
    disp_r = disp_r[:, ::-1]

    w = disp.shape[1]
    xr = np.arange(w)[None, :] - disp.astype(np.int64)
    back = np.take_along_axis(disp_r, np.clip(xr, 0, w - 1), axis=1)
    consistent = (xr >= 0) & (np.abs(disp - back) <= 1.0)
    cost_ok = (min_cost / float(window_size * window_size)) <= (max_rms**2)
    return consistent & cost_ok


def _render_depth_heatmap(
    depth_map: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Render metric depth heatmap with invalid pixels masked black."""
    h, w = depth_map.shape
    if not np.any(valid_mask):
        return np.zeros((h, w, 3), dtype=np.uint8)

    valid_depths = depth_map[valid_mask]
    p5, p95 = np.percentile(valid_depths, [5, 95])
    span = max(float(p95 - p5), 1e-3)

    norm = np.zeros((h, w), dtype=np.float32)
    norm[valid_mask] = np.clip((valid_depths - p5) / span, 0.0, 1.0) * 255.0

    # Invert valid depths so closer/elevated surfaces glow warmer; mask invalid pixels black.
    depth_uint8 = 255 - norm.astype(np.uint8)
    depth_heatmap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
    depth_heatmap[~valid_mask] = 0
    return depth_heatmap


def compute_stereo_depth(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    window_mode: str = "both",
    baseline_m: float = 0.5,
    focal_length_px: float = 700.0,
    max_disparity: int = 64,
) -> dict[str, object]:
    """Compute SSD disparity and metric depth Z = (B * f) / d for 3x3 and/or 20x20 windows."""
    if left_rgb.ndim != 3 or right_rgb.ndim != 3:
        raise ValueError("Expected RGB stereo images with shape (H, W, 3).")

    if left_rgb.shape[:2] != right_rgb.shape[:2]:
        raise ValueError(
            f"Left image dimensions {left_rgb.shape[:2]} do not match "
            f"right image dimensions {right_rgb.shape[:2]}."
        )

    if not np.isfinite(baseline_m) or not np.isfinite(focal_length_px):
        raise ValueError("Baseline and focal length must be finite numbers.")

    if baseline_m <= 0 or focal_length_px <= 0:
        raise ValueError("Baseline and focal length must be greater than zero.")

    if window_mode not in {"3x3", "20x20", "both"}:
        raise ValueError("window_size must be '3x3', '20x20', or 'both'.")

    h, w = left_rgb.shape[:2]
    max_dim = 384
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / float(max(h, w))
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        left_rgb = cv2.resize(
            left_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA
        )
        right_rgb = cv2.resize(
            right_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA
        )

    eff_focal = focal_length_px * scale
    left_gray = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
    right_gray = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)

    sizes = (
        [3]
        if window_mode == "3x3"
        else ([20] if window_mode == "20x20" else [3, 20])
    )
    eff_max_disp = min(max_disparity, max(1, left_rgb.shape[1] // 4))
    results: list[dict[str, object]] = []

    for win in sizes:
        t0 = time.perf_counter()
        disp, _, min_cost = _compute_ssd_disparity(
            left_gray,
            right_gray,
            window_size=win,
            max_disparity=eff_max_disp,
        )
        confident = _confidence_mask(
            left_gray,
            right_gray,
            disp,
            min_cost,
            window_size=win,
            max_disparity=eff_max_disp,
        )
        runtime_ms = (time.perf_counter() - t0) * 1000.0

        valid_mask = (disp > 0.5) & confident
        valid_pct = float(np.mean(valid_mask) * 100.0)

        safe_disp = np.where(valid_mask, disp, 1.0)
        depth_map = np.where(
            valid_mask, (baseline_m * eff_focal) / safe_disp, 0.0
        )

        if np.any(valid_mask):
            valid_disp = disp[valid_mask]
            valid_depths = depth_map[valid_mask]
            min_disp = float(np.min(valid_disp))
            max_disp_val = float(np.max(valid_disp))
            mean_disp = float(np.mean(valid_disp))
            mean_depth = float(np.mean(valid_depths))
            min_depth = float(np.min(valid_depths))
            max_depth = float(np.max(valid_depths))
        else:
            min_disp = max_disp_val = mean_disp = 0.0
            mean_depth = min_depth = max_depth = 0.0

        # Scale disparity consistently by eff_max_disp so 3x3 and 20x20 colors compare directly.
        disp_uint8 = np.clip(
            (disp / float(max(eff_max_disp, 1))) * 255.0, 0.0, 255.0
        ).astype(np.uint8)
        disp_heatmap = cv2.applyColorMap(disp_uint8, cv2.COLORMAP_TURBO)
        disp_heatmap[~valid_mask] = 0

        depth_heatmap = _render_depth_heatmap(depth_map, valid_mask)

        results.append(
            {
                "window_size": f"{win}x{win}",
                "min_disparity": round(min_disp, 2),
                "max_disparity": round(max_disp_val, 2),
                "mean_disparity": round(mean_disp, 2),
                "valid_pixel_pct": round(valid_pct, 2),
                "mean_depth_m": round(mean_depth, 2),
                "min_depth_m": round(min_depth, 2),
                "max_depth_m": round(max_depth, 2),
                "runtime_ms": round(runtime_ms, 2),
                "disparity_heatmap": _encode_png_data_uri(
                    disp_heatmap, is_rgb=False
                ),
                "depth_heatmap": _encode_png_data_uri(
                    depth_heatmap, is_rgb=False
                ),
            }
        )

    return {
        "image_width": int(left_rgb.shape[1]),
        "image_height": int(left_rgb.shape[0]),
        "baseline_m": baseline_m,
        "focal_length_px": round(eff_focal, 2),
        "max_disparity": eff_max_disp,
        "results": results,
    }
