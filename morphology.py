"""Morphology-based preprocessing for grayscale chest X-ray images."""

from __future__ import annotations

import cv2
import numpy as np


def _ensure_uint8(gray: np.ndarray) -> np.ndarray:
    if gray.dtype != np.uint8:
        g = np.clip(gray, 0, 255).astype(np.uint8)
        return g
    return gray


def morph_clahe(gray: np.ndarray, clip_limit: float = 2.0, grid_size: tuple[int, int] = (8, 8)) -> np.ndarray:
    """Apply CLAHE to improve local contrast in chest X-ray images."""
    g = _ensure_uint8(gray)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    return clahe.apply(g)


def morph_open_close(
    gray: np.ndarray,
    k_open: int = 3,
    k_close: int = 5,
    shape: int = cv2.MORPH_ELLIPSE,
) -> np.ndarray:
    """Apply opening and closing to suppress noise and fill small gaps."""
    g = _ensure_uint8(gray)
    ko = cv2.getStructuringElement(shape, (k_open, k_open))
    kc = cv2.getStructuringElement(shape, (k_close, k_close))
    out = cv2.morphologyEx(g, cv2.MORPH_OPEN, ko)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kc)
    return out


def morph_tophat_blackhat(gray: np.ndarray, k: int = 9, shape: int = cv2.MORPH_ELLIPSE) -> np.ndarray:
    """Use top-hat and black-hat transforms to enhance local bright and dark details."""
    g = _ensure_uint8(gray)
    kernel = cv2.getStructuringElement(shape, (k, k))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kernel)
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel)
    # Blend detail maps back into the original image to avoid overly aggressive changes.
    fused = cv2.addWeighted(g, 1.0, th, 0.25, 0)
    fused = cv2.addWeighted(fused, 1.0, bh, 0.15, 0)
    return np.clip(fused, 0, 255).astype(np.uint8)


def morph_pipeline_xray(
    gray: np.ndarray,
    use_clahe: bool = True,
    use_open_close: bool = True,
    use_tophat_blackhat: bool = True,
) -> np.ndarray:
    """
    Recommended order: CLAHE -> opening/closing -> weighted top-hat/black-hat.
    The input is expected to be a single-channel grayscale image in 0-255 uint8 format.
    """
    g = _ensure_uint8(gray)
    if use_clahe:
        g = morph_clahe(g)
    if use_open_close:
        g = morph_open_close(g)
    if use_tophat_blackhat:
        g = morph_tophat_blackhat(g)
    return g
