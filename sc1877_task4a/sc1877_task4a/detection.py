"""
Pure image-processing helpers for Task 4A (no ROS imports).

Kept separate from the node so the same code can be tested on saved
frames or bag images at home.
"""

import cv2
import numpy as np

ORE_TYPES = ('azurite', 'malachite', 'vanadinite')

# Default HSV ranges (OpenCV: H 0-179, S 0-255, V 0-255).
# Wider than the Task 1A (simulation) values because real lighting
# makes the same face read as a range of colours.
# TUNE THESE ON A RECORDED BAG FROM THE LAB.
DEFAULT_HSV = {
    'azurite':    ([90, 70, 40], [130, 255, 255]),   # blue
    'malachite':  ([38, 60, 35], [88, 255, 255]),    # green
    'vanadinite': ([4, 110, 70], [24, 255, 255]),    # orange
}


def build_masks(bgr, hsv_ranges, blur=5, kernel_size=5):
    """Return {ore_type: binary mask} for one BGR frame."""
    if blur and blur > 1:
        bgr = cv2.GaussianBlur(bgr, (blur | 1, blur | 1), 0)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    masks = {}
    for ore, (lo, hi) in hsv_ranges.items():
        lo = np.array(lo, dtype=np.uint8)
        hi = np.array(hi, dtype=np.uint8)
        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, lo, hi)
        else:
            # Hue range that wraps past 179 (e.g. red-orange)
            m1 = cv2.inRange(hsv, lo, np.array([179, hi[1], hi[2]], np.uint8))
            m2 = cv2.inRange(hsv, np.array([0, lo[1], lo[2]], np.uint8), hi)
            mask = cv2.bitwise_or(m1, m2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        masks[ore] = mask
    return masks


def find_candidates(mask, roi, area_px=(60, 20000),
                    aspect=(0.3, 3.3), min_solidity=0.6, min_fill=0.4):
    """
    Find ore-like blobs in one colour mask.

    roi: (x1, y1, x2, y2) in full-image pixels.
    Returns a list of dicts sorted by area (largest first). Each dict has
    'centre' (u, v) in full-image pixels, 'area', 'bbox', 'contour' and
    'blob' (a filled mask of just this blob, full-image size).
    """
    x1, y1, x2, y2 = roi
    sub = mask[y1:y2, x1:x2]
    contours, _ = cv2.findContours(
        sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < area_px[0] or area > area_px[1]:
            continue

        # Rotated rectangle handles ores turned at any angle
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        if rw < 1 or rh < 1:
            continue
        ar = rw / rh
        if ar < aspect[0] or ar > aspect[1]:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area <= 0 or area / hull_area < min_solidity:
            continue
        if area / (rw * rh) < min_fill:
            continue

        m = cv2.moments(c)
        if m['m00'] <= 0:
            continue
        u = m['m10'] / m['m00'] + x1
        v = m['m01'] / m['m00'] + y1

        c_full = c + np.array([[[x1, y1]]], dtype=c.dtype)
        blob = np.zeros(mask.shape[:2], np.uint8)
        cv2.drawContours(blob, [c_full], -1, 255, cv2.FILLED)

        bx, by, bw, bh = cv2.boundingRect(c_full)
        out.append({
            'centre': (u, v),
            'area': area,
            'bbox': (bx, by, bw, bh),
            'contour': c_full,
            'blob': blob,
        })

    out.sort(key=lambda d: d['area'], reverse=True)
    return out


def blob_depth(depth_img, blob, depth_scale, d_min=0.1, d_max=3.0,
               erode_px=3):
    """
    Robust depth (metres) of the ore's top face.

    Takes the median over the INNER pixels of the coloured face: the
    blob is eroded first, because real depth noise is worst at the edges.
    Falls back to the un-eroded blob if erosion leaves too few pixels.
    """
    if depth_img.shape[:2] != blob.shape[:2]:
        blob = cv2.resize(blob, (depth_img.shape[1], depth_img.shape[0]),
                          interpolation=cv2.INTER_NEAREST)

    inner = blob
    if erode_px > 0:
        k = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
        eroded = cv2.erode(blob, k)
        if cv2.countNonZero(eroded) >= 15:
            inner = eroded

    vals = depth_img[inner > 0].astype(np.float32) * depth_scale
    vals = vals[np.isfinite(vals)]
    vals = vals[(vals > d_min) & (vals < d_max)]
    if vals.size < 5:
        return None

    # Drop outliers around the median, then take the median again
    med = np.median(vals)
    vals = vals[np.abs(vals - med) < 0.02]
    if vals.size < 5:
        return float(med)
    return float(np.median(vals))


def deproject(u, v, z, fx, fy, cx, cy):
    """Pinhole back-projection into the optical frame (x right, y down, z forward)."""
    return ((u - cx) * z / fx, (v - cy) * z / fy, z)
