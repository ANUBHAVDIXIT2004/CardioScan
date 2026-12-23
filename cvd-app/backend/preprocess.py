# Same image cleaning as the training notebook
import cv2
import numpy as np


def find_grid_bbox(image, pink_diff=8, row_frac=0.02, col_frac=0.02, pad=3):
    """
    Locate the bounding box of the pink/red ECG grid within a larger page
    image, so header/footer/table regions can be cropped away.

    Parameters
    ----------
    image : np.ndarray (BGR)
    pink_diff : int
        A pixel counts as "grid-colored" if its Red channel exceeds its Blue
        channel by more than this. Grid lines are pink/red/salmon, so R > B
        clearly; plain black text and white paper have R ~= B. Lower =
        catches fainter grids but risks picking up skin-tone-ish artifacts;
        higher = stricter.
    row_frac / col_frac : float
        A row (or column) is considered "part of the grid" if at least this
        fraction of its pixels are grid-colored. Low values (~0.02) are
        enough since even sparse grid lines touch a few percent of any row
        that crosses the grid area.
    pad : int
        Extra pixels kept around the detected bounding box, in case grid
        lines are faint right at the edge.

    Returns
    -------
    (x0, y0, x1, y1) or None if no grid region was found.
    """
    b, g, r = cv2.split(image.astype(np.int16))
    pinkness = r - b
    pink_mask = (pinkness > pink_diff).astype(np.uint8)

    h, w = pink_mask.shape
    row_density = pink_mask.sum(axis=1) / w
    col_density = pink_mask.sum(axis=0) / h

    rows = np.where(row_density > row_frac)[0]
    cols = np.where(col_density > col_frac)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None

    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])

    y0 = max(0, y0 - pad)
    x0 = max(0, x0 - pad)
    y1 = min(h - 1, y1 + pad)
    x1 = min(w - 1, x1 + pad)

    return x0, y0, x1, y1


def crop_to_grid(image, **kwargs):
    """Crop `image` to the detected grid bounding box. Returns original
    image unchanged if no grid region could be found."""
    bbox = find_grid_bbox(image, **kwargs)
    if bbox is None:
        return image
    x0, y0, x1, y1 = bbox
    return image[y0:y1 + 1, x0:x1 + 1]


def normalize_ink_contrast(image, color_thresh=12, bg_pct=90, fg_pct=1, min_range=15):
    """
    Stretch each image's own ink/background contrast onto a common scale
    before thresholding, so a single fixed gray_thresh works whether the
    scan has bold dark ink or faint/thin ink.

    Different source scans vary a lot in exposure: some have near-black
    ink on white paper, others have pale gray ink that only gets partway
    to black. A fixed gray_thresh tuned for the first type silently drops
    most of the ink in the second type, which fragments the trace into
    disconnected dashes (only the darkest spike peaks survive).

    This estimates, per image, what gray level counts as "background
    white" (bg_pct percentile) and what counts as "true ink" (fg_pct
    percentile), among pixels that aren't part of the colored grid, then
    linearly rescales the grayscale image so those map to 255 and 0
    respectively. gray_thresh can then be applied consistently afterward.

    Returns
    -------
    (normalized_gray, colorfulness) -- normalized_gray is uint8, same
    shape as the input's grayscale; colorfulness is the raw per-pixel
    max channel difference, needed later to strip grid-colored pixels.
    """
    b, g, r = cv2.split(image.astype(np.int16))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    colorfulness = np.maximum(np.abs(r - g), np.maximum(np.abs(g - b), np.abs(r - b)))

    non_grid_gray = gray[colorfulness <= color_thresh]
    if non_grid_gray.size == 0:
        return gray.astype(np.uint8), colorfulness

    bg_level = np.percentile(non_grid_gray, bg_pct)
    fg_level = np.percentile(non_grid_gray, fg_pct)

    if bg_level - fg_level < min_range:
        # Degenerate/near-blank image -- not enough spread to normalize
        # meaningfully, so leave gray values as-is.
        return gray.astype(np.uint8), colorfulness

    normalized = (gray - fg_level) / (bg_level - fg_level) * 255.0
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)
    return normalized, colorfulness


def remove_ecg_grid_v3(image, gray_thresh=235, color_thresh=12, min_width=8, min_area=20,
                        transparent=False, normalize_contrast=True,
                        norm_bg_pct=90, norm_fg_pct=1, norm_min_range=15,
                        color_reject_min_gray=0):
    """
    Remove grid/background from a single (already-cropped) ECG image.

    Same core logic as the original script (threshold on darkness, strip
    colored/grid pixels, drop small isolated components), plus two additions:

    normalize_contrast=True (default) runs a per-image contrast normalization
    first (see normalize_ink_contrast) so faint/thin-ink scans aren't gutted
    by the fixed gray_thresh. On images that already have strong dark-ink
    contrast this is close to a no-op. Set to False to restore the exact
    original behavior.

    color_reject_min_gray (default 0, i.e. off) is an escape hatch for scans
    where JPEG compression has bled the grid's pink/red tint into the ink
    itself -- this happens on some heavily-compressed sources, and shows up
    as the trace shattering into disconnected dashes even after normalize
    -contrast, because genuinely dark ink pixels get misread as "colored
    grid" and stripped. When this happens, a pixel's color simply can't be
    trusted to tell grid from ink apart anymore, at any darkness level --
    raising color_thresh doesn't fix it, since real grid and real ink share
    almost the same color signature in that scan.
    Setting color_reject_min_gray to e.g. 170-200 tells the color filter to
    only reject a pixel as "grid" if it's also that light or lighter --
    genuinely dark pixels are always kept as ink, regardless of tint. This
    recovers real signal on affected scans, but as a direct trade-off it
    also lets a bit more faint grid noise through on every image (not just
    the affected ones) -- there's no threshold that separates "safe" from
    "affected" images automatically, since the underlying color ambiguity
    exists in degrees across a whole dataset, not as a clean on/off switch.
    Recommended usage: leave at 0 for your main batch, and re-run just the
    specific files that come out fragmented with color_reject_min_gray set,
    checking the result visually. If a whole sub-batch (e.g. one source/
    class) is consistently affected, it's worth checking whether a less
    compressed export of those originals is available -- that fixes the
    root cause rather than trading noise for recall after the fact.
    """
    if normalize_contrast:
        gray, colorfulness = normalize_ink_contrast(
            image, color_thresh=color_thresh, bg_pct=norm_bg_pct,
            fg_pct=norm_fg_pct, min_range=norm_min_range)
        gray = gray.astype(np.int16)
    else:
        b, g, r = cv2.split(image.astype(np.int16))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int16)
        colorfulness = np.maximum(np.abs(r - g), np.maximum(np.abs(g - b), np.abs(r - b)))

    ink_mask = (gray < gray_thresh).astype(np.uint8) * 255
    reject = (colorfulness > color_thresh) & (gray >= color_reject_min_gray)
    ink_mask[reject] = 0

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
    clean_mask = np.zeros_like(ink_mask)
    for i in range(1, num_labels):
        w = stats[i, cv2.CC_STAT_WIDTH]
        area = stats[i, cv2.CC_STAT_AREA]
        if w > min_width or area > min_area:
            clean_mask[labels == i] = 255

    if transparent:
        b8, g8, r8 = cv2.split(image)
        alpha = clean_mask
        result = cv2.merge([b8, g8, r8, alpha])
    else:
        white_bg = np.full_like(image, 255)
        mask_3ch = cv2.merge([clean_mask, clean_mask, clean_mask])
        result = np.where(mask_3ch == 255, image, white_bg)

    return result


def clean_ecg(image):
    """Same settings as process_dataset() in the notebook (transparent=False)."""
    cropped = crop_to_grid(image, pink_diff=8, row_frac=0.02, col_frac=0.02, pad=3)
    return remove_ecg_grid_v3(cropped, transparent=False, gray_thresh=235, color_thresh=12,
                              min_width=8, min_area=20)
