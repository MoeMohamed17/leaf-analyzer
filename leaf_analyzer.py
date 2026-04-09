"""
K-Means clusters each leaf's pixels into
N groups, then scores each cluster by how "healthy" it looks using a combination
of hue, saturation, and brightness.

Requirements:
    pip install opencv-python numpy scikit-learn

Usage:
    1. Put all your leaf images in a folder
    2. Run: python leaf_analyzer.py
"""

import cv2
import numpy as np
import os
import csv
from sklearn.cluster import KMeans

# ──────────────────────────────────────────────
# SETTINGS — edit these
# ──────────────────────────────────────────────
IMAGES_FOLDER = "./leaf_photos"       # Folder containing your images
OUTPUT_CSV    = "./leaf_results.csv"  # Where results will be saved
SAVE_DEBUG    = True                  # Save color-highlighted debug images?
DEBUG_FOLDER  = "./debug_output"      # Where debug images are saved

N_CLUSTERS = 7   # Color groups per image. 6-8 works well for most leaves.
                  # Increase if the debug image looks too coarse.

# ──────────────────────────────────────────────
# EXCLUSION RANGES
# ──────────────────────────────────────────────

# Dark background
BLACK_LOWER = np.array([0,   0,   0])
BLACK_UPPER = np.array([180, 255, 50])

# Skin / finger tones
SKIN_LOWER = np.array([0,  20,  80])
SKIN_UPPER = np.array([25, 170, 255])

# Glare cluster detection — applied after clustering, not before
# A cluster is treated as glare if its center has:
GLARE_SAT_MAX = 70    # saturation below this  (washed out)
GLARE_VAL_MIN = 200   # AND brightness above this (very bright)

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tiff", ".bmp")


def get_leaf_mask(hsv):
    """
    Returns a solid-filled mask of the leaf area.

    Two-step process:
      1. Exclude background + skin to get a rough leaf mask
      2. Find the largest contour and fill it completely solid
         → this plugs glare holes that would otherwise break the mask
    """
    background_mask = cv2.inRange(hsv, BLACK_LOWER, BLACK_UPPER)
    skin_mask       = cv2.inRange(hsv, SKIN_LOWER,  SKIN_UPPER)
    exclude_mask    = cv2.bitwise_or(background_mask, skin_mask)
    rough_mask      = cv2.bitwise_not(exclude_mask)

    # Clean up small noise blobs
    kernel     = np.ones((5, 5), np.uint8)
    rough_mask = cv2.morphologyEx(rough_mask, cv2.MORPH_OPEN,  kernel)
    rough_mask = cv2.morphologyEx(rough_mask, cv2.MORPH_CLOSE, kernel)

    # Fill the largest contour solid
    contours, _ = cv2.findContours(rough_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    leaf_mask   = np.zeros_like(rough_mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(leaf_mask, [largest], -1, 255, thickness=cv2.FILLED)

    return leaf_mask


def health_score(hsv_center):
    """
    Scores a cluster's health from 0–1.
    Multiplies three signals:
      - Hue closeness to pure green (peaks at hue=60, falls off toward yellow/brown)
      - Saturation (vivid = healthy, dull/murky = damaged)
      - Brightness (bright = healthy, dark/necrotic = damaged)
    """
    h, s, v    = hsv_center
    hue_factor = max(0.0, 1.0 - abs(h - 60) / 35)
    sat_factor = s / 255.0
    val_factor = v / 255.0
    return hue_factor * sat_factor * val_factor


def analyze_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"  [!] Could not read: {image_path}")
        return None

    hsv       = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    leaf_mask = get_leaf_mask(hsv)

    leaf_coords = np.where(leaf_mask > 0)
    leaf_pixels = hsv[leaf_coords]

    if len(leaf_pixels) < N_CLUSTERS:
        print(f"  [!] Too few leaf pixels, skipping.")
        return None

    # ── K-Means ──
    kmeans  = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    labels  = kmeans.fit_predict(leaf_pixels)
    centers = kmeans.cluster_centers_

    # ── Label glare clusters (excluded from ratio) ──
    glare_clusters = {
        i for i in range(N_CLUSTERS)
        if centers[i][1] < GLARE_SAT_MAX and centers[i][2] > GLARE_VAL_MIN
    }

    # ── Score remaining clusters, split at median ──
    scores       = {i: health_score(centers[i]) for i in range(N_CLUSTERS) if i not in glare_clusters}
    median_score = float(np.median(list(scores.values()))) if scores else 0

    cluster_labels = {}
    for i in range(N_CLUSTERS):
        if i in glare_clusters:
            cluster_labels[i] = "glare"
        elif scores.get(i, 0) >= median_score:
            cluster_labels[i] = "healthy"
        else:
            cluster_labels[i] = "damaged"

    # ── Count pixels ──
    healthy_px = sum(int(np.sum(labels == i)) for i, lbl in cluster_labels.items() if lbl == "healthy")
    damaged_px = sum(int(np.sum(labels == i)) for i, lbl in cluster_labels.items() if lbl == "damaged")
    glare_px   = sum(int(np.sum(labels == i)) for i, lbl in cluster_labels.items() if lbl == "glare")
    leaf_px    = int(len(leaf_pixels))
    total      = healthy_px + damaged_px

    healthy_pct = round(100 * healthy_px / total, 2) if total else 0
    damaged_pct = round(100 * damaged_px / total, 2) if total else 0

    result = {
        "file":             os.path.basename(image_path),
        "leaf_pixels":      leaf_px,
        "healthy_green_px": healthy_px,
        "damaged_brown_px": damaged_px,
        "glare_px":         glare_px,
        "healthy_green_%":  healthy_pct,
        "damaged_brown_%":  damaged_pct,
    }

    # ── Save debug image ──
    if SAVE_DEBUG:
        os.makedirs(DEBUG_FOLDER, exist_ok=True)

        debug_img = cv2.addWeighted(img, 0.3, np.zeros_like(img), 0.7, 0)
        debug_img[leaf_mask > 0] = img[leaf_coords[0], leaf_coords[1]]

        for i, lbl in cluster_labels.items():
            idxs = np.where(labels == i)[0]
            rows, cols = leaf_coords[0][idxs], leaf_coords[1][idxs]
            if lbl == "healthy":
                debug_img[rows, cols] = [0,   220,  50]   # green
            elif lbl == "damaged":
                debug_img[rows, cols] = [30,  100, 220]   # orange-red
            else:
                debug_img[rows, cols] = [255, 255, 255]   # white = glare

        fname = os.path.splitext(os.path.basename(image_path))[0] + "_debug.png"
        cv2.imwrite(os.path.join(DEBUG_FOLDER, fname), debug_img)

    return result


def main():
    print(f"\n Leaf Analyzer — scanning '{IMAGES_FOLDER}'\n")

    if not os.path.isdir(IMAGES_FOLDER):
        print(f"[ERROR] Folder not found: '{IMAGES_FOLDER}'")
        print("        Update IMAGES_FOLDER at the top of this script.")
        return

    image_files = [
        os.path.join(IMAGES_FOLDER, f)
        for f in sorted(os.listdir(IMAGES_FOLDER))
        if f.lower().endswith(SUPPORTED_EXTENSIONS)
    ]

    if not image_files:
        print(f"[ERROR] No images found. Supported formats: {SUPPORTED_EXTENSIONS}")
        return

    print(f"Found {len(image_files)} image(s). Processing...\n")

    results = []
    for i, path in enumerate(image_files, 1):
        print(f"  [{i}/{len(image_files)}] {os.path.basename(path)}", end=" ... ")
        result = analyze_image(path)
        if result:
            results.append(result)
            print(f"healthy={result['healthy_green_%']}%  damaged={result['damaged_brown_%']}%  glare={result['glare_px']}px")

    if not results:
        print("\n[!] No images were successfully processed.")
        return

    fieldnames = ["file", "leaf_pixels", "healthy_green_px", "damaged_brown_px",
                  "glare_px", "healthy_green_%", "damaged_brown_%"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\n Done! Results saved to: {OUTPUT_CSV}")
    if SAVE_DEBUG:
        print(f"🔍 Debug images saved to:  {DEBUG_FOLDER}/")


if __name__ == "__main__":
    main()
