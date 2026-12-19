import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from skimage.morphology import skeletonize

input_folder = r"path/to/input_images"

# Set the folder where all results will be saved.
output_folder = r"path/to/output_results"



# OUTPUT FOLDERS


dt_colormap_folder = os.path.join(output_folder, "distance_transform_colormap1")
visualization_folder = os.path.join(output_folder, "DT_full_visualization")

os.makedirs(output_folder, exist_ok=True)
os.makedirs(dt_colormap_folder, exist_ok=True)
os.makedirs(visualization_folder, exist_ok=True)

results = []

# GET IMAGE FILES


image_extensions = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(image_extensions)]

print("Total images found:", len(image_files))

# PROCESS EACH IMAGE


for filename in image_files:

    print("\nProcessing:", filename)
    img_path = os.path.join(input_folder, filename)

    try:

        # READ IMAGE
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError("Image could not be read.")

        # SMOOTH IMAGE
        blur = cv2.GaussianBlur(img, (11, 11), 0)

        # COLONY DETECTION
        colony = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 5)
        kernel = np.ones((3, 3), np.uint8)
        colony = cv2.morphologyEx(colony, cv2.MORPH_CLOSE, kernel, iterations=1)

        contours, _ = cv2.findContours(colony, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            raise ValueError("No colony detected.")

        main_colony = max(contours, key=cv2.contourArea)

        # COLONY MASK
        colony_mask = np.zeros_like(img)
        cv2.drawContours(colony_mask, [main_colony], -1, 255, -1)

        M = cv2.moments(main_colony)
        if M["m00"] != 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        else:
            cx, cy = img.shape[1] // 2, img.shape[0] // 2

        # BACKGROUND REMOVAL
        bg = cv2.GaussianBlur(blur, (111, 111), 0)
        enhanced = cv2.subtract(blur, bg)
        enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        enhanced = cv2.GaussianBlur(enhanced, (9, 9), 0)

        # THRESHOLD DETECTION
        outside_pixels = enhanced[colony_mask == 0]
        if len(outside_pixels) == 0:
            raise ValueError("No background pixels.")

        p_low = np.percentile(outside_pixels, 55)
        p_high = np.percentile(outside_pixels, 99)
        beta = 0.25
        threshold_val = p_low + beta * (p_high - p_low)

        # HALO DETECTION
        halo_only = np.zeros_like(enhanced)
        halo_only[enhanced >= threshold_val] = 255
        halo_only = cv2.subtract(halo_only, colony_mask)
        halo_only = cv2.medianBlur(halo_only, 3)

        # REMOVE SMALL NOISE
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(halo_only, connectivity=8)
        clean = np.zeros_like(halo_only)

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            x_h, y_h = centroids[i]
            dist = np.sqrt((x_h - cx)**2 + (y_h - cy)**2)

            if area > 500 and dist < 100:
                clean[labels == i] = 255

        halo_only = clean

        # SMALL CONNECTION
        halo_only = cv2.morphologyEx(halo_only, cv2.MORPH_CLOSE, kernel, iterations=1)
        halo_only = cv2.erode(halo_only, np.ones((2, 2), np.uint8), iterations=1)

        # WATER LAYER
        water_layer = halo_only.copy()
        flood = water_layer.copy()
        flood_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), np.uint8)

        cv2.floodFill(flood, flood_mask, (0, 0), 255)
        flood_inv = cv2.bitwise_not(flood)
        water_layer = cv2.bitwise_or(water_layer, flood_inv)
        water_layer = cv2.subtract(water_layer, colony_mask)
        water_layer[water_layer > 0] = 255

        # DISTANCE TRANSFORM
        dist_map = cv2.distanceTransform(water_layer, cv2.DIST_L2, 3)
        thickness_pixels = dist_map[dist_map > 0]

        dr_DT = np.mean(thickness_pixels) if len(thickness_pixels) > 0 else 0
        max_dt = np.max(dist_map)
        um_per_px = 0.31
        dr_DT_um = dr_DT * um_per_px
        max_dt_um = max_dt * um_per_px

        # CENTERLINE
        centerline = skeletonize(water_layer > 0)

        # PREPARE DISPLAY IMAGES
        dt_line_water = cv2.cvtColor(water_layer, cv2.COLOR_GRAY2BGR)
        dt_line_original = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        dt_line_count = 0
        measured_lengths = []

        # SELECT POINTS AROUND THE COMPLETE WATER LAYER

        
        number_of_lines = 20
        ys, xs = np.where(water_layer > 0)
        selected_points = []

        if len(xs) > 0:

            angles = np.mod(np.arctan2(ys - cy, xs - cx), 2 * np.pi)
            bin_edges = np.linspace(0, 2 * np.pi, number_of_lines + 1)

            for b in range(number_of_lines):

                indices = np.where((angles >= bin_edges[b]) & (angles < bin_edges[b + 1]))[0]

                if len(indices) == 0:
                    continue

                best = indices[np.argmax(dist_map[ys[indices], xs[indices]])]
                selected_points.append((int(xs[best]), int(ys[best])))

        # MEASURE DOUBLED DISTANCE AND REMOVE OVERLAP

        occupied_mask = np.zeros_like(water_layer)
        overlap_distance = 5
        overlap_kernel = np.ones((overlap_distance, overlap_distance), np.uint8)

        for px, py in selected_points:

            nearest_distance = float('inf')
            best_angle = None

            for angle in np.linspace(0, 2 * np.pi, 360, endpoint=False):

                dx, dy = np.cos(angle), np.sin(angle)
                x, y = float(px), float(py)
                distance = 0

                while True:
                    x += dx
                    y += dy
                    distance += 1

                    xi, yi = int(round(x)), int(round(y))

                    if xi < 0 or xi >= img.shape[1] or yi < 0 or yi >= img.shape[0]:
                        break

                    if water_layer[yi, xi] == 0:
                        if distance < nearest_distance:
                            nearest_distance = distance
                            best_angle = angle
                        break

            if best_angle is None:
                continue

            d_min = nearest_distance
            full_length = 2 * d_min

            dx, dy = np.cos(best_angle), np.sin(best_angle)
            x1, y1 = int(round(px - d_min * dx)), int(round(py - d_min * dy))
            x2, y2 = int(round(px + d_min * dx)), int(round(py + d_min * dy))

            # CHECK LINE OVERLAPPING
            line_mask = np.zeros_like(water_layer)
            cv2.line(line_mask, (x1, y1), (x2, y2), 255, 3)

            expanded_mask = cv2.dilate(occupied_mask, overlap_kernel)

            if np.any((line_mask > 0) & (expanded_mask > 0)):
                continue

            occupied_mask = cv2.bitwise_or(occupied_mask, line_mask)

            # DRAW RED DOUBLED LINE
            cv2.line(dt_line_water, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.line(dt_line_original, (x1, y1), (x2, y2), (0, 0, 255), 2)

            # YELLOW MIDPOINT
            cv2.circle(dt_line_water, (px, py), 3, (0, 255, 255), -1)
            cv2.circle(dt_line_original, (px, py), 3, (0, 255, 255), -1)

            dt_line_count += 1
            measured_lengths.append(full_length)


        # WATER LAYER BOUNDARIES


        layer_contours, _ = cv2.findContours(water_layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        cv2.drawContours(dt_line_water, layer_contours, -1, (255, 255, 0), 2)
        cv2.drawContours(dt_line_original, layer_contours, -1, (255, 255, 0), 2)

        # GREEN CENTRELINE ONLY IN WATER-LAYER PANEL
        dt_line_water[centerline] = (0, 255, 0)

        # YELLOW COLONY BOUNDARY
        cv2.drawContours(dt_line_water, [main_colony], -1, (0, 255, 255), 2)
        cv2.drawContours(dt_line_original, [main_colony], -1, (0, 255, 255), 2)

        # DISTANCE MAP
        dt_display = dist_map.copy()
        dt_display[water_layer == 0] = np.nan

        # FOUR-PANEL FIGURE


        name = os.path.splitext(filename)[0]
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        axes[0, 0].imshow(enhanced, cmap="gray")
        axes[0, 0].set_title("Enhanced image")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(cv2.cvtColor(dt_line_water, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title(f"Water layer: {number_of_lines} doubled DT lines + centreline")
        axes[0, 1].axis("off")

        im = axes[1, 0].imshow(dt_display, cmap="jet", vmin=0, vmax=max_dt if max_dt > 0 else 1)
        axes[1, 0].set_title(f"Distance map\nMean = {dr_DT:.2f} px | Max = {max_dt:.2f} px")
        axes[1, 0].axis("off")
        fig.colorbar(im, ax=axes[1, 0], fraction=0.046, pad=0.04, label="Distance transform (pixels)")

        axes[1, 1].imshow(cv2.cvtColor(dt_line_original, cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title(f"Original image: {dt_line_count} doubled DT lines (No centreline)")
        axes[1, 1].axis("off")

        fig.suptitle(f"{name} | Lines = {dt_line_count} | Red = doubled distance | Cyan = water boundaries | Green = centreline (top-right only) | Yellow = colony boundary", fontsize=11)

        plt.tight_layout()
        plt.savefig(os.path.join(visualization_folder, f"{name}_DT_20_doubled_lines.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

        # SAVE DISTANCE MAP


        plt.figure(figsize=(8, 8))
        im = plt.imshow(dt_display, cmap="jet", vmin=0, vmax=max_dt if max_dt > 0 else 1)
        plt.colorbar(im, label="Distance transform (pixels)")
        plt.title(f"Distance Map | Mean = {dr_DT:.2f} px")
        plt.axis("off")
        plt.tight_layout()

        plt.savefig(os.path.join(dt_colormap_folder, f"{name}_distance_map.png"), dpi=300, bbox_inches="tight")
        plt.close()


        # RESULTS

        mean_doubled_px = np.mean(measured_lengths) if measured_lengths else 0
        mean_doubled_um = mean_doubled_px * um_per_px

        print("\n========== RESULTS ==========")
        print("Number of doubled lines:", dt_line_count)
        print(f"Mean DT: {dr_DT:.2f} px | {dr_DT_um:.2f} um")
        print(f"Maximum DT: {max_dt:.2f} px | {max_dt_um:.2f} um")
        print(f"Mean doubled thickness: {mean_doubled_px:.2f} px | {mean_doubled_um:.2f} um")

        # STORE RESULTS FOR EXCEL
        results.append({
            "Image Name": filename,
            "Mean DT (pixels)": dr_DT,
            "Mean DT (um)": dr_DT_um,
            "Maximum DT (pixels)": max_dt,
            "Maximum DT (um)": max_dt_um,
            "Number of Measurement Lines": dt_line_count,
            "Mean Doubled Thickness (pixels)": mean_doubled_px,
            "Mean Doubled Thickness (um)": mean_doubled_um
        })

        print("Processing completed:", filename)

    except Exception as e:
        print("Error processing", filename, ":", e)

# SAVE EXCEL FILE


if results:

    df = pd.DataFrame(results)
    excel_path = os.path.join(output_folder, "Distance_Transform_Results.xlsx")

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:

        df[["Image Name", "Mean DT (pixels)", "Mean DT (um)"]].to_excel(writer, sheet_name="Mean DT", index=False)
        df[["Image Name", "Maximum DT (pixels)", "Maximum DT (um)"]].to_excel(writer, sheet_name="Maximum DT", index=False)
        df.to_excel(writer, sheet_name="All Results", index=False)

    print("EXCEL FILE SAVED SUCCESSFULLY")
    print(excel_path)


else:
    print("\nNo results available for Excel.")
