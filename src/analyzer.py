import cv2
import numpy as np
import math

from filesystem import save_image_in_archive
from config import (HISTOGRAM_OVERALL_BINS_DEF, 
                    HISTOGRAM_FIELDS_BINS_DEF,
                    EDGES_T_LOWER_DEF,
                    EDGES_T_UPPER_DEF,
                    THRESH_CLIPPED_DEF,
                    THRESH_AREA_CLIPPED_DEF,
                    FIELDS_ROWS_DEF, 
                    FIELDS_COLS_DEF, 
                    #FIELDS_EDGE_MIN_STRENGTH_DEF,
                    #FIELDS_EDGE_DIRECTION_RATIO_DEF,
                    PEAK_MIN_SHARE_DEF,
                    THRESH_AREA_CLIPPED_FIELDS_DEF,
                    ROUND_DECIMALS, 
                    MOVEMENT_MASK_THRESH_DEF, 
                    MOTION_MASK_MIN_AREA_DEF, 
                    MOTION_MASK_MERGE_DISTANCE_DEF, 
                    MIN_PX_MOTION_THRESH_DEF)

# for testing
import camera

# TODO 
# previous analysis
# - Changes bounding boxes (compare to previous observation image)

# TOTELL
# tell agent rounding params and params of data, and step value!
# tell agent coordinate system logic
# agent has to reverse engineer the id of each cell in spatial analysis
# movement vector: relative Bewegungsanalyse innerhalb einer Bildsequenz!
# bbox_motion_pixel_count ist keine Objektgröße, sondern die Anzahl der als bewegt erkannten Pixel innerhalb einer Bounding Box. Das sollte in der späteren Agent-Dokumentation klar definiert sein.
# Für die Spatial Analysis würde ich die Zuordnung der 16 Felder zu den Rasterpositionen explizit dokumentieren (beispielsweise zeilenweise von links oben nach rechts unten).
# Objekte: Modell, Schwellenwerte
# Achsen, Zellreihenfolge, Rundung
# Bounding-Box-Format: [x, y, w, h] 
# koordinaten beziehen sich auf die ausgangsgröße / Resolution
# Sobel Edge Analysis in n_fields
# changes beinhaltet auch wechsel in der lichtsituation

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def round_histogram(histogram, decimals=ROUND_DECIMALS):
    return [round(float(value), decimals) for value in histogram]

# ==========================================
# SINGLE IMAGE OVERALL ANALYSIS
# ==========================================

def analyze_saturation(img):
    # Convert the image from BGR to HSV = Hue Saturation BrightnessValue
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Calculate the average saturation (0.0 - 1.0).
    # array: [[ROW],[ROW],]; ROW: [PX],[PX],; PX: [H,S,V]
    # Array-Slicing-Operation: hsv[height, width, channel]
    # all rows, all pixels, only channel 1 (S); np-array
    # img[0, 1, 2] = img[0][1][2] = 1st row, 2nd pixel, 3rd channel
    # np.mean = avging all saturation values
    # / 255 = normalizing for numbers 0-1
    saturation = np.mean(hsv[:, :, 1]) / 255

    return float(saturation)

def analyze_entropy(img):
    # Low entropy: few different brightness values.
    # High entropy: a broader, more complex distribution of brightness.

    # Convert the image to grayscale.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Calculate the normalized brightness histogram.
    # hist = how often are certain brightness values present
    # [0] = channel (only), None = no mask / all pixels
    # [256] = amt of histogram bins, [0, 256] = analysis value range
    # 256 bins = every value gets its own bin 
    histogram = cv2.calcHist([gray], [0], None, [256], [0, 256])
    # .sum adds all entries of historgam 
    # divide every entry in histogram by total sum
    # = get probability for every brightness value
    probabilities = histogram / histogram.sum()

    # Ignore empty bins to avoid log2(0).
    # Boolean Indexing in NumPy
    probabilities = probabilities[probabilities > 0]

    # Calculate Shannon entropy in bits
    # 0 bit = black image, 1 bit = black / white halves img
    # 8 bit = equally distributed 256 brightness vals in img
    entropy = -np.sum(probabilities * np.log2(probabilities))

    return float(entropy)

def analyze_edge_density(img, save_edges_in_archive=False):
    # Blur first so sensor noise is not counted as edges.
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    
    # Canny marks edge pixels white; thresholds 50/150 are common starting values.
    # T_lower: Lower threshold value in Hysteresis Thresholding.
    # T_upper: Upper threshold value in Hysteresis Thresholding.
    # Returns an image with detected edges where edges are marked in white (255) and non-edges in black (0
    edges = cv2.Canny(gray, EDGES_T_LOWER_DEF, EDGES_T_UPPER_DEF)
    
    if (save_edges_in_archive):
        save_image_in_archive(edges, "_edges")

    # Share of edge pixels (0 = flat image, higher = more detail).
    return float(np.count_nonzero(edges) / edges.size)

def analyze_color_histogram(img, bins):
    # Convert BGR to RGB for clearly named color channels.
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    histogram = {} # dict

    # Calculate a normalized histogram for each color channel.
    # channel = 0,1,2 name = enum
    for channel, name in enumerate(["red", "green", "blue"]):
        values = cv2.calcHist([rgb], [channel], None, [bins], [0, 256])
        # calculate relative amount (probability), not absolute counts
        # does not specify for a certain resolution
        values = values / values.sum()

        histogram[name] = round_histogram(values.flatten())

    return histogram

def analyze_brightness_histogram(img, bins):
    # Convert the image to grayscale.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Calculate a normalized brightness histogram.
    histogram = cv2.calcHist([gray], [0], None, [bins], [0, 256])
    # calculate relative amount (probability), not absolute counts
    # does not specify for a certain resolution
    histogram = histogram / histogram.sum()

    return round_histogram(histogram.flatten())

def get_clipped_bounding_boxes(img, save=False, threshold=THRESH_CLIPPED_DEF, min_area=THRESH_AREA_CLIPPED_DEF):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Maske für schwarze (unterbelichtete) Bereiche: Werte <= threshold
    _, black_mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)

    # 2. Maske für weiße (überbelichtete) Bereiche: Werte >= (255 - threshold)
    _, white_mask = cv2.threshold(gray, 255 - threshold, 255, cv2.THRESH_BINARY)

    def extract_components(mask):
        # Findet zusammenhängende Komponenten inkl. Bounding Box und exakter Pixelanzahl
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        results = []
        
        # Index 0 ist immer der Hintergrund (schwarze Pixel in der Maske), daher Start bei 1
        for i in range(1, num_labels):
            pixel_count = int(stats[i, cv2.CC_STAT_AREA])
            if pixel_count >= min_area:
                x = int(stats[i, cv2.CC_STAT_LEFT])
                y = int(stats[i, cv2.CC_STAT_TOP])
                w = int(stats[i, cv2.CC_STAT_WIDTH])
                h = int(stats[i, cv2.CC_STAT_HEIGHT])
                
                results.append({
                    "bounding_box": (x, y, w, h),
                    "clipped_pixels": pixel_count
                })
        return results

    boxes = {
        "black": extract_components(black_mask),
        "white": extract_components(white_mask)
    }

    if save:
        output_image = gray.copy()

        # Schwarze Bereiche -> schwarz
        for item in boxes["black"]:
            x, y, w, h = item["bounding_box"]
            cv2.rectangle(output_image, (x, y), (x + w, y + h), (0, 0, 0), 1)

        # Weiße Bereiche -> weiss
        for item in boxes["white"]:
            x, y, w, h = item["bounding_box"]
            cv2.rectangle(output_image, (x, y), (x + w, y + h), (255, 255, 255), 1)

        save_image_in_archive(output_image, "_clipped")

    return boxes

def analyze_single_image(img, histogram_bins=HISTOGRAM_OVERALL_BINS_DEF, save_interim=True):
    # Collect all single-image analysis results.
    analysis = {
        "saturation_normalized": round(analyze_saturation(img), ROUND_DECIMALS),
        "entropy_shannon_bits": round(analyze_entropy(img), ROUND_DECIMALS),
        #f"color_histogram_{histogram_bins}_bins_probabilities": analyze_color_histogram(img, histogram_bins),
        #f"brightness_histogram_{histogram_bins}_bins_probabilities": analyze_brightness_histogram(img, histogram_bins),
        "edge_pixels_normalized": round(analyze_edge_density(img, save_interim), ROUND_DECIMALS),
        f"clipped_thresh_{THRESH_CLIPPED_DEF}_min_area_{THRESH_AREA_CLIPPED_DEF}": get_clipped_bounding_boxes(img, save_interim)
    }

    return analysis

# ==========================================
# N_FIELDS SPATIAL METRICS ANALYSIS
# ==========================================

def get_mean_brightness(gray_field_img):
    # Average gray value of the cell (0-255).
    return round(float(gray_field_img.mean()), ROUND_DECIMALS)

def get_contrast(gray_field_img):
    # Standard deviation of gray values (0-255 scale), low = flat area.
    return round(float(gray_field_img.std()), ROUND_DECIMALS)

def get_average_rgb(field_img):
    # cv2.mean gives the average per channel in BGR order (4th value unused).
    b_mean, g_mean, r_mean, _ = cv2.mean(field_img)
    return [int(round(r_mean)), int(round(g_mean)), int(round(b_mean))]

def describe_pixel_mask(mask, x_offset, y_offset, min_area):
    # mask = True for every pixel that belongs to the group (dark or bright).
    # px_amount = how many pixels of the cell are in the group, all blobs together.
    px_amount = int(np.count_nonzero(mask))

    biggest_area = 0
    center = None

    # Nothing in the mask: skip the blob search.
    if px_amount > 0:
        # Find connected white pixel spaces (blobs), same idea as findContours.
        # stats[i, CC_STAT_AREA] = pixels of blob i, centroids[i] = its center (x, y).
        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8
        )

        # Label 0 is the black background, so look at labels 1 and up.
        # argmax gives the position of the biggest area (+1 because we skipped label 0).
        if count > 1:
            biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            biggest_area = int(stats[biggest, cv2.CC_STAT_AREA])

            # Center only if the blob is big enough, otherwise it is just noise.
            # The center is relative to the cell, so add the cell offset for whole-image pixels.
            if biggest_area >= min_area:
                center_x, center_y = centroids[biggest]
                center = [
                    int(round(center_x + x_offset)),
                    int(round(center_y + y_offset))
                ]

    return {
        "clipped_px_amount": px_amount,
        "clipped_biggest_blob_px": biggest_area,
        "clipped_biggest_blob_center_px": center
    }

def analyze_dark_pixels(gray_img, x_offset, y_offset, thresh=THRESH_CLIPPED_DEF, min_area=THRESH_AREA_CLIPPED_FIELDS_DEF):
    # Pixels darker than the threshold.
    return describe_pixel_mask(gray_img < thresh, x_offset, y_offset, min_area)

def analyze_bright_pixels(gray_img, x_offset, y_offset, thresh=255 - THRESH_CLIPPED_DEF, min_area=THRESH_AREA_CLIPPED_FIELDS_DEF):
    # Pixels at or above the threshold (same idea as your clipped analysis).
    return describe_pixel_mask(gray_img >= thresh, x_offset, y_offset, min_area)

def find_histogram_peaks(gray_img, bins=HISTOGRAM_FIELDS_BINS_DEF, min_share=PEAK_MIN_SHARE_DEF, max_peaks=2):
    # Normalized brightness histogram of this cell (values add up to 1).
    hist = cv2.calcHist([gray_img], [0], None, [bins], [0, 256]).flatten()
    hist = hist / hist.sum()

    peaks = []

    for i in range(bins):
        # Neighbours of this bin (0 outside the histogram).
        left = hist[i - 1] if i > 0 else 0
        right = hist[i + 1] if i < bins - 1 else 0

        # A peak is bigger than its left and not smaller than its right neighbour,
        # and holds enough of the cell's pixels to matter.
        if hist[i] >= min_share and hist[i] > left and hist[i] >= right:
            # Position = middle of the bin, converted back to a 0-255 gray value.
            position = int(round((i + 0.5) * 256 / bins))
            peaks.append({
                "brightness_0_255": position,
                "share": round(float(hist[i]), ROUND_DECIMALS)
            })

    # Sortieren. peaks.sort(key=lambda p: p["share"], reverse=True) heißt:
    # Sortiere die Liste nach dem Wert share jeder Spitze, die größte 
    # zuerst. lambda p: ... ist nur eine kleine namenlose Funktion, 
    # die für jede Spitze p den Sortierwert liefert. Dann bleiben die 
    # ersten max_peaks übrig.
    peaks.sort(key=lambda p: p["share"], reverse=True)
    return peaks[:max_peaks]


# Sobel: Wie schnell ändert sich die Helligkeit? 
# Sobel legt ein 3x3-Raster über jeden Pixel und vergleicht die Seiten. 
# Für die x-Richtung heißt das ungefähr: rechte Spalte minus linke Spalte 
# (die mittlere Zeile zählt doppelt).
# grad_y macht dasselbe von oben nach unten. Der Typ CV_32F 
# (Kommazahlen mit Vorzeichen) ist nötig, weil ein normales Bild (uint8) 
# keine negativen Werte speichern kann.
def analyze_cell_edges(gray_img, 
                       #min_strength=FIELDS_EDGE_MIN_STRENGTH_DEF, 
                       #direction_ratio=FIELDS_EDGE_DIRECTION_RATIO_DEF
                       ):
    # Blur first, otherwise sensor noise counts as edges.
    blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)

    # Sobel measures how fast brightness changes: x = left-right, y = up-down.
    # Strong x change means vertical lines, strong y change means horizontal lines.
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)

    strength_x = float(np.abs(grad_x).mean())
    strength_y = float(np.abs(grad_y).mean())
    strength = (strength_x + strength_y) / 2

    # Decide the dominant direction without angle math.
    # if strength < min_strength:
    #     direction = "none"
    # elif strength_x > direction_ratio * strength_y:
    #     direction = "vertical_edges"
    # elif strength_y > direction_ratio * strength_x:
    #     direction = "horizontal_edges"
    # else:
    #     direction = "mixed"

    return {
        "strength_sobel": round(strength, ROUND_DECIMALS),
        # "direction": direction
    }

def analyze_n_fields(
    img,
    num_fields_rows=FIELDS_ROWS_DEF,
    num_fields_cols=FIELDS_COLS_DEF,
    dark_thresh=THRESH_CLIPPED_DEF,
    bright_thresh=255-THRESH_CLIPPED_DEF,
    min_area=THRESH_AREA_CLIPPED_FIELDS_DEF,
    peak_bins=HISTOGRAM_FIELDS_BINS_DEF,
    peak_min_share=PEAK_MIN_SHARE_DEF,
    #edge_min_strength=FIELDS_EDGE_MIN_STRENGTH_DEF,
    #edge_direction_ratio=FIELDS_EDGE_DIRECTION_RATIO_DEF
):
    if num_fields_rows < 1 or num_fields_cols < 1:
        raise ValueError("Number of field rows and columns must be at least 1.")

    # only info for size, not channel
    height, width = img.shape[:2]

    fields = []

    for row in range(num_fields_rows):
        for col in range(num_fields_cols):

            # get the boundaries of each cell in px
            y_start = row * height // num_fields_rows
            y_end = (row + 1) * height // num_fields_rows

            x_start = col * width // num_fields_cols
            x_end = (col + 1) * width // num_fields_cols

            # make image of cell boundaries
            field_img = img[y_start:y_end, x_start:x_end]
            gray_field_img = cv2.cvtColor(field_img, cv2.COLOR_BGR2GRAY)

            # Every analysis has its own function and its own key.
            fields.append({
                "row": row,
                "col": col,
                "mean_brightness_gray_0_255": get_mean_brightness(gray_field_img),
                "average_rgb_0_255": get_average_rgb(field_img),
                "contrast_std_gray_0_255": get_contrast(gray_field_img),
                "dark_pixels_clipped": analyze_dark_pixels(gray_field_img, x_start, y_start, dark_thresh, min_area),
                "bright_pixels_clipped": analyze_bright_pixels(gray_field_img, x_start, y_start, bright_thresh, min_area),
                "histogram_peaks": find_histogram_peaks(gray_field_img, peak_bins, peak_min_share),
                "edges": analyze_cell_edges(gray_field_img, 
                                            #edge_min_strength, 
                                            #edge_direction_ratio
                                            ),
            })

    # The complete result as one dict, thresholds included so the agent can read them.
    n_fields_analysis = {
        "grid": [num_fields_rows, num_fields_cols],
        "cell_order": "row by row, from top-left to bottom-right",
        "cell_size_px": [width // num_fields_cols, height // num_fields_rows],
        "thresholds": {
            "histogram_peak_bins": peak_bins,
            "dark_pixels_below": dark_thresh,
            "bright_pixels_from": bright_thresh,
            "min_blob_area_px_for_center": min_area,
            "peak_min_share": peak_min_share,
            #"edge_min_strength": edge_min_strength,
            #"edge_direction_ratio": edge_direction_ratio
        },
        "fields_analysis_data": fields
    }

    return n_fields_analysis
     


# def analyze_n_fields(
#     img,
#     bins=HISTOGRAM_FIELDS_BINS_DEF,
#     num_fields_rows=FIELDS_ROWS_DEF,
#     num_fields_cols=FIELDS_COLS_DEF
# ):
#     if num_fields_rows < 1 or num_fields_cols < 1:
#         raise ValueError("Number of field rows and columns must be at least 1.")

#     # only info for size, not channel
#     height, width = img.shape[:2]

#     fields = []

#     for row in range(num_fields_rows):
#         for col in range(num_fields_cols):

#             # get the boundaries of each cell in px
#             y_start = row * height // num_fields_rows
#             y_end = (row + 1) * height // num_fields_rows

#             x_start = col * width // num_fields_cols
#             x_end = (col + 1) * width // num_fields_cols

#             # make image of cell boundaries
#             field_img = img[y_start:y_end, x_start:x_end]

#             gray_img = cv2.cvtColor(field_img, cv2.COLOR_BGR2GRAY)

#             # mean = avg brightness 0-255
#             # std = how much birghtness varies (low = more flat)
#             mean_brightness = float(gray_img.mean())
#             contrast = float(gray_img.std())

#             b_mean, g_mean, r_mean, _ = cv2.mean(field_img)

#             # get histogram data of each cell
#             brightness = analyze_brightness_histogram(field_img, bins)
#             color = analyze_color_histogram(field_img, bins)

#             # Store the histogram arrays after one another with decoding info
#             fields.append({
#                 "row": row,
#                 "col": col,
#                 "brightness_histogram": brightness,
#                 "red_histogram": color["red"],
#                 "green_histogram": color["green"],
#                 "blue_histogram": color["blue"],
#                 "mean_brightness_gray_0_255": round (mean_brightness, ROUND_DECIMALS),
#                 "average_rgb_0_255": [int(round(r_mean)), int(round(g_mean)), int(round(b_mean))],
#                 "contrast_std_gray_0_255": round (contrast, ROUND_DECIMALS)
#             })

#     return {
#         "grid": [num_fields_rows, num_fields_cols],
#         "cell_order": "row by row, from top-left to bottom-right",
#         "bins": bins,
#         "fields": fields
#     }

# ==========================================
# MOVEMENT ANALYSIS
# ==========================================

# threshold ändert emfpindlichkeit, ggf anpassen bei höherem gain
# Maske i gehört zu den Bildern i und i+1, anzahl masken = anzahl frames -1
def create_motion_masks(
        img_sequence, 
        threshold=MOVEMENT_MASK_THRESH_DEF, 
        blur_kernel=(5, 5)
        ):

    # Check if enough images are available for frame differencing.
    if img_sequence is None or len(img_sequence) < 2:
        print("[ANALYZER] [MOTION ERR] At least 2 images are required.")
        return []

    motion_masks = []

    for i in range(len(img_sequence) - 1):

        img_a = img_sequence[i]
        img_b = img_sequence[i + 1]

        # Skip failed camera captures.
        if img_a is None or img_b is None:
            print(f"[ANALYZER] [MOTION WARN] Skipping image pair {i}-{i+1}: missing image.")
            motion_masks.append(None) # keep the position, so mask index == pair index
            continue

        # Check if both images have the same dimensions.
        if img_a.shape != img_b.shape:
            print(f"[ANALYZER] [MOTION WARN] Skipping image pair {i}-{i+1}: different dimensions.")
            motion_masks.append(None)
            continue

        # Convert BGR images to grayscale.
        gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

        # Reduce image noise before calculating differences
        # kernel = spatial radius of averaging effect for each pixel
        gray_a = cv2.GaussianBlur(gray_a, blur_kernel, 0)
        gray_b = cv2.GaussianBlur(gray_b, blur_kernel, 0)

        # Calculate absolute pixel differences between both images.
        difference = cv2.absdiff(gray_a, gray_b)

        # Keep only pixel differences above the threshold, everything else black
        _, motion_mask = cv2.threshold(
            difference,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

        motion_masks.append(motion_mask)

        # print(f"[ANALYZER] Motion mask created for pair {i}-{i+1}.")

    return motion_masks


# find connected white pixel spaces in movement masks and define bounding box
# min_area allows for filtering out very small areas like pixel noise from high gain
# result: list of motion regions (box, area) for each mask [[mask1],[mask2],[mask3]]
def find_motion_regions(
        motion_masks, 
        min_area=MOTION_MASK_MIN_AREA_DEF,  
        merge_distance=MOTION_MASK_MERGE_DISTANCE_DEF
        ):

    all_regions = []

    # The "brush": a square of white pixels.
    # Bigger merge_distance = thicker brush = more areas grow together.
    # Return a new array of given shape and type, filled with ones
    # arg #1 = shape of the array, arg #2 = data type (unsigned int 8 bit (256 max))
    kernel = np.ones((merge_distance, merge_distance), np.uint8)

    for i, mask in enumerate(motion_masks):

        # make all white areas thicker, so areas that are
        # close together touch each other and become one area.
        # a pixel element is ‘1’ if atleast one pixel under the kernel is ‘1’.
        thick_mask = cv2.dilate(mask, kernel)

        # normal mask version
        # Find connected external contours in the binary motion mask (white areas)
        # contours, _ = cv2.findContours(
        #     mask,
        #     cv2.RETR_EXTERNAL,
        #     cv2.CHAIN_APPROX_SIMPLE
        # )

        # dilate version
        contours, _ = cv2.findContours(
            thick_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []

        for contour in contours:

            # Calculate the contour area in pixels. (square pixels)
            area = cv2.contourArea(contour)

            # Ignore regions smaller than the configured minimum.
            if area < min_area:
                continue

            # Get bounding box coordinates.
            x, y, width, height = cv2.boundingRect(contour)

            regions.append({
                "bbox": [x, y, width, height],
                "area": area
            })

        all_regions.append(regions)

        # print(
        #     f"[ANALYZER] Image pair {i}: "
        #     f"{len(regions)} motion regions detected."
        # )

    return all_regions

# OPTICAL FLOW: only the boxes of regions, only the white pixels of mask
# returns an array for each image comparison (mask) and all its bounding boxes
# NOT an object tracking, as the same object probably shows up in both arrays
# as it is likely still in the second comparison
def calculate_region_vectors(img_sequence, motion_masks, motion_regions):

    all_vectors = []

    for i, regions in enumerate(motion_regions):

        # original images that belong to this region array / "regions calculation"
        img_a = img_sequence[i]
        img_b = img_sequence[i + 1]

        # Skip failed camera captures and do not mess up index
        if img_a is None or img_b is None:
            all_vectors.append([])
            continue

        # grayscale images, slight blur against noise
        gray_a = cv2.GaussianBlur(cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        gray_b = cv2.GaussianBlur(cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        # get the mask that belongs to this image pair
        mask = motion_masks[i]  

        pair_vectors = []

        # loop through all regions in array of detected regions for this mask
        for region in regions:

            # destructure values from array
            x, y, width, height = region["bbox"]

            # Cut the box area out of both images and out of the mask
            # Slicing: [row_start:row_end, col_start:col_end] -> y first, then x!
            crop_a = gray_a[y:y + height, x:x + width]
            crop_b = gray_b[y:y + height, x:x + width]
            crop_mask = mask[y:y + height, x:x + width]

            # Very small boxes are too small for the flow algorithm
            # also helps agains noise!
            if width < 32 and height < 32:
                print(f"[ANALYZER] [VECTORS WARN] Pair {i}: box {region['bbox']} too small for flow.")
                continue

            # flow[row, col, 0] = dx of this pixel, flow[row, col, 1] = dy.
            # The numbers are common default values for this function.
            flow = cv2.calcOpticalFlowFarneback(
                crop_a, # prev img
                crop_b, # curr img
                None,   # target array or None for new array
                0.5,    # pyramid scale, halved in every step
                3,      # pyramid levels (higher val helps with bigger movements)
                15,     # window size (bigger = smoother, but less details)
                3,      # iterations per pyramid level
                5,      # Größe der Pixel-Nachbarschaft für die Polynom-Approximation
                1.2,    # Standardabweichung des Gauß-Filters
                0       # Steuer-Flags (0 = None)
            )
            # print ("flow result:" , flow)

            # get every pixel that is white in the motion mask (boolean array)
            moving = crop_mask > 0

            motion_pixel_count = int(np.count_nonzero(moving))

            # Too few moving pixels = no reliable result in angles
            # helps agains noise / filters out small areas
            if motion_pixel_count < MIN_PX_MOTION_THRESH_DEF:
                continue

            # Mean of dx and dy over the moving pixels only
            # dx = float(np.mean(flow[:, :, 0][moving]))
            # dy = float(np.mean(flow[:, :, 1][moving]))

            # Get flow values only from the og-img pixels detected as motion.
            dx_values = flow[:, :, 0][moving]
            dy_values = flow[:, :, 1][moving]

            # median instead of mean: the middle position of sorted values
            # higher values do not disturb the result as in mean value
            dx = float(np.median(dx_values))
            dy = float(np.median(dy_values))

            # Length of the arrow (Pythagoras) and its direction in degrees.
            # The y-axis of an image points DOWN, so a negative angle = moving up.
            magnitude = math.sqrt(dx * dx + dy * dy)
            angle = math.degrees(math.atan2(dy, dx))

            pair_vectors.append({
                "flow_analysis_frame_pair": i,
                "bounding_box": region["bbox"],
                "bounding_box_motion_pixels": motion_pixel_count,
                "vector": {
                    "dx_px": round(dx, 2),
                    "dy_px": round(dy, 2),
                    "magnitude_px": round(magnitude, 2),
                    "angle_deg": round(angle, 1)
                }
            })

        all_vectors.append(pair_vectors)
        # print(f"[ANALYZER] Image pair {i}: {len(pair_vectors)} vectors calculated.")

    return all_vectors


def analyze_movement (frame_sequence, 
                      save_masks=False, 
                      save_regions=False):
    # print ("[ANALYZER] creating motion masks..")
    motion_masks = create_motion_masks(frame_sequence)

    # print ("[ANALYZER] calculating motion regions..")
    motion_regions = find_motion_regions(motion_masks)
    # print ("[ANALYZER] motion regions: ", motion_regions)

    # print ("[ANALYZER] calculating motion vectors..")
    motion_analysis = calculate_region_vectors(frame_sequence, motion_masks, motion_regions)
    # print ("[ANALYZER] motion analysis: ", motion_analysis)

    if not any(motion_regions): 
        return motion_analysis

    if save_masks:
        for i, mask in enumerate(motion_masks):
            print (f"\n[ANALYZER] saving motion mask {i} in archive.")
            save_image_in_archive(mask ,f"mask_{i}")

    if save_regions:
        for i, regions in enumerate(motion_regions):
            img = frame_sequence[i].copy()

            for region in regions:

                x, y, width, height = region["bbox"]

                cv2.rectangle(
                    img,
                    (x, y),
                    (x + width, y + height),
                    (255,255,255),
                    1
                )

            print (f"\n[ANALYZER] saving motion regions {i} in archive.")
            save_image_in_archive (img, f"_motion_regions_{i}")

    return motion_analysis

    # ==========================================
    # CHANGES DETECTION
    # ==========================================

def detect_changes(img, 
                   prev_img, 
                   blur_kernel=(5, 5),
                   canny_low=EDGES_T_LOWER_DEF,
                   canny_high=EDGES_T_UPPER_DEF,
                   min_changed_pixels=150,
                   save_interim=True,
                   ):

    if img is None or prev_img is None:
        print("[ANALYZER] [CHANGE WARN] Missing image, no comparison possible.")
        return None

    if img.shape != prev_img.shape:
        print("[ANALYZER] [CHANGE WARN] Images have different dimensions.")
        return None

    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), blur_kernel, 0) 
    prev_gray = cv2.GaussianBlur(cv2.cvtColor(prev_img, cv2.COLOR_BGR2GRAY), blur_kernel, 0) 

    # Make the previous image exactly as bright (on average) as the current one.
    # Without this, Canny finds different edges just because of the brightness.
    # max(..., 1.0) avoids dividing by zero for a completely black image.
    brightness_factor = float(gray.mean()) / max(float(prev_gray.mean()), 1.0)
    prev_gray = cv2.convertScaleAbs(prev_gray, alpha=brightness_factor)

    # Canny turns each image into a black picture with white outlines only.
    # Outlines (structure) stay the same when light changes, brightness does not.
    edges = cv2.Canny(gray, canny_low, canny_high)
    prev_edges = cv2.Canny(prev_gray, canny_low, canny_high)

    # Thicker copies of both edge pictures = tolerance for tiny camera shifts.
    # An edge that moved by 1-2 px still touches its thick twin and is not a change.
    kernel = np.ones((10,  10), np.uint8)
    edges_thick = cv2.dilate(edges, kernel)
    prev_edges_thick = cv2.dilate(prev_edges, kernel)

    # New edge = edge in the current image that is NOT near any old edge.
    # Removed edge = edge in the old image that is NOT near any current edge.
    # bitwise_not flips black and white, bitwise_and keeps pixels white in both.
    new_edges = cv2.bitwise_and(edges, cv2.bitwise_not(prev_edges_thick))
    removed_edges = cv2.bitwise_and(prev_edges, cv2.bitwise_not(edges_thick))

    # One mask with every changed edge pixel (new or removed).
    changed_mask = cv2.bitwise_or(new_edges, removed_edges)

    # Reuse your function: it thickens the mask, finds connected areas and boxes.
    # It expects a list of masks, so we pass one and take the first result.
    # min_area=0 because we filter by changed pixels below.
    regions = find_motion_regions(
        [changed_mask],
        min_area=0,
    )[0]

    changed_regions = []

    for region in regions:
        x, y, width, height = region["bbox"]

        # Count the white pixels inside the box, on the thin (not thickened) masks.
        # Slicing: [row_start:row_end, col_start:col_end] -> y first, then x!
        new_px = int(np.count_nonzero(new_edges[y:y + height, x:x + width]))
        removed_px = int(np.count_nonzero(removed_edges[y:y + height, x:x + width]))
        changed_px = new_px + removed_px

        # Too few changed pixels = probably leftover noise, skip this box.
        if changed_px < min_changed_pixels:
            continue

        changed_regions.append({
            "bounding_box": region["bbox"],
            "amount_changed_pixels": changed_px
        })

    # Save the changed-edge mask to look at it while tuning the thresholds.
    if save_interim:
        for region in changed_regions:
        
            x, y, width, height = region["bounding_box"]

            cv2.rectangle(
                changed_mask,
                (x, y),
                (x + width, y + height),
                (255,255,255),
                1
            )

        save_image_in_archive(changed_mask, "changes_mask")

    return {
        "changed_regions": changed_regions,
        "changed_pixels_total": int(np.count_nonzero(changed_mask)),
        "previous_to_current_brightness_factor": round(brightness_factor, ROUND_DECIMALS)
    }
    

if __name__ == "__main__":

    test_all = False

    image_path = "media/2026-11-28/2026-11-28-13-37-38.jpg"
    prev_image_path = "media/2026-11-28/2026-11-28-13-35-14.jpg"

    img = cv2.imread(image_path)
    prev_img = cv2.imread(prev_image_path)
    
    changes = detect_changes(img, prev_img)
    print ("changes:", changes)


    if (test_all):

        # ==============================
        # CAMERA INITIALIZATION
        # ==============================

        print("[CAMERA] Initializing camera...")
        camera_device = camera.initialize_camera()

        try:

            # ==============================
            # CAMERA CALIBRATION
            # ==============================

            print("[CAMERA] Starting calibration...")
            calibration = camera.calibrate_gain(camera_device)

            print("[CAMERA] Calibration values:", calibration)

            # ==============================
            # CAPTURE IMAGE SEQUENCE
            # ==============================

            print("[CAMERA] Capturing image sequence...")

            frame_sequence, step = camera.capture_n_images(camera_device)

            print(f"[CAMERA] Captured {len(frame_sequence)} images.")
            print(f"[CAMERA] Step: {step}")

        finally:
            # Always release the camera after capture.
            camera_device.release()
            print("[CAMERA] Camera released.")

        # ==============================
        # MOVEMENT ANALYSIS TEST
        # ==============================

        movement_data = analyze_movement (frame_sequence, True, True)