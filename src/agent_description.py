# One description per node NAME. The encoder stops if a name has none.
# Coordinates: x goes right, y goes down, (0, 0) is the top-left corner.
# "Full image" size and other fixed values are listed under CONSTANTS.

BOX = "[x, y, width, height] in pixels of the full image."

DESCRIPTIONS = {
    # --- top level ---
    "observation_id": "Running number of the observation.",
    "timestamp": "Local time of the observation: year-month-day-hour-minute-second.",
    "camera_settings": "Camera values that changed between observations. Fixed settings are in CONSTANTS.",
    "gain": "Camera amplification, 0 to 64. A high gain makes the picture brighter but also noisier.",
    "mean_brightness_gray": "Average gray level, 0 (black) to 255 (white). In camera_settings for the whole image, in spatial_analysis for one cell.",
    "clipped": "Share, 0 to 1, of the whole image that is almost white (no detail left).",

    # --- whole image ---
    "overall_analysis": "Values describing the whole image.",
    "saturation": "Average color strength of the whole image, 0 = gray, 1 = fully colored.",
    "shannon_entropy": "How widely the gray levels are spread, in bits, 0 to 8. Says nothing about image content. Values above 7 are normal for everyday scenes.",
    "edge_density": "Share, 0 to 1, of pixels that lie on an edge (outline). Higher = more fine structure.",

    # --- 4 x 4 cells ---
    "spatial_analysis": "The image divided into equal cells. Cells run row by row from the top-left to the bottom-right. Grid and cell size are in CONSTANTS.",
    "average_rgb": "[red, green, blue] average color of the cell, each 0 to 255.",
    "contrast_std_gray": "How much the gray levels vary inside the cell. Low = even flat area, high = strong light and dark differences.",
    "near_black_pixels": "Pixels of the cell that are almost black (below the dark threshold in CONSTANTS).",
    "near_white_pixels": "Pixels of the cell that are almost white (from the bright threshold in CONSTANTS).",
    "pixel_count": "Number of pixels of the cell in this group, all connected areas together.",
    "largest_blob_area": "Number of pixels of the biggest connected area of this group.",
    "largest_blob_center": "[x, y] in pixels of the full image, middle of the biggest connected area. null if that area is smaller than the minimum area in CONSTANTS.",
    "histogram_peaks": "The most common brightness ranges of the cell, biggest first, at most 2. Empty list = no range holds enough pixels.",
    "histogram_peak_position": "Middle gray level, 0 to 255, of the brightness range. The ranges are 16 gray levels wide.",
    "share": "Share, 0 to 1, of the cell's pixels that lie in that brightness range.",
    "edges_strength_sobel": "Average strength of brightness changes in the cell, in gray levels per pixel (not 0 to 1). Below about 6 = smooth area, above about 20 = many sharp edges.",

    # --- movement between neighbouring frames ---
    "motion_analysis": "Moving regions found by comparing two neighbouring frames of the short sequence. Empty list = compared, nothing moved. null = comparison not possible.",
    "image_pair": "Positions [first, second] of the two compared frames in the sequence. The frames are frame_step / fps seconds apart (see CONSTANTS).",
    "motion_vector_data": "Position and movement of one moving region.",
    "motion_bounding_box": "Box around the moving region. " + BOX,
    "motion_pixels": "Number of pixels inside the box that changed between the two frames. This is not the size of an object.",
    "motion_vector_dx": "Average horizontal movement in pixels per frame pair. Positive = right, negative = left.",
    "motion_vector_dy": "Average vertical movement in pixels per frame pair. Positive = down, negative = up.",
    "motion_vector_magnitude": "Length of the movement in pixels per frame pair. Values below about 0.5 can be noise.",
    "motion_vector_angle": "Direction of the movement in degrees. 0 = right, 90 = down, -90 = up, 180 or -180 = left.",

    # --- change since the previous observation ---
    "detected_changes": "Comparison with the image of the previous observation. null = there was no previous image.",
    "changed_regions": "Areas where outlines appeared or disappeared since the previous image. Empty list = no area large enough.",
    "change_bounding_box": "Box around a changed area. " + BOX + " A moved object shows its old and its new position in one box.",
    "changed_pixels": "Number of changed outline pixels inside the box. Outlines are thin lines, so this is not an area.",
    "changed_pixels_total": "Changed outline pixels in the whole image, including areas too small to be listed in changed_regions.",
    "brightness_factor_previous_current": "Average brightness of the current image divided by the previous one. 1.0 = equal, 1.04 = 4 percent brighter than before.",

    # --- object recognition ---
    "detected_objects": "Objects found by an image recognition model that only knows 80 everyday categories (person, chair, cup, ...). Empty list = none found. Not finding something does not mean it is not there.",
    "object_label": "Name of the recognized category.",
    "confidence_score": "How sure the model is, 0 to 1. Below 0.5 is a weak guess.",
    "object_bounding_box": "Box around the object. " + BOX
}