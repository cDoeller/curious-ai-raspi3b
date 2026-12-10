
import config
from database import get_daily_observations

def encode_daily_observations(observations):

    # Meanings are defined once and reused by every observation.
    # Unknown fields receive a placeholder instead of an invented meaning.
    field_meanings = {
        "timestamp": "timestamp of observation",
        "camera_settings": "Settings for observation",
        "gain": "Camera sensor gain",
        "mean_brightness_gray": "Mean grayscale brightness",
        "clipped": "Share of the whole image occupied by almost white pixels without visible detail.",        "overall_analysis": "Analysis of complete image.",
        "saturation": "Mean image saturation.",
        "shannon_entropy": "Image information entropy.",
        "edge_density": "Normalized density of edges.",
        "spatial_analysis": "Analysis of spatial regions, order in conventions.",
        "average_rgb": "Mean red, green and blue intensity as [r,g,b].",
        "contrast_std_gray": "Standard deviation grayscale intensity.",
        "near_black_pixels": "Pixels below dark threshold.",
        "pixel_count": "Number of pixels.",
        "largest_blob_area": "Pixel area of largest connected region.",
        "largest_blob_center": "Center coordinates largest connected region in entire image frame.",
        "near_white_pixels": "Pixels above bright threshold.",
        "histogram_peaks": "Peaks in grayscale histogram as [position, share].",
        "histogram_peak_position": "Grayscale position of histogram peak.",
        "share": "Normalized share of histogram peak.",
        "edges_strength_sobel": "Mean brightness change per pixel in gray levels. This is not a normalized value between 0 and 1.",
        "motion_analysis": "Relative motion analysis within a sequence of frame pairs.",
        "image_pair": "Indices of compared images.",
        "motion_bounding_box": "Bounding box of motion region.",
        "motion_pixels": "Motion pixels of detected region, not total size of moving object.",
        "motion_vector_dx": "Horizontal movement vector.",
        "motion_vector_dy": "Vertical movement vector.",
        "motion_vector_magnitude": "Magnitude of movement vector.",
        "motion_vector_angle": "Direction of movement vector.",
        "detected_changes": "Edge comparison with previous observation, can include changes in lighting.",
        "changed_regions": "Regions with detected changes.",
        "change_bounding_box": "Bounding box of changed region.",
        "changed_pixels": "Number of changed outline pixels, not the area of a solid region.",
        "changed_pixels_total": "Total changed pixels including skipped areas that are too small for bounding boxes.",
        "brightness_ratio_current_to_previous": "Current brightness divided by previous brightness.",
        "detected_objects": "Objects identified by ssd-mobilenet-v2.",
        "object_label": "Object class label.",
        "confidence_score": "Confidence of object detection.",
        "object_bounding_box": "Bounding box of detected object."
    }

    # The schema is collected across all observations.
    # Dictionary insertion order preserves the order of first occurrence.
    schema_fields = {}
    encoded_observations = []

    def register_field(node, path):

        name = node["name"]
        field_format = node["format"]
        unit = node["unit"]

        # Every field is identified by its complete path.
        # This allows identical names in different locations.
        if path not in schema_fields:

            if name not in field_meanings:
                raise ValueError(f"Missing field meaning: {path}")

            schema_fields[path] = {
                "name": name,
                "path": path,
                "format": field_format,
                "unit": unit,
                "meaning": field_meanings.get(
                    name,
                    "undefined"
                ),
                "order": len(schema_fields)
            }

        else:

            # The same field must have the same definition
            # throughout all observations of the day.
            existing = schema_fields[path]

            if (
                existing["name"] != name
                or existing["format"] != field_format
                or existing["unit"] != unit
            ):
                raise ValueError(
                    f"Inconsistent schema definition at: {path}"
                )

    def encode_node(node, path):

        # Register the field before encoding its value.
        register_field(node, path)

        value = node["value"]
        field_format = node["format"]

        # None must remain None, regardless of the field format.
        if value is None:
            return None

        # A record contains named child fields.
        # Their names move into the schema; only their values remain.
        if field_format == "record":

            return [
                encode_node(child, path + "." + child["name"])
                for child in value
            ]

        # Each list entry contains a list of child nodes.
        if field_format == "list":
            return [
                [
                    encode_node(child, path + "[]." + child["name"])
                    for child in entry
                ]
                for entry in value
            ]

        # Ordinary fields contain their value directly.
        return value


    # Process every observation and collect the shared schema.
    for observation in observations:

        encoded = {

            "timestamp": encode_node(
                observation["timestamp"],
                "timestamp"
            ),

            "camera_settings": encode_node(
                observation["camera_settings"],
                "camera_settings"
            ),

            "analysis": [
                encode_node(
                    node,
                    "analysis." + node["name"]
                )
                for node in observation["analysis"]
            ]
        }

        encoded_observations.append(encoded)

    # Convert the schema dictionary into an ordered list.
    return {
        "schema": {
            "path_notation": "[] represents one list entry. Each entry contains its values in schema order.",
            "fields": list(schema_fields.values()),
            "configuration": create_configuration_schema(),
            "conventions": [
                "Image coordinates: origin at top-left; x increases right, y increases down.",
                "Bounding boxes use [x, y, width, height] in full-image pixels.",
                "Movement vectors: positive dx means right, positive dy means down.",
                "Movement angles: 0 degrees = right, 90 = down, -90 = up, 180 or -180 = left.",
                "None means not calculated or not possible; an empty list means calculated but nothing found.",
                "Normalized values in range 0-1.",
                "unsigned_byte_array in range 0-255"
                ]
        },

        "observations": encoded_observations
    }


def create_configuration_schema():

    # Return the relevant configuration values grouped by function.
    # Each parameter contains its name, current value, unit and meaning.

    return {
            "groups": [

                # Camera settings used when capturing observations.
                {
                    "name": "camera",
                    "parameters": [

                        {
                            "name": "resolution",
                            "value": [
                                config.CAMERA_RES_W,
                                config.CAMERA_RES_H
                            ],
                            "unit": "pixels",
                            "meaning": "Image width and height."
                        },
                        {
                            "name": "frame_rate",
                            "value": config.CAMERA_FPS,
                            "unit": "frames_per_second",
                            "meaning": "Camera capture frame rate."
                        },
                        {
                            "name": "target_brightness_gray",
                            "value": config.CAMERA_TARGET_BRIGHTNESS_DEF,
                            "unit": "gray_levels",
                            "meaning": "Target mean grayscale brightness for camera exposure."
                        },
                        {
                            "name": "white_balance_temperature",
                            "value": config.CAMERA_WB_TEMP_DEF,
                            "unit": "kelvin",
                            "meaning": "Fixed camera white balance temperature."
                        },
                        {
                            "name": "image_sequence_length",
                            "value": config.CAMERA_IMG_SEQU_AMT_DEF,
                            "unit": "images",
                            "meaning": "Number of images captured in one observation sequence."
                        },
                        {
                            "name": "image_sequence_step",
                            "value": config.CAMERA_IMG_SEQU_STEP_DEF,
                            "unit": "frames",
                            "meaning": "Number of camera frames skipped between sampled images; 1 means no skipped frame."                        },
                        {
                            "name": "gain_range",
                            "value": [
                                config.CAMERA_GAIN_MIN,
                                config.CAMERA_GAIN_MAX
                            ],
                            "unit": None,
                            "meaning": "Minimum and maximum allowed camera sensor gain."
                        }
                    ]
                },

                # Parameters used for image and spatial analysis.
                {
                    "name": "image_analysis",
                    "parameters": [

                        {
                            "name": "edge_thresholds",
                            "value": [
                                config.EDGES_T_LOWER_DEF,
                                config.EDGES_T_UPPER_DEF
                            ],
                            "unit": "gray_levels",
                            "meaning": "Lower and upper thresholds used for overall edge detection."
                        },
                        {
                            "name": "clipped_threshold",
                            "value": config.THRESH_CLIPPED_DEF,
                            "unit": "gray_levels",
                            "meaning": "Distance from the brightness limits 0 and 255 used to identify clipped pixels."
                        },
                        {
                            "name": "spatial_grid",
                            "value": [
                                config.FIELDS_ROWS_DEF,
                                config.FIELDS_COLS_DEF
                            ],
                            "unit": None,
                            "meaning": "Number of rows and columns in the spatial analysis grid."
                        },
                        {
                            "name": "histogram_bins",
                            "value": config.HISTOGRAM_FIELDS_BINS_DEF,
                            "unit": "bins",
                            "meaning": "Number of histogram bins calculated per spatial field."
                        },
                        {
                            "name": "clipped_area_threshold_per_field",
                            "value": config.THRESH_AREA_CLIPPED_FIELDS_DEF,
                            "unit": "pixels",
                            "meaning": "Minimum clipped pixel area recognized within one spatial field."
                        },
                        {
                            "name": "histogram_peak_min_share",
                            "value": config.PEAK_MIN_SHARE_DEF,
                            "unit": None,
                            "meaning": "Minimum relative share required for a histogram peak to be reported."
                        },
                        {
                            "name": "histogram_peak_max_amount",
                            "value": config.PEAK_MAX_AMOUNT_DEF,
                            "unit": "peaks",
                            "meaning": "Maximum number of histogram peaks reported per spatial field."
                        },
                    ]
                },

                # Parameters used for movement detection between images.
                {
                    "name": "motion_analysis",
                    "parameters": [

                        {
                            "name": "movement_mask_threshold",
                            "value": config.MOVEMENT_MASK_THRESH_DEF,
                            "unit": "gray_levels",
                            "meaning": "Minimum pixel intensity difference required to mark a pixel as movement."
                        },
                        {
                            "name": "motion_mask_min_area",
                            "value": config.MOTION_MASK_MIN_AREA_DEF,
                            "unit": "pixels",
                            "meaning": "Minimum motion region area recognized as movement with cv2.contourArea."
                        },
                        {
                            "name": "motion_mask_merge_distance",
                            "value": config.MOTION_MASK_MERGE_DISTANCE_DEF,
                            "unit": "pixels",
                            "meaning": "Maximum gap bridged when merging nearby motion regions."
                        },
                        {
                            "name": "minimum_motion_pixels_for_optical_flow",
                            "value": config.MIN_PX_MOTION_THRESH_DEF,
                            "unit": "pixels",
                            "meaning": "Minimum number of motion pixels required for optical flow calculation."
                        }
                    ]
                },

                # Parameters used by the object detection model.
                {
                    "name": "object_detection",
                    "parameters": [

                        {
                            "name": "model",
                            "value": config.MODEL_PATH.stem,
                            "unit": None,
                            "meaning": "Object detection model used for identifying objects."
                        },
                        {
                            "name": "confidence_threshold",
                            "value": config.CONFIDENCE_THRESHOLD,
                            "unit": None,
                            "meaning": "Minimum detection confidence required to retain an object."
                        },
                        {
                            "name": "nms_threshold",
                            "value": config.NMS_THRESHOLD,
                            "unit": None,
                            "meaning": "Non-maximum suppression threshold controlling the removal of overlapping object detections."
                        }
                    ]
                }
            ]
        }


if __name__ == "__main__":
    daily_observations = get_daily_observations()
    
    output = encode_daily_observations(daily_observations)

    print (output)