import numpy as np
from pathlib import Path

#TODO
# tidy up in comparison with other files

# Die Konstanten der Config pro Observation mitspeichern, 
# wenn du das noch nicht tust. Das ist der Schutz, 
# falls du mitten am Tag eine Schwelle änderst. 
# Der Encoder vergleicht aktuell nur die Kameraeinstellungen.

# general
ROUND_DECIMALS = 2 # rounding floats after decimal point

# camera
CAMERA_DEVICE = "/dev/video0"
CAMERA_RES_W = 1280
CAMERA_RES_H = 720
CAMERA_FPS = 30
CAMERA_TARGET_BRIGHTNESS_DEF = 120.0 # mean value target brightness of exposure
CAMREA_FIXED_EXPOSURE_DEF = 150 #  exposure time in ms
CAMERA_WB_TEMP_DEF = 4500 # white balance in kelvin
CAMERA_IMG_SEQU_AMT_DEF = 3 # amount of images in sequence
CAMERA_IMG_SEQU_STEP_DEF = 1 # skipped images in sequence at 30 FPS
CAMERA_GAIN_MIN = 0
CAMERA_GAIN_MAX = 64

# analyzer
# numerical analysis
#HISTOGRAM_OVERALL_BINS_DEF = 32 # amount of histogram bins in overall analysis
EDGES_T_LOWER_DEF = 50 # overall edge detection lower end
EDGES_T_UPPER_DEF = 150 # overall edge detection upper end
THRESH_CLIPPED_DEF = 5 # brightness value low/high seen as clipped
THRESH_AREA_CLIPPED_DEF = 500 # area of pixels marked as clipped
# n_fields
HISTOGRAM_FIELDS_BINS_DEF = 16 # amount of histogram bins in spatial analysos
FIELDS_ROWS_DEF = 4 # rows of spatial analysis
FIELDS_COLS_DEF = 4 # cols of spatial analysis
THRESH_AREA_CLIPPED_FIELDS_DEF = 50 # min area that is recognized as clipped per field
PEAK_MIN_SHARE_DEF = 0.05 # min amount of pixels of histogram peak in cell
PEAK_MAX_AMOUNT_DEF = 2 # max amount of biggest historgam peaks returned
FIELDS_EDGE_MIN_STRENGTH_DEF = 6.0  # Graustufen Änderung pro Pixel x Gewicht (1-100)
FIELDS_EDGE_DIRECTION_RATIO_DEF = 1.5 # Verhältnis: detection senkrecht oder vertikal?
# motion analysis
MOVEMENT_MASK_THRESH_DEF = 25 # delta thresh between pixels in frame differencing
MOTION_MASK_MIN_AREA_DEF = 500 # the minimum area of motion area that will be seen as movement
MOTION_MASK_MERGE_DISTANCE_DEF = 20 # dilate; gaps in px that will be fused with other areas of mask
MIN_PX_MOTION_THRESH_DEF = 80 # minimum of counted pixels in movement area for o-flow calc

# object detection
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mobilenet_ssd" / "ssd-mobilenet-v2.onnx"
LABEL_PATH = Path(__file__).resolve().parent.parent / "models" / "mobilenet_ssd" / "mscoco_label_map.pbtxt"
CONFIDENCE_THRESHOLD = 0.3 # lower: more objects classified as detections
NMS_THRESHOLD = 0.15 # higher: more overlapping boxes remain, lower - more are deleted
FEATURE_MAPS = [19, 10, 5, 3, 2, 1]
SCALES  = np.linspace(0.2, 0.95, 6)