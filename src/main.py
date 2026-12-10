
# TODO 
# clean data output and convert for agent 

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
# welcher zeitabstand zwischen changes detected

from cv2 import imread
from camera import initialize_camera, calibrate_gain, capture_n_images
from database import (save_observation, 
                      get_observation,
                      get_previous_image_path)
from filesystem import (save_image_in_archive,
                        get_now_timestamp)
from analyzer import (analyze_single_image, 
                      analyze_n_fields, 
                      analyze_movement,
                      detect_changes)
from objectdetection import detect_objects

if __name__ == "__main__":

    # ==============================
    # TIMING LOOP
    # ==============================

    # ==============================
    # CAMERA OPERATIONS
    # ==============================

    print ("[CAMERA] initializing camera..")
    camera_device = initialize_camera()

    # calculate gain
    print ("[CAMERA] starting calibration..")
    camera_settings = calibrate_gain(camera_device)
    print("\n[CAMERA] calibration values ", camera_settings)

    # capture n images every x frame
    print ("\n[CAMERA] capturing frame sequence..")
    frame_sequence, step = capture_n_images (camera_device)
    
    last_image = frame_sequence[-1]

    # add step to camera data
    # camera_settings.append({"name": "frame_step", "format": "number", "unit": None, "value": step})
    # camera_settings.append({"name": "frame_sequence_length", "format": "number", "unit": None, "value": len(frame_sequence)})

    print ("[CAMERA] done.")
    camera_device.release()

    # ==============================
    # ARCHIVE IMAGE
    # ==============================

    # save test image last
    print ("[FILE SYSTEM] saving last image..")
    image_path = save_image_in_archive(last_image)

    # ==============================
    # GET PREVIOUS IMAGE
    # ==============================

    previous_image_node = get_previous_image_path()

    previous_last_image = None

    if previous_image_node is not None:
        previous_image_path = previous_image_node["value"]
        previous_last_image = imread(previous_image_path)

    # ==============================
    # MAKE OBSERVATION
    # ==============================
    
    overall_analysis = analyze_single_image(last_image)
    print("\n[MAIN] [ANALYZER] overall analysis: ", overall_analysis)

    spatial_analysis = analyze_n_fields(last_image)
    print("\n[MAIN] [ANALYZER] n fields analysis: ", spatial_analysis)

    motion_analysis = analyze_movement (frame_sequence, True, True)
    print("\n[MAIN] [ANALYZER] motion analysis: ", motion_analysis)

    detected_objects = detect_objects(last_image, True)
    print ("\n[MAIN] [OBJ DETECT] detections: ", detected_objects)

    detected_changes = []
    if previous_last_image is not None:
        detected_changes = detect_changes(last_image, previous_last_image)
        print("\n[MAIN] [ANALYZER] detected changes: ", detected_changes)
    else:
        print("\n[MAIN] no previous image available.")
        detected_changes = None

    # ==============================
    # SAVE DATA
    # ==============================

    # SAVE OBSERVATION IN DB
    print ("\n[MAIN] [DATABASE] saving observation in DB..")

    last_observation = save_observation(
    image_path={"name": "image_path",
                "format": "absolute_path",
                "unit": None,
                "value": image_path},
    camera_settings={"name": "camera_settings",
                     "format": "record",
                     "unit": None,
                     "value": camera_settings},
    analysis=[{"name": "overall_analysis",
               "format": "record",
               "unit": None,
               "value": overall_analysis},

               {"name": "spatial_analysis",
                "format": "list",
                "unit": None,
                "value": spatial_analysis},

                {"name": "motion_analysis",
                 "format": "list",
                 "unit": None,
                 "value": motion_analysis},

                {"name": "detected_changes",
                 "format": "record",
                 "unit": None,
                 "value": detected_changes},

                {"name": "detected_objects",
                 "format": "list",
                 "unit": None,
                 "value": detected_objects},
               ],
    timestamp={"name": "timestamp",
               "format": "Y-m-d-H-M-S",
               "unit": None,
               "value": get_now_timestamp()}
    )

    print (last_observation)

    # analysis={"overall_analysis": overall_analysis,
    #           "spatial_analysis": spatial_analysis,
    #           "motion_analysis": motion_analysis,
    #           "object_detection": detected_objects,
    #           "detected_changes": detected_changes},
    # analysis_version="V1",
    # status="ok",
    # error=None,

    # #retrieve observation from db
    # print ("\n[DATABASE] retrieving observation from DB..")

    # retrieved_observation = get_observation(last_observation["observation_id"])
    # print (retrieved_observation)