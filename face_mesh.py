
import cv2
import mediapipe as mp
import json

# =====================================================
# CONFIGURATION
# =====================================================

VIDEO_PATH = "input.mp4"
MODEL_PATH = "face_landmarker.task"

JSON_OUTPUT = "tracking_data.json"
VIDEO_OUTPUT = "output_mesh.mp4"

DRAW_MESH = True
SAVE_VIDEO = True

# =====================================================
# MEDIAPIPE SETUP
# =====================================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

FaceConnections = mp.tasks.vision.FaceLandmarksConnections

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_facial_transformation_matrixes=True
)

# =====================================================
# VIDEO INITIALIZATION
# =====================================================

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("Could not open input video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if SAVE_VIDEO:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        VIDEO_OUTPUT,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")
else:
    writer = None

# =====================================================
# TRACKING AND EXPORT
# =====================================================

frame_index = 0
frames_with_face = 0

with FaceLandmarker.create_from_options(options) as landmarker:

    # Stream JSON to disk instead of keeping every frame
    # in memory. Useful for longer videos.

    with open(JSON_OUTPUT, "w", encoding="utf-8") as json_file:

        json_file.write("{\n")

        # Video metadata
        json_file.write('"video": ')
        json.dump({
            "filename": VIDEO_PATH,
            "fps": fps,
            "width": width,
            "height": height
        }, json_file, indent=4)

        json_file.write(',\n"frames": [\n')

        first_frame = True

        while True:

            success, frame = cap.read()

            if not success:
                break

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            timestamp_ms = int(
                frame_index * 1000 / fps
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # -----------------------------------------
            # FRAME DATA
            # -----------------------------------------

            frame_data = {
                "frame": frame_index,
                "timestamp_ms": timestamp_ms,
                "faces": []
            }

            if result.face_landmarks:

                frames_with_face += 1

                for face_index, face_landmarks in enumerate(
                    result.face_landmarks
                ):

                    landmarks_data = []
                    points = []

                    # Extract all facial landmarks
                    for landmark_id, landmark in enumerate(
                        face_landmarks
                    ):

                        pixel_x = int(landmark.x * width)
                        pixel_y = int(landmark.y * height)

                        points.append((pixel_x, pixel_y))

                        landmarks_data.append({
                            "id": landmark_id,

                            # Normalized coordinates
                            "x": landmark.x,
                            "y": landmark.y,
                            "z": landmark.z,

                            # Pixel coordinates
                            "pixel_x": pixel_x,
                            "pixel_y": pixel_y
                        })

                    # Extract 3D facial transformation matrix
                    matrices = result.facial_transformation_matrixes

                    if matrices is not None and face_index < len(matrices):
                        transform_matrix = matrices[face_index].tolist()
                    else:
                        transform_matrix = None

                    frame_data["faces"].append({
                        "face_id": face_index,
                        "landmarks": landmarks_data,
                        "transformation_matrix": transform_matrix
                    })

                    # ---------------------------------
                    # DRAW FACE MESH
                    # ---------------------------------

                    if DRAW_MESH:

                        for connection in FaceConnections.FACE_LANDMARKS_TESSELATION:

                            start = points[connection.start]
                            end = points[connection.end]

                            cv2.line(
                                frame,
                                start,
                                end,
                                (0, 255, 0),
                                1,
                                cv2.LINE_AA
                            )

            # -----------------------------------------
            # EXPORT FRAME DATA
            # -----------------------------------------

            if not first_frame:
                json_file.write(",\n")

            json.dump(frame_data, json_file)

            first_frame = False

            # -----------------------------------------
            # SAVE AND DISPLAY
            # -----------------------------------------

            if SAVE_VIDEO:
                writer.write(frame)

            cv2.imshow("Face Tracking", frame)

            frame_index += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # Close JSON structure
        json_file.write("\n]\n}")
        json_file.flush()

# =====================================================
# CLEANUP
# =====================================================

cap.release()

if writer is not None:
    writer.release()

cv2.destroyAllWindows()

print("\nTracking complete!")
print("Total frames:", frame_index)
print("Frames containing a face:", frames_with_face)
print("Tracking data:", JSON_OUTPUT)

if SAVE_VIDEO:
    print("Processed video:", VIDEO_OUTPUT)
