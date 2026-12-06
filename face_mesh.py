
import cv2
import mediapipe as mp

# =====================================================
# INPUT SELECTION
# =====================================================

USE_WEBCAM = True
USE_VIDEO = False

VIDEO_PATH = "input.mp4"
OUTPUT_PATH = "output_mesh.mp4"
MODEL_PATH = "face_landmarker.task"

WEBCAM_INDEX = 0

# =====================================================
# MEDIAPIPE CONFIGURATION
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
    min_tracking_confidence=0.5
)

# =====================================================
# INPUT INITIALIZATION
# =====================================================

if USE_WEBCAM == USE_VIDEO:
    raise ValueError("Enable exactly one input mode.")

if USE_WEBCAM:

    cap = cv2.VideoCapture(WEBCAM_INDEX)

    fps = 30.0
    writer = None

else:

    cap = cv2.VideoCapture(VIDEO_PATH)

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        OUTPUT_PATH,
        fourcc,
        fps,
        (width, height)
    )

if not cap.isOpened():
    raise RuntimeError("Could not open input.")

if USE_VIDEO and not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create output video.")

# =====================================================
# FACE MESH PROCESSING
# =====================================================

frame_index = 0

with FaceLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = cap.read()

        if not success:
            break

        height, width = frame.shape[:2]

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Generate timestamp
        timestamp_ms = int(frame_index * 1000 / fps)

        result = landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        # =================================================
        # DRAW FACE MESH
        # =================================================

        if result.face_landmarks:

            for face_landmarks in result.face_landmarks:

                points = []

                for landmark in face_landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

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

        # =================================================
        # OUTPUT
        # =================================================

        if USE_VIDEO:
            writer.write(frame)

        cv2.imshow("Face Mesh Detection", frame)

        frame_index += 1

        # Press Q to exit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# =====================================================
# CLEANUP
# =====================================================

cap.release()

if writer is not None:
    writer.release()

cv2.destroyAllWindows()

print("Processing finished.")
print("Frames processed:", frame_index)

if USE_VIDEO:
    print("Output:", OUTPUT_PATH)
