import cv2
import mediapipe as mp
import numpy as np
import time
import os
from datetime import datetime

# =========================
# INITIAL SETUP
# =========================

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

if not os.path.exists("screenshots"):
    os.makedirs("screenshots")

focus_score = 100
violation_count = 0
distraction_start = None
ALERT_THRESHOLD = 2
focused_frames = 0
start_time = time.time()

#VARIABLES FOR EYE CLOSURE
eye_closed_start = None
EAR_THRESHOLD = 0.20

# =========================
# HELPER FUNCTIONS
# =========================

def get_gaze_ratio(landmarks, frame_width):
    left_corner = landmarks[33].x * frame_width
    right_corner = landmarks[133].x * frame_width
    iris = landmarks[468].x * frame_width
    ratio = (iris - left_corner) / (right_corner - left_corner)
    return ratio


def estimate_head_pose(landmarks, frame):
    h, w, _ = frame.shape

    image_points = np.array([
        (landmarks[1].x * w, landmarks[1].y * h),
        (landmarks[152].x * w, landmarks[152].y * h),
        (landmarks[33].x * w, landmarks[33].y * h),
        (landmarks[263].x * w, landmarks[263].y * h),
        (landmarks[61].x * w, landmarks[61].y * h),
        (landmarks[291].x * w, landmarks[291].y * h)
    ], dtype="double")

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26),
        (43.3, 32.7, -26),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1)
    ])

    focal_length = w
    center = (w / 2, h / 2)

    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")

    dist_coeffs = np.zeros((4, 1))

    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs
    )

    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = angles

    return pitch, yaw, roll


#FUNCTION FOR EYE ASPECT RATIO
def eye_aspect_ratio(landmarks, eye_indices, w, h):
    points = [(landmarks[i].x * w, landmarks[i].y * h) for i in eye_indices]

    v1 = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    v2 = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    h_dist = np.linalg.norm(np.array(points[0]) - np.array(points[3]))

    ear = (v1 + v2) / (2.0 * h_dist)
    return ear


# =========================
# MAIN LOOP
# =========================

while True:
    ret, frame = cap.read()
    if not ret:
        break

    distracted = False
    h, w, _ = frame.shape
    current_time = time.time()

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            landmarks = face_landmarks.landmark

            # GAZE
            ratio = get_gaze_ratio(landmarks, w)
            if ratio < 0.42 or ratio > 0.58:
                distracted = True

            # HEAD POSE
            pitch, yaw, roll = estimate_head_pose(landmarks, frame)

            if pitch > 90:
                pitch -= 180
            elif pitch < -90:
                pitch += 180

            if abs(yaw) > 30 or abs(pitch) > 30:
                distracted = True

            # ================= EYE CLOSURE LOGIC (NEW) =================
            LEFT_EYE = [33, 160, 158, 133, 153, 144]
            RIGHT_EYE = [362, 385, 387, 263, 373, 380]

            left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
            right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0

            if ear < EAR_THRESHOLD:
                if eye_closed_start is None:
                    eye_closed_start = current_time
                elif current_time - eye_closed_start > ALERT_THRESHOLD:
                    distracted = True
            else:
                eye_closed_start = None
            # ===========================================================

    else:
        distracted = True

    # ================= TIME-BASED LOGIC =================
    if distracted:
        if distraction_start is None:
            distraction_start = current_time
        elif current_time - distraction_start > ALERT_THRESHOLD:
            violation_count += 1
            focus_score -= 5
            focus_score = max(0, focus_score)

            filename = f"screenshots/violation_{datetime.now().strftime('%H%M%S')}.png"
            cv2.imwrite(filename, frame)

            distraction_start = None
    else:
        focused_frames += 1
        distraction_start = None

    # ================= FOCUS PERCENTAGE =================
    total_time = current_time - start_time
    focus_percentage = (focused_frames / total_time) * 100 if total_time > 0 else 100
    focus_percentage = min(100, focus_percentage)

    # ================= UI DESIGN =================

    cv2.rectangle(frame, (0, 0), (w, 60), (40, 40, 40), -1)
    cv2.putText(frame, "AI ATTENTION MONITOR",
                (150, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2)

    panel_height = 140
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_height), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    status_text = 'DISTRACTED' if distracted else 'FOCUSED'
    status_color = (0, 255, 0) if not distracted else (0, 0, 255)

    cv2.putText(frame, f"Status: {status_text}",
                (30, h - 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                status_color,
                2)

    cv2.putText(frame, f"Warnings: {violation_count}",
                (30, h - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 165, 255),
                2)

    bar_width = 300
    bar_height = 25
    bar_x = w - bar_width - 40
    bar_y = h - 70

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_width, bar_y + bar_height),
                  (80, 80, 80), -1)

    fill_width = int((focus_score / 100) * bar_width)

    if focus_score > 60:
        bar_color = (0, 255, 0)
    elif focus_score > 30:
        bar_color = (0, 165, 255)
    else:
        bar_color = (0, 0, 255)

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + fill_width, bar_y + bar_height),
                  bar_color, -1)

    cv2.rectangle(frame, (bar_x, bar_y),
                  (bar_x + bar_width, bar_y + bar_height),
                  (255, 255, 255), 2)

    cv2.putText(frame, f"Focus: {focus_score}%",
                (bar_x, bar_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                1)

    cv2.imshow("AI Attention Monitor", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

