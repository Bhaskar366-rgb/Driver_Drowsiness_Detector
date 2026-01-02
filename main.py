import cv2
import dlib
import numpy as np
from scipy.spatial import distance as dist
from imutils import face_utils
import winsound
import os

# ---------------- SETTINGS ----------------
THRESH_EYE = 0.25
FRAME_CHECK = 20
DAT_FILE = "shape_predictor_68_face_landmarks.dat"

# ---------------- EAR ----------------
def calculate_ear(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

# ---------------- LOAD MODELS ----------------
print("[INFO] Loading models...")

if not os.path.exists(DAT_FILE):
    print("[ERROR] shape predictor not found")
    exit()

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(DAT_FILE)

(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("[FATAL] Camera not found")
    exit()

print("[INFO] System Active – Press Q to quit")

flag = 0

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.resize(frame, (640, 480))

    # ✅ THIS IS THE ONLY FORMAT DLIB WANTS
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = np.ascontiguousarray(gray, dtype=np.uint8)

    faces = detector(gray, 0)

    for face in faces:
        shape = predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        ear = (calculate_ear(leftEye) + calculate_ear(rightEye)) / 2.0

        # Draw eyes
        cv2.drawContours(frame, [cv2.convexHull(leftEye)], -1, (0,255,0), 1)
        cv2.drawContours(frame, [cv2.convexHull(rightEye)], -1, (0,255,0), 1)

        if ear < THRESH_EYE:
            flag += 1
            if flag >= FRAME_CHECK:
                cv2.putText(frame, "DROWSINESS ALERT!", (120,60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0,0,255), 2)
                winsound.Beep(1000, 150)
        else:
            flag = 0

        cv2.putText(frame, f"EAR: {ear:.2f}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0,255,0), 2)

    cv2.imshow("Driver Safety System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()