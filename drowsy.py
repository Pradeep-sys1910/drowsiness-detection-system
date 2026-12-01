import cv2
import dlib
from scipy.spatial import distance
from pygame import mixer

# Initialize sound
mixer.init()
mixer.music.load("music.wav")

# Calculate Eye Aspect Ratio
def calculate_EAR(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear_aspect_ratio = (A + B) / (2.0 * C)
    return ear_aspect_ratio


# Setup camera and dlib
cap = cv2.VideoCapture(0)
hog_face_detector = dlib.get_frontal_face_detector()
dlib_facelandmark = dlib.shape_predictor("shape_predictor_68_face_landmarks.dat")

# EAR threshold and frame counter
EAR_THRESHOLD = 0.25
CLOSED_FRAMES = 15

frame_counter = 0
alarm_on = False


while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = hog_face_detector(gray)

    for face in faces:
        face_landmarks = dlib_facelandmark(gray, face)

        leftEye = []
        rightEye = []

        # Left Eye
        for n in range(36, 42):
            x = face_landmarks.part(n).x
            y = face_landmarks.part(n).y
            leftEye.append((x, y))

            next_point = n + 1 if n != 41 else 36
            x2 = face_landmarks.part(next_point).x
            y2 = face_landmarks.part(next_point).y

            cv2.line(frame, (x, y), (x2, y2), (0, 255, 0), 1)

        # Right Eye
        for n in range(42, 48):
            x = face_landmarks.part(n).x
            y = face_landmarks.part(n).y
            rightEye.append((x, y))

            next_point = n + 1 if n != 47 else 42
            x2 = face_landmarks.part(next_point).x
            y2 = face_landmarks.part(next_point).y

            cv2.line(frame, (x, y), (x2, y2), (0, 255, 0), 1)

        left_ear = calculate_EAR(leftEye)
        right_ear = calculate_EAR(rightEye)

        EAR = (left_ear + right_ear) / 2.0
        EAR = round(EAR, 2)

        cv2.putText(frame, f"EAR: {EAR}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Drowsiness detection
        if EAR < EAR_THRESHOLD:
            frame_counter += 1

            if frame_counter >= CLOSED_FRAMES:

                cv2.putText(frame, "DROWSINESS DETECTED!", (20, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                cv2.putText(frame, "WAKE UP!", (20, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                if not alarm_on:
                    mixer.music.play(-1)
                    alarm_on = True
        else:
            frame_counter = 0

            if alarm_on:
                mixer.music.stop()
                alarm_on = False

    cv2.imshow("Drowsiness Detection System (Press ESC to exit)", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
mixer.music.stop()