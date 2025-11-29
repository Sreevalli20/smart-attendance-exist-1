import cv2
import mediapipe as mp
import numpy as np

# Mediapipe setups
mp_face = mp.solutions.face_detection
mp_mesh = mp.solutions.face_mesh

face_detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.55)
mesh_detector = mp_mesh.FaceMesh(max_num_faces=5, refine_landmarks=True)

attendance = {}
roles = {}
face_id = 0

# Emotion detection (simple + stable + real-time)
def get_emotion(lm):
    left_eye = lm[159].y - lm[145].y
    right_eye = lm[386].y - lm[374].y
    mouth = lm[13].y - lm[14].y
    eye_avg = (left_eye + right_eye) / 2

    if mouth > 0.06:
        return "Surprised"
    elif mouth > 0.04:
        return "Happy"
    elif eye_avg < 0.01:
        return "Sleepy"
    else:
        return "Neutral"

# Engagement logic
def engagement_state(em):
    if em in ["Happy", "Neutral"]:
        return "Listening"
    elif em == "Surprised":
        return "Attentive"
    elif em == "Sleepy":
        return "Low / Sleepy"
    else:
        return "Unknown"

# Basic role classifier
def classify_role(height):
    if height > 300:
        return "Faculty"
    elif height > 120:
        return "Student"
    return "Unknown"

def mark_present(fid):
    attendance[fid] = "Present"

# Camera
cap = cv2.VideoCapture(0)
print("=======================================")
print("REAL-TIME SMART SYSTEM STARTED")
print("Press Q to Quit")
print("=======================================")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    detect = face_detector.process(rgb)

    if detect.detections:
        for d in detect.detections:
            box = d.location_data.relative_bounding_box
            x = int(box.xmin * w)
            y = int(box.ymin * h)
            bw = int(box.width * w)
            bh = int(box.height * h)

            face_id += 1
            fid = face_id

            mesh = mesh_detector.process(rgb)
            if mesh.multi_face_landmarks:
                lm = mesh.multi_face_landmarks[0].landmark

                emotion = get_emotion(lm)
                engage = engagement_state(emotion)
                role = classify_role(bh)
                roles[fid] = role

                if role == "Student":
                    mark_present(fid)

                color = (0,255,0) if role == "Student" else (255,0,0)
                cv2.rectangle(frame, (x,y), (x+bw,y+bh), color, 2)

                cv2.putText(frame, f"ID:{fid}", (x, y-45), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(frame, role, (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(frame, f"Emotion: {emotion}", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
                cv2.putText(frame, f"Engagement: {engage}", (x, y+bh+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)

    # Display stats
    stu = sum(1 for r in roles.values() if r=="Student")
    fac = sum(1 for r in roles.values() if r=="Faculty")

    cv2.putText(frame, f"Students: {stu}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)    
    cv2.putText(frame, f"Faculty: {fac}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)

    cv2.imshow("REAL-TIME SYSTEM", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("\nFINAL ATTENDANCE")
print(attendance)
print("\nSystem closed.")
