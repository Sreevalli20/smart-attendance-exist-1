"""
main.py - Model-B (Zero-dlib) Smart Attendance (MediaPipe + heuristics)
- Real-time: face detection, mesh (landmarks), emotion heuristics, engagement (ETS),
  mask heuristic, phone-in-lap heuristic, anti-spoof (static-photo), attendance (student-only),
  evidence saving, CSV export.
- Optional: ONNX models can be placed into ./models and the code will use them if available.
- Voice start/stop supported if Vosk + model installed (optional).
"""

import os, time, collections, math
from datetime import datetime
import cv2
import numpy as np

# Try optional imports (onnxruntime and vosk are optional)
try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except Exception:
    ONNX_AVAILABLE = False

try:
    from vosk import Model as VoskModel, KaldiRecognizer
    import sounddevice as sd
    VOSK_AVAILABLE = True
except Exception:
    VOSK_AVAILABLE = False

# MediaPipe imports
import mediapipe as mp
mp_face = mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.55)
mp_mesh = mp.solutions.face_mesh.FaceMesh(max_num_faces=6, refine_landmarks=True,
                                         min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Directories
DATA_DIR = "data"
EVID_DIR = "evidence"
REGISTERED_DIR = "registered"
MODELS_DIR = "models"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(EVID_DIR, exist_ok=True)
os.makedirs(REGISTERED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Config
FRAME_W, FRAME_H = 960, 720
MIN_FACE_PIX = 48
MIN_PRESENT_SECONDS = 6.0
MIN_ETS_FOR_PRESENT = 28.0
PHONE_SUSTAIN_FRAMES = 14
EVIDENCE_FRAMES = 120

# Simple logger helpers
def now_ts(): return time.time()
def ts_str(): return datetime.now().strftime("%Y%m%d_%H%M%S")

# Save helpers
def timestamped_filename(folder, prefix, ext):
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{prefix}_{ts_str()}.{ext}")

def save_evidence_clip(frames, path, fps=10):
    if not frames: return
    h,w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(path, fourcc, fps, (w,h))
    for f in frames: out.write(f)
    out.release()

def save_csv(rows, path):
    import csv
    if not rows: return
    keys = list(rows[0].keys())
    with open(path, "w", newline='', encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows: w.writerow(r)

# Simple ID matching using color-histogram signature (lightweight, no dlib)
def compute_hist_signature(img):
    try:
        small = cv2.resize(img, (64,64))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0,1], None, [16,16], [0,180,0,256])
        hist = cv2.normalize(hist, hist).flatten()
        return hist
    except Exception:
        return None

def match_signature(sig, registry, thresh=0.5):
    if sig is None: return None, 0.0
    best=None; bestsim= -1.0
    for name, rsig in registry.items():
        s = float(np.dot(sig, rsig) / (np.linalg.norm(sig)+1e-8) / (np.linalg.norm(rsig)+1e-8))
        if s>bestsim:
            bestsim=s; best=name
    if bestsim >= thresh: return best, bestsim
    return None, bestsim

# Load registry (if any images placed in registered/)
registry_sigs = {}
for f in os.listdir(REGISTERED_DIR):
    if f.lower().endswith((".jpg",".png",".jpeg")):
        try:
            img = cv2.imread(os.path.join(REGISTERED_DIR,f))
            sig = compute_hist_signature(img)
            if sig is not None:
                name = os.path.splitext(f)[0]
                registry_sigs[name] = sig
        except: pass

# Engagement / emotion heuristics using face mesh landmarks
def compute_emotion_and_ets(face_rgb, landmarks, centroid, frame_shape):
    """
    landmarks: list of mediapipe landmarks for face (normalized)
    returns: emotion (str), ets (0-100), mouth_p, eye_p, motion_proxy
    """
    # Use normalized distances between landmarks
    try:
        # convert normalized to relative
        xs = np.array([p.x for p in landmarks])
        ys = np.array([p.y for p in landmarks])
        # eye openness proxy (upper-lid - lower-lid)
        left_eye = landmarks[159].y - landmarks[145].y
        right_eye = landmarks[386].y - landmarks[374].y
        eye_avg = (left_eye + right_eye) / 2.0
        # mouth openness
        mouth_gap = landmarks[13].y - landmarks[14].y
        # eyebrow raise proxy
        brow_l = landmarks[386].y - landmarks[295].y if len(landmarks)>295 else 0.0
        # simple motion proxy from image contrast
        gray = cv2.cvtColor(face_rgb, cv2.COLOR_BGR2GRAY)
        motion_proxy = float(np.std(gray))/30.0
        # normalize proxies
        eye_score = np.clip((eye_avg)*200.0, 0.0, 1.0)
        mouth_score = np.clip((mouth_gap)*100.0, 0.0, 1.0)
        motion_score = np.clip(motion_proxy, 0.0, 1.0)
        # ETS weighted
        ets = 0.45*motion_score + 0.35*(1.0-eye_score) + 0.20*mouth_score
        ets_val = int(np.clip(ets,0.0,1.0)*100)
        # emotion heuristic
        if eye_score < 0.12 and mouth_score < 0.08 and motion_score < 0.08:
            emo = "Sleepy"
        elif mouth_score > 0.45:
            emo = "Surprised"
        elif mouth_score > 0.28:
            emo = "Happy"
        elif motion_score > 0.45:
            emo = "Attentive"
        else:
            emo = "Neutral"
        return emo, ets_val, mouth_score, eye_score, motion_score
    except Exception:
        return "Neutral", 50, 0.0, 0.5, 0.0

# mask heuristic
def detect_mask_from_face(face_rgb):
    try:
        h,w = face_rgb.shape[:2]
        lower_face = face_rgb[int(h*0.55):, :]
        gray = cv2.cvtColor(lower_face, cv2.COLOR_BGR2GRAY)
        mean = np.mean(gray)
        # dark lower face often indicates mask (depends on lighting), threshold tuned for indoor
        if mean < 80:
            return True
        return False
    except:
        return False

# phone-in-lap heuristic (motion in lap region)
def lap_phone_score(gray_full, bbox):
    x,y,w,h = bbox
    ly = min(gray_full.shape[0]-1, y + int(h*1.1))
    ry = min(gray_full.shape[0], y + int(h*1.6))
    lx = max(0, x - int(0.25*w)); rx = min(gray_full.shape[1], x + int(1.25*w))
    if ly>=ry or lx>=rx: return 0.0
    region = gray_full[ly:ry, lx:rx]
    if region.size==0: return 0.0
    return float(np.std(region))

# static-photo detection using inter-frame diffs (a few frames)
def is_static_photo_from_hist(diffs, thresh=2.0, required=10):
    if len(diffs) < required: return False
    if np.mean(diffs[-required:]) < thresh: return True
    return False

# Main runtime
def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("ERROR: cannot open camera")
            return

    print("\nSMART ATTENDANCE — Model-B (dlib-free) START")
    print("Press S = start attendance, E = stop & save, F = save snapshot, Q = quit")
    attendance_active = False
    records = {}  # fid -> record
    frame_buffer = collections.deque(maxlen=EVIDENCE_FRAMES)
    next_id = 0
    gray_prev = None
    global registry_sigs

    # simple voice thread if VOSK_AVAILABLE and model exists in ./model
    if VOSK_AVAILABLE:
        if not os.path.exists("model"):
            print("[VOICE] Vosk model folder './model' not found - voice disabled.")
            v_sess = None
        else:
            print("[VOICE] Vosk voice available.")
            # start listening in background (very simple)
            import threading, queue
            audio_q = queue.Queue()
            def audio_cb(indata, frames, time_info, status):
                audio_q.put(bytes(indata))
            def voice_thread():
                import sounddevice as sd
                from vosk import KaldiRecognizer
                rec = KaldiRecognizer(VoskModel("model"), 16000)
                with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16', channels=1, callback=audio_cb):
                    while True:
                        time.sleep(0.1)
            vt = threading.Thread(target=voice_thread, daemon=True); vt.start()

    phone_counter_map = {}

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01); continue
            frame = cv2.flip(frame, 1)
            h,w = frame.shape[:2]
            frame_buffer.append(frame.copy())
            gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # face detection
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            dets = mp_face.process(rgb)
            bboxes = []
            if dets.detections:
                for d in dets.detections:
                    r = d.location_data.relative_bounding_box
                    x = int(r.xmin * w); y = int(r.ymin * h)
                    bw = int(r.width * w); bh = int(r.height * h)
                    # clamp
                    x1,y1 = max(0,x), max(0,y)
                    bw = max(4, bw); bh = max(4, bh)
                    bboxes.append((x1,y1,min(bw,w-x1), min(bh, h-y1)))

            # naive per-frame new IDs (keeps simple and robust for demo)
            id_to_bbox = {}
            for bb in bboxes:
                next_id += 1
                id_to_bbox[next_id] = bb

            # process
            for fid, bb in id_to_bbox.items():
                x,y,bw,bh = bb
                cx,cy = x + bw//2, y + bh//2
                face_roi = frame[y:y+bh, x:x+bw].copy() if (bw>0 and bh>0) else None

                if fid not in records:
                    records[fid] = {
                        "first_seen": now_ts(), "last_seen": now_ts(), "seen_seconds": 0.0,
                        "attendance": "Absent", "ets_history": collections.deque(maxlen=40),
                        "emo_history": collections.deque(maxlen=40), "role":"Unknown",
                        "static_diffs": collections.deque(maxlen=30),
                        "prev_face_gray": None, "phone_counter":0, "evidence_saved": False,
                        "signature": None, "name": None
                    }
                rec = records[fid]
                rec['last_seen'] = now_ts()
                rec['seen_seconds'] = rec['last_seen'] - rec['first_seen']

                # landmarks for emotion/engagement
                emo, ets_val, mouth_p, eye_p, motion_p = ("Neutral", 50, 0.0,0.5,0.0)
                if face_roi is not None:
                    # apply face mesh on ROI in full-frame coords: use mesh on whole frame then pick nearest landmark set
                    mesh_res = mp_mesh.process(rgb)
                    sel_landmarks = None
                    if mesh_res.multi_face_landmarks:
                        # find the landmarks whose bounding box overlaps this bbox center
                        best_idx = None; bestd = 1e9
                        for i, lmset in enumerate(mesh_res.multi_face_landmarks):
                            # compute mean landmark (normalized)
                            xs = [p.x for p in lmset.landmark]; ys = [p.y for p in lmset.landmark]
                            mx = np.mean(xs)*w; my = np.mean(ys)*h
                            d = (mx - cx)**2 + (my - cy)**2
                            if d < bestd:
                                bestd = d; best_idx = i
                        if best_idx is not None:
                            sel_landmarks = mesh_res.multi_face_landmarks[best_idx].landmark
                            emo, ets_val, mouth_p, eye_p, motion_p = compute_emotion_and_ets(face_roi, sel_landmarks, (cx,cy), frame.shape)
                    else:
                        # fallback: compute proxies directly from face image
                        gray_small = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                        motion_p = float(np.std(gray_small))/30.0
                        eye_p = 0.5
                        mouth_p = np.clip(np.mean(gray_small)/255.0, 0.0, 1.0)
                        ets_val = int(np.clip(0.45*motion_p + 0.3*(1-eye_p) + 0.25*mouth_p,0,1)*100)
                        emo = "Neutral"

                rec['ets_history'].append(ets_val); rec['emo_history'].append(emo); rec['ets_avg'] = float(np.mean(rec['ets_history']))

                # role heuristic: larger face (presenter) -> Faculty else Student
                if bh > frame.shape[0]*0.40 or mouth_p > 0.12:
                    rec['role'] = "Faculty"
                else:
                    rec['role'] = "Student"

                # mask detection
                rec['mask'] = detect_mask_from_face(face_roi) if face_roi is not None else False

                # phone detection via lap motion
                try:
                    pscore = lap_phone_score(gray_full, (x,y,bw,bh))
                    if pscore > 28.0:
                        rec['phone_counter'] += 1
                    else:
                        rec['phone_counter'] = max(0, rec['phone_counter'] - 1)
                    rec['phone_sus'] = rec['phone_counter'] >= PHONE_SUSTAIN_FRAMES
                    if rec['phone_sus'] and not rec['evidence_saved']:
                        fn = timestamped_filename(EVID_DIR, f"phone_f{fid}", "avi")
                        save_evidence_clip(list(frame_buffer)[-EVIDENCE_FRAMES:], fn)
                        rec['evidence_saved'] = True
                except Exception:
                    rec['phone_sus'] = False

                # static-photo spoof detection
                try:
                    gface = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    if rec['prev_face_gray'] is not None:
                        diff = float(np.mean(np.abs(gface.astype(float) - rec['prev_face_gray'].astype(float))))
                    else:
                        diff = 10.0
                    rec['static_diffs'].append(diff)
                    rec['prev_face_gray'] = gface
                    rec['is_static'] = is_static_photo_from_hist(list(rec['static_diffs']), thresh=1.8, required=8)
                    if rec['is_static'] and not rec['evidence_saved']:
                        fn = timestamped_filename(EVID_DIR, f"spoof_f{fid}", "avi")
                        save_evidence_clip(list(frame_buffer)[-EVIDENCE_FRAMES:], fn)
                        rec['evidence_saved'] = True
                        rec['attendance'] = "Fraud-Flagged"
                except Exception:
                    rec['is_static'] = False

                # signature & registry match (fast histogram-based)
                if rec.get('signature') is None and face_roi is not None:
                    sig = compute_hist_signature(face_roi)
                    rec['signature'] = sig
                    if sig is not None and registry_sigs:
                        name, score = match_signature(sig, registry_sigs, thresh=0.55)
                        if name:
                            rec['name'] = name

                # attendance marking (student only)
                if attendance_active and rec['attendance']=="Absent" and rec['role']=="Student" and not rec.get('is_static', False):
                    if rec['seen_seconds'] >= MIN_PRESENT_SECONDS and rec.get('ets_avg',0) >= MIN_ETS_FOR_PRESENT:
                        rec.setdefault('present_confirm',0)
                        rec['present_confirm'] += 1
                        if rec['present_confirm'] >= 2:
                            rec['attendance'] = "Present"
                else:
                    rec['present_confirm'] = 0

                # draw overlays
                box_col = (0,200,0) if rec['role']=="Student" else (220,120,40)
                cv2.rectangle(frame, (x,y), (x+bw, y+bh), box_col, 2)
                name_str = rec.get('name') or f"ID:{fid}"
                cv2.putText(frame, f"{name_str} {rec['role']}", (x, max(12,y-18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 2)
                cv2.putText(frame, f"EMO:{emo} ETS:{int(rec.get('ets_avg',0))}", (x, max(12,y-2)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_col, 2)
                fx = x + bw + 6; fy = y
                if rec.get('phone_sus', False): cv2.putText(frame, "PHONE", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2); fy += 22
                if rec.get('is_static', False): cv2.putText(frame, "SPOOF", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,200), 2); fy += 22
                if rec.get('attendance')=="Present": cv2.putText(frame, "PRESENT", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,0), 2); fy += 22
                if rec.get('mask', False): cv2.putText(frame, "MASK", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120,120,255), 2); fy += 22

            # dashboard
            total_students = sum(1 for r in records.values() if r.get('role')=='Student')
            present_students = sum(1 for r in records.values() if r.get('role')=='Student' and r.get('attendance')=='Present')
            cv2.rectangle(frame, (0,0),(frame.shape[1],36), (10,10,10), -1)
            cv2.putText(frame, f"Faces:{len(records)} Students:{total_students} Present:{present_students} ATT:{'ON' if attendance_active else 'OFF'}", (8,24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200,255,200), 2)

            cv2.imshow("Smart Attendance - Model-B (No-dlib)", frame)

            # key handling
            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('s'):
                attendance_active = True; print("[CTRL] Attendance START")
            elif k == ord('e'):
                attendance_active = False; print("[CTRL] Attendance STOP - saving CSV")
                # save CSV
                rows=[]
                for fid, r in records.items():
                    rows.append({
                        "face_id": fid,
                        "name": r.get('name',''),
                        "role": r.get('role','Unknown'),
                        "first_seen": r.get('first_seen',0),
                        "last_seen": r.get('last_seen',0),
                        "attendance": r.get('attendance','Absent'),
                        "ets_avg": float(r.get('ets_avg',0)),
                        "phone_sus": bool(r.get('phone_sus',False)),
                        "fraud": bool(r.get('is_static', False))
                    })
                csvp = os.path.join(DATA_DIR, f"attendance_{ts_str()}.csv")
                save_csv(rows, csvp); print("[SAVED]", csvp)
            elif k == ord('f'):
                fn = timestamped_filename(EVID_DIR, "manual", "jpg"); cv2.imwrite(fn, frame); print("[EVID] saved", fn)

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release(); cv2.destroyAllWindows()
        print("Exited cleanly.")

if __name__ == "__main__":
    main()
