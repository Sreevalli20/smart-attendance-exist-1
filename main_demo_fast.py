# main_demo_fast.py
# Robust, demo-ready attendance + emotion + engagement script.
# Works on Python 3.8+ with only opencv-python and numpy.
# Overwrite existing file with this and run: python main_demo_fast.py

import cv2, time, os
import numpy as np
from collections import deque
from datetime import datetime

cv2.setNumThreads(1)  # reduce OpenCV thread issues on Windows

# ---------------- CONFIG ----------------
FRAME_W, FRAME_H = 640, 360        # smaller frame for faster detection
DETECT_SCALE = 0.5                 # detection scale (0.5 = half-size)
DETECT_EVERY = 3                   # run detection every N frames
MIN_FACE_AREA = 600                # min face area in full-frame pixels
MIN_PRESENT_SECONDS = 3.0
MIN_ETS_FOR_PRESENT = 40.0
PHONE_STD_THRESH = 30.0            # phone lap region std threshold
PHONE_SUSTAIN = 8
EVIDENCE_LEN = 60

os.makedirs("data", exist_ok=True)
os.makedirs("evidence", exist_ok=True)

# ---------------- MODELS (Haar cascades - stable)
haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ---------------- STATE
records = {}        # id -> record dict
frame_buf = deque(maxlen=EVIDENCE_LEN)
cached_boxes = []
frame_idx = 0
attendance_active = False
period_id = 1

def now_ts(): return time.time()
def tsname(prefix, ext="csv"): return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.{ext}"

# ---------------- HELPERS
def save_csv(rows, path):
    if not rows: return
    import csv
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

def save_clip(frames, path, fps=12):
    if not frames: return
    h,w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(path, fourcc, fps, (w,h))
    for fr in frames: out.write(fr)
    out.release()

# ---------------- HEURISTICS: emotion + ETS
FIX_W, FIX_H = 64, 64

def emotion_and_ets(face_bgr, prev_gray_small, gray_hist, centroid, frame_shape):
    # face_bgr can be None
    if face_bgr is None or face_bgr.size==0:
        gray_small = np.zeros((FIX_H, FIX_W), dtype=np.uint8)
    else:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        try:
            gray_small = cv2.resize(gray, (FIX_W, FIX_H))
        except:
            gray_small = cv2.resize(gray, (FIX_W, FIX_H), interpolation=cv2.INTER_AREA)
    # motion
    if prev_gray_small is None:
        prev = gray_small
    else:
        prev = prev_gray_small
    try:
        motion = float(np.mean(np.abs(gray_small.astype(float) - prev.astype(float))))
    except:
        motion = 0.0
    motion_norm = min(1.0, motion / 14.0)
    # eye proxy (top slice)
    eh = max(2, int(FIX_H * 0.28))
    eye_region = gray_small[0:eh, :]
    eye_var = float(np.std(eye_region)) if eye_region.size>0 else 0.0
    eye_p = np.clip((eye_var - 6.0) / 20.0, 0.0, 1.0)
    # mouth proxy (bottom slice)
    mouth_region = gray_small[int(FIX_H*0.55):, :] if int(FIX_H*0.55) < FIX_H else gray_small[-4:, :]
    mouth_var = float(np.std(mouth_region)) if mouth_region.size>0 else 0.0
    mouth_p = np.clip((mouth_var - 4.0) / 18.0, 0.0, 1.0)
    # yaw proxy (centroid vs center)
    frame_w = frame_shape[1]; cx = centroid[0] if centroid is not None else frame_w/2.0
    yaw_frac = abs((cx - frame_w/2.0) / frame_w)
    yaw_w = 1.0 - np.clip(yaw_frac * 3.5, 0.0, 1.0)
    # static proxy using histogram diffs
    static_score = 0.0
    if len(gray_hist) >= 3:
        arr = list(gray_hist)
        diffs = []
        for i in range(1,len(arr)):
            a,b = arr[i-1], arr[i]
            if a.shape != b.shape:
                a = cv2.resize(a, (FIX_W, FIX_H)); b = cv2.resize(b, (FIX_W, FIX_H))
            diffs.append(float(np.mean(np.abs(a.astype(float) - b.astype(float)))))
        static_score = float(np.mean(diffs)) if diffs else 0.0
    is_static = static_score < 1.6
    static_w = 0.0 if is_static else 1.0
    # ETS combine
    raw = (0.40 * motion_norm) + (0.30 * eye_p) + (0.10 * mouth_p) + (0.10 * yaw_w) + (0.10 * static_w)
    ets = float(np.clip(raw, 0.0, 1.0) * 100.0)
    # emotion heuristics expanded
    if eye_p < 0.08 and mouth_p < 0.06 and motion_norm < 0.02:
        emo = "sleepy"
    elif mouth_p > 0.40 and motion_norm > 0.25:
        emo = "surprised"
    elif mouth_p > 0.35:
        emo = "happy"
    elif motion_norm > 0.45:
        emo = "attentive"
    elif motion_norm < 0.06:
        emo = "neutral"
    elif eye_p < 0.12 and motion_norm < 0.12:
        emo = "sad"
    else:
        emo = "listening"
    return emo, ets, mouth_p, eye_p, motion, is_static, gray_small

# ---------------- PHONE heuristic
phone_counters = {}

def check_phone(fid, gray_full, bbox):
    x,y,w,h = bbox
    fh,fw = gray_full.shape
    y2 = min(fh, y + int(1.5*h))
    x1 = max(0, x); x2 = min(fw, x + w)
    if y2 <= y+h or x2 <= x1: 
        phone_counters[fid] = max(0, phone_counters.get(fid,0)-1); return False
    region = gray_full[y+h:y2, x1:x2]
    mv = float(np.std(region)) if region.size>0 else 0.0
    sus = mv > PHONE_STD_THRESH
    if sus:
        phone_counters[fid] = phone_counters.get(fid,0) + 1
    else:
        phone_counters[fid] = max(0, phone_counters.get(fid,0) - 1)
    return phone_counters.get(fid,0) >= PHONE_SUSTAIN

# ---------------- RUN LOOP (non-blocking detection)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

if not cap.isOpened():
    # try DirectShow fallback
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    time.sleep(0.05)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Exiting."); raise SystemExit

print("Demo stable start. Keys: s=start, e=stop/save, f=snapshot, m=toggle nearest, q=quit")
frame_idx = 0

while True:
    ret, frame = cap.read()
    frame_idx += 1
    if not ret:
        time.sleep(0.02); continue
    # downsize for stable UI
    frame = cv2.resize(frame, (FRAME_W, FRAME_H))
    frame_buf.append(frame.copy())
    gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Non-blocking detection: run on small image occasionally
    if frame_idx % DETECT_EVERY == 0:
        try:
            small = cv2.resize(gray_full, (0,0), fx=DETECT_SCALE, fy=DETECT_SCALE)
            small_faces = haar.detectMultiScale(small, scaleFactor=1.12, minNeighbors=4, minSize=(20,20))
            new_boxes = []
            for (sx, sy, sw, sh) in small_faces:
                x = int(sx / DETECT_SCALE); y = int(sy / DETECT_SCALE)
                w = int(sw / DETECT_SCALE); h = int(sh / DETECT_SCALE)
                if w * h >= MIN_FACE_AREA:
                    new_boxes.append((x,y,w,h))
            cached_boxes = new_boxes
        except Exception:
            # keep previous boxes on error
            pass

    faces = cached_boxes if len(cached_boxes)>0 else []

    seen_ids = []
    next_id = max(list(records.keys()) + [-1]) + 1

    for (x,y,w,h) in faces:
        cx, cy = x + w//2, y + h//2
        # match to existing by centroid distance
        best = None; bestd = 1e12
        for rid, rec in records.items():
            oc = rec.get('centroid')
            if oc is None: continue
            d = (oc[0]-cx)**2 + (oc[1]-cy)**2
            if d < bestd:
                bestd = d; best = rid
        if best is None or bestd > (w*w*3 + 3000):
            fid = next_id; next_id += 1
            records[fid] = {
                "first_seen": now_ts(), "last_seen": now_ts(), "seen_seconds": 0.0,
                "attendance": "Absent", "ets_hist": deque(maxlen=40),
                "emo_hist": deque(maxlen=40), "gray_hist": deque(maxlen=30), "prev_gray": None,
                "centroid": (cx,cy), "phone_counter":0, "evidence_saved":False
            }
        else:
            fid = best

        rec = records[fid]
        rec["centroid"] = (cx,cy)
        rec["last_seen"] = now_ts()
        rec["seen_seconds"] = rec["last_seen"] - rec["first_seen"]

        # extract face crop safely
        x2 = min(FRAME_W, x + w); y2 = min(FRAME_H, y + h)
        face_crop = frame[y:y2, x:x2].copy() if (y2>y and x2>x) else None

        # emotion + ets
        emo, ets, mouth_p, eye_p, motion_v, is_static, gray_small = emotion_and_ets(face_crop, rec.get("prev_gray"), rec["gray_hist"], rec["centroid"], frame.shape)
        rec["prev_gray"] = gray_small; rec["gray_hist"].append(gray_small)
        rec["ets_hist"].append(ets); rec["ets_avg"] = float(np.mean(rec["ets_hist"])) if rec["ets_hist"] else ets
        rec["emo_hist"].append(emo); rec["emo"] = emo

        # mask heuristic
        try:
            rec["mask"] = np.mean(cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)[int(0.55*face_crop.shape[0]):,:]) < 70 if face_crop is not None else False
        except Exception:
            rec["mask"] = False

        # phone lap check
        rec["phone_sus"] = check_phone(fid, gray_full, (x,y,w,h))

        # role heuristic (student vs faculty)
        if (h > FRAME_H * 0.35) or (mouth_p > 0.35):
            rec["role"] = "Faculty"
        else:
            rec["role"] = "Student"

        # fake-attentive
        approx_yaw = ((rec["centroid"][0] - FRAME_W/2.0) / FRAME_W) * 90.0
        rec["fake_attentive"] = abs(approx_yaw) < 12 and rec["ets_avg"] < 30 and (eye_p < 0.08)

        if rec["fake_attentive"]:
            rec["ets_avg"] = max(0.0, rec["ets_avg"] - 28.0)

        # evidence: phone or static
        if rec["phone_sus"] and not rec["evidence_saved"]:
            fn = tsname(os.path.join("evidence", f"phone_f{fid}"), "avi")
            save_clip(list(frame_buf)[-EVIDENCE_LEN:], fn)
            rec["evidence_saved"] = True
            print("[EVID] Phone evidence saved:", fn)

        if len(rec["gray_hist"]) >= 12 and not rec["evidence_saved"]:
            arr = list(rec["gray_hist"])[-12:]
            diffs = []
            for i in range(1,len(arr)):
                a,b = arr[i-1], arr[i]
                if a.shape != b.shape:
                    a = cv2.resize(a, (FIX_W, FIX_H)); b = cv2.resize(b, (FIX_W, FIX_H))
                diffs.append(float(np.mean(np.abs(a.astype(float)-b.astype(float)))))
            avg_diff = float(np.mean(diffs)) if diffs else 0.0
            if avg_diff < 1.5:
                fn = tsname(os.path.join("evidence", f"spoof_f{fid}"), "avi")
                save_clip(list(frame_buf)[-EVIDENCE_LEN:], fn)
                rec["evidence_saved"] = True
                rec["attendance"] = "Fraud-Flagged"
                print("[EVID] Spoof evidence saved:", fn)

        # attendance marking (students only)
        if attendance_active and rec["attendance"] == "Absent" and rec["role"] == "Student" and not rec.get("is_static", False):
            if rec["seen_seconds"] >= MIN_PRESENT_SECONDS and rec["ets_avg"] >= MIN_ETS_FOR_PRESENT:
                rec["attendance"] = "Present"
                print(f"[ATT] ID {fid} PRESENT ETS:{rec['ets_avg']:.1f} seen:{rec['seen_seconds']:.1f}s")

        # drawing
        box_col = (0,200,0) if rec["attendance"]=="Present" else (200,120,40)
        cv2.rectangle(frame, (x,y),(x2,y2), box_col, 2)
        cv2.putText(frame, f"ID:{fid} {rec.get('role','?')}", (x, max(12,y-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 2)
        cv2.putText(frame, f"{rec.get('emo','')[:10]} ETS:{int(rec.get('ets_avg',0))}", (x, max(12,y+14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, box_col, 2)

        # engagement mini bar
        bx1 = x; by1 = y + h + 4; bx2 = x + int(w * (rec['ets_avg']/100.0)); by2 = by1 + 10
        cv2.rectangle(frame, (bx1,by1), (x+w,by2), (60,60,60), -1)
        cv2.rectangle(frame, (bx1,by1), (bx2,by2), (0,255,0), -1)

        # flags to right
        fx = x + w + 6; fy = y
        if rec.get("phone_sus", False): cv2.putText(frame, "PHONE", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2); fy += 18
        if rec.get("fake_attentive", False): cv2.putText(frame, "FAKE", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,140,255), 2); fy += 18
        if rec.get("evidence_saved", False) and rec.get("attendance")=="Fraud-Flagged": cv2.putText(frame, "FRAUD", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,200), 2); fy += 18
        if rec.get("mask", False): cv2.putText(frame, "MASK", (fx,fy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120,120,255), 2); fy += 18

        seen_ids.append(fid)

    # cleanup old records
    for rid in list(records.keys()):
        if rid not in seen_ids and (now_ts() - records[rid]["last_seen"]) > 6.0:
            del records[rid]

    # small dashboard overlay
    total_students = sum(1 for r in records.values() if r.get("role")=="Student")
    present_students = sum(1 for r in records.values() if r.get("role")=="Student" and r.get("attendance")=="Present")
    cv2.rectangle(frame, (0,0),(FRAME_W,40), (12,12,12), -1)
    cv2.putText(frame, f"PRESENT:{present_students} STUDENTS:{total_students} ATT:{'ON' if attendance_active else 'OFF'}", (8,28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # show
    cv2.imshow("SMART ATTENDANCE (stable)", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        attendance_active = True; print("[CTRL] Attendance START")
    elif key == ord('e'):
        attendance_active = False
        print("[CTRL] Attendance STOP - saving")
        rows = []
        for fid, r in records.items():
            rows.append({"face_id": fid, "role": r.get("role","Unknown"), "attendance": r.get("attendance","Absent"), "ets_avg": float(r.get("ets_avg",0)), "phone": bool(r.get("phone_sus", False)), "fraud": bool(r.get("evidence_saved", False))})
        csvp = tsname("data/attendance_period", "csv")
        save_csv(rows, csvp)
        print("[SAVED]", csvp)
    elif key == ord('f'):
        fn = tsname("evidence/manual", "jpg"); cv2.imwrite(fn, frame); print("[EVID] manual saved", fn)
    elif key == ord('m'):
        # manual override nearest to center
        if records:
            cx = FRAME_W//2
            nearest = min(records.items(), key=lambda it: abs(it[1].get("centroid",(cx,FRAME_H//2))[0]-cx))[0]
            cur = records[nearest].get("attendance","Absent")
            records[nearest]["attendance"] = "Present" if cur!="Present" else "Absent"
            print("[MANUAL] override", nearest, "->", records[nearest]["attendance"])

# cleanup
cap.release(); cv2.destroyAllWindows()
print("Exited cleanly.")
