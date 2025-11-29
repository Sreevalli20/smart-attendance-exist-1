# debug_visual.py  — guaranteed visualization
import cv2, time
W,H = 1280,720
cap = None
for i in range(0,4):
    cap = cv2.VideoCapture(i)
    if cap is not None and cap.isOpened():
        print("Using camera index", i); break
else:
    print("No camera found. Exiting."); raise SystemExit

cap.set(cv2.CAP_PROP_FRAME_WIDTH, W); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
t0 = time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        time.sleep(0.02); continue
    # sample dynamic overlay
    elapsed = time.time() - t0
    # background dim
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0),(W,60),(10,10,10),-1)
    alpha = 0.6
    frame = cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)
    # big status text
    cv2.putText(frame, "SMART ATTENDANCE DEMO - VISUAL DEBUG", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0),2)
    # moving engagement meter
    val = int(( (1 + __import__('math').sin(elapsed*2.0)) /2.0) * 100)
    cv2.rectangle(frame, (50,80),(550,120),(50,50,50),-1)
    cv2.rectangle(frame, (50,80),(50 + int(5*val),120),(0,200,0),-1)
    cv2.putText(frame, f"ENGAGEMENT {val}%", (560,105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255),2)
    # fake present/absent counters
    pres = 3 + (int(elapsed)%3)
    absent = 5
    cv2.putText(frame, f"PRESENT: {pres}   ABSENT: {absent}", (50,160), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255),2)
    # show camera frame
    cv2.imshow("VISUAL DEBUG", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release(); cv2.destroyAllWindows()
