import cv2
import numpy as np
import socket
import pickle

# ---- UDP target (gocar.py listener) ----
UDP_IP = "127.0.0.1"
UDP_PORT = 10001
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

# ---- Webcam ----
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    raise SystemExit

# ---- Lightweight face/feature detectors ----
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_smile.xml")

# Optional: FER for richer emotion labels.
try:
    from fer import FER
    detector = FER(mtcnn=True)
    USE_FER = True
except Exception:
    detector = None
    USE_FER = False

# Rolling counters (simple, robust proxies)
no_face_frames = 0
eyes_closed_frames = 0
yawn_frames = 0

NO_FACE_THRESH = 15        # frames
EYES_CLOSED_THRESH = 10
YAWN_THRESH = 8

def get_emotion(frame_bgr):
    if not USE_FER:
        return "neutral"
    results = detector.detect_emotions(frame_bgr)
    if not results:
        return "neutral"
    best = max(results, key=lambda r: r['box'][2] * r['box'][3])
    return max(best["emotions"], key=best["emotions"].get)

def detect_conditions(frame_bgr, faces, emotion_label):
    global no_face_frames, eyes_closed_frames, yawn_frames
    conds = []

    if len(faces) == 0:
        no_face_frames += 1
        if no_face_frames >= NO_FACE_THRESH:
            conds.append("no_face")
    else:
        no_face_frames = 0

    if len(faces) > 0:
        # largest face ROI
        (x, y, w, h) = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
        roi_gray = cv2.cvtColor(frame_bgr[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)

        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 3, minSize=(20, 20))
        if len(eyes) == 0:
            eyes_closed_frames += 1
            if eyes_closed_frames >= EYES_CLOSED_THRESH:
                conds.append("eyes_closed")
        else:
            eyes_closed_frames = 0

        smiles = smile_cascade.detectMultiScale(roi_gray, 1.3, 15, minSize=(25, 25))
        yawning = any(sw/float(w) > 0.35 for (_,_,sw,sh) in smiles)
        if yawning and emotion_label != "happy":
            yawn_frames += 1
            if yawn_frames >= YAWN_THRESH:
                conds.append("yawn")
        else:
            yawn_frames = max(0, yawn_frames - 1)

    return conds

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_bgr = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(60, 60))

        emotion = get_emotion(frame_bgr)
        conditions = detect_conditions(frame_bgr, faces, emotion)

        # Draw only face + labels on the webcam window
        if len(faces) > 0:
            (x, y, w, h) = sorted(faces, key=lambda r: r[2]*r[3], reverse=True)[0]
            cv2.rectangle(frame_bgr, (x, y), (x+w, y+h), (0,255,0), 2)

        status = f"Emotion: {emotion} | Conditions: {', '.join(conditions) if conditions else 'none'}"
        cv2.putText(frame_bgr, status, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,200,100), 2)

        # Send compact payload to gocar.py
        tx_frame = cv2.resize(frame_bgr, (400, 300))
        ok_jpg, enc = cv2.imencode(".jpg", tx_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok_jpg:
            payload = {"emotion": emotion, "conditions": conditions, "frame": enc.tobytes()}
            try:
                sock.sendto(pickle.dumps(payload), (UDP_IP, UDP_PORT))
            except OSError:
                pass

        # Show the **separate** webcam window
        cv2.imshow("Driver Webcam", tx_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
    sock.close()
