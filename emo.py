import carla
import random
import time
import cv2
import numpy as np
from fer import FER

# ---------------- CARLA SETUP ----------------
try:
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
except RuntimeError:
    print("Cannot connect to CARLA server. Make sure CarlaUE4.exe is running.")
    exit()

blueprint_library = world.get_blueprint_library()

# ---------------- SAFE VEHICLE SPAWN ----------------
vehicle_bp = blueprint_library.filter('vehicle.*')[0]
spawn_points = world.get_map().get_spawn_points()

# Choose a safe spawn point
spawn_point = None
for sp in spawn_points:
    if sp.location.x > 0 and sp.location.y > 0:
        spawn_point = sp
        break
if spawn_point is None:
    spawn_point = random.choice(spawn_points)

vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
if vehicle is None:
    print("Failed to spawn vehicle. Exiting.")
    exit()

vehicle.set_autopilot(False)

# ---------------- CARLA CAMERA ----------------
camera_bp = blueprint_library.find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '1280')
camera_bp.set_attribute('image_size_y', '720')
camera_bp.set_attribute('fov', '110')
camera_transform = carla.Transform(carla.Location(x=1.5, z=2.4))
camera = world.spawn_actor(camera_bp, camera_transform, attach_to=vehicle)

# ---------------- EMOTION DETECTOR ----------------
detector = FER(mtcnn=True)
EMOTION_COLORS = {
    'angry': (0, 0, 255),
    'disgust': (0, 128, 0),
    'fear': (128, 0, 128),
    'happy': (0, 255, 255),
    'sad': (255, 0, 0),
    'surprise': (255, 255, 0),
    'neutral': (255, 255, 255)
}
ALERT_EMOTIONS = ["angry", "sad", "fear"]

# ---------------- WEBCAM SETUP ----------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam")
    exit()

carla_frame = None

# ---------------- CARLA IMAGE CALLBACK ----------------
def carla_callback(image):
    global carla_frame
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    carla_frame = array[:, :, :3][:, :, ::-1]

camera.listen(carla_callback)

# ---------------- VEHICLE CONTROL FUNCTION ----------------
def control_vehicle(vehicle, emotion):
    """
    Gradually adjust vehicle speed based on emotion with speed limits
    """
    velocity = vehicle.get_velocity()
    speed = np.linalg.norm([velocity.x, velocity.y, velocity.z]) * 3.6  # km/h

    # Set target speed based on emotion
    if emotion in ["angry", "sad", "fear"]:
        target_speed = 0
    elif emotion == "happy":
        target_speed = 50
    elif emotion == "disgust":
        target_speed = 15
    else:  # neutral/surprise
        target_speed = 30

    # Smooth throttle/brake (proportional control)
    speed_diff = target_speed - speed
    throttle = max(0.0, min(0.5, speed_diff / 20))
    brake = max(0.0, min(0.5, -speed_diff / 20))

    vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake))

# ---------------- EMOTION HISTORY ----------------
emotion_history = []
frame_count = 0
DETECT_INTERVAL = 5  # detect every 5 frames

# ---------------- MAIN LOOP ----------------
try:
    while True:
        ret, webcam_frame = cap.read()
        if not ret:
            break

        frame_count += 1
        dominant_emotion = "neutral"

        # Only detect every DETECT_INTERVAL frames
        if frame_count % DETECT_INTERVAL == 0:
            small_frame = cv2.resize(webcam_frame, (320, 240))
            results = detector.detect_emotions(small_frame)

            for result in results:
                # Scale coordinates to original frame
                x, y, w, h = result["box"]
                scale_x = webcam_frame.shape[1] / small_frame.shape[1]
                scale_y = webcam_frame.shape[0] / small_frame.shape[0]
                x = int(x * scale_x)
                y = int(y * scale_y)
                w = int(w * scale_x)
                h = int(h * scale_y)

                dominant_emotion = max(result["emotions"], key=result["emotions"].get)
                score = result["emotions"][dominant_emotion]
                color = EMOTION_COLORS.get(dominant_emotion, (0, 255, 0))

                # Draw bounding box
                cv2.rectangle(webcam_frame, (x, y), (x + w, y + h), color, 3)
                cv2.putText(webcam_frame, f"{dominant_emotion} ({score:.2f})",
                            (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                # ALERT
                if dominant_emotion in ALERT_EMOTIONS:
                    cv2.putText(webcam_frame, "ALERT! Driver is unsafe!",
                                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                # Emotion bar chart
                bar_x, bar_y = x + w + 10, y
                for i, (emotion, emo_score) in enumerate(result["emotions"].items()):
                    bar_length = int(emo_score * 150)
                    cv2.rectangle(webcam_frame, (bar_x, bar_y + i*20),
                                  (bar_x + bar_length, bar_y + 15 + i*20),
                                  EMOTION_COLORS.get(emotion, (255, 255, 255)), -1)
                    cv2.putText(webcam_frame, f"{emotion[:3]}:{emo_score:.2f}",
                                (bar_x + bar_length + 5, bar_y + 15 + i*20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # Smooth emotion over last 5 detections
        emotion_history.append(dominant_emotion)
        if len(emotion_history) > 5:
            emotion_history.pop(0)
        dominant_emotion_smoothed = max(set(emotion_history), key=emotion_history.count)

        # Control vehicle safely
        control_vehicle(vehicle, dominant_emotion_smoothed)

        # ---------------- Overlay webcam on CARLA frame ----------------
        if carla_frame is not None:
            overlay_frame = carla_frame.copy()
            inset = cv2.resize(webcam_frame, (300, 225))
            overlay_frame[10:235, 10:310] = inset

            # Display speed top-right
            velocity = vehicle.get_velocity()
            speed = np.linalg.norm([velocity.x, velocity.y, velocity.z]) * 3.6
            text = f"Speed: {speed:.1f} km/h"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
            text_x = overlay_frame.shape[1] - text_size[0] - 20
            text_y = 50
            cv2.putText(overlay_frame, text, (text_x, text_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            cv2.namedWindow("CARLA + Driver Emotion", cv2.WINDOW_NORMAL)
            cv2.setWindowProperty("CARLA + Driver Emotion", cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_FULLSCREEN)
            cv2.imshow("CARLA + Driver Emotion", overlay_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        time.sleep(0.01)

except KeyboardInterrupt:
    print("Exiting demo...")

finally:
    cap.release()
    cv2.destroyAllWindows()
    if camera is not None:
        camera.stop()
        camera.destroy()
    if vehicle is not None:
        vehicle.destroy()