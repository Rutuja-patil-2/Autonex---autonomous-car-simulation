#!/usr/bin/env python3
# gocar_full_ar_seg_overlay.py — GoCar with AR-style segmentation overlay (blocks) + all features

import glob, os, sys, math, time, json, threading, random, pickle, socket, csv
import numpy as np
import pygame
from pygame.locals import *
import winsound
import cv2

# ---------------- CARLA IMPORT (adjust egg path if needed) ----------------
try:
    sys.path.append(glob.glob(
        '../carla/dist/carla-*%d.%d-%s.egg' %
        (sys.version_info.major, sys.version_info.minor,
         'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0]
    )
except Exception:
    pass
import carla

# ---------------- SETTINGS ----------------
EMO_UDP_IP = "127.0.0.1"
EMO_UDP_PORT = 10001
V2V_HOST = "127.0.0.1"
V2V_PORT = 9999
WIN_W, WIN_H = 960, 540
V2V_RANGE = 200.0
MSG_FADE_TIME = 5.0
V2V_CSV_FILE = "v2v_messages.csv"
SEG_ALPHA = 0.5  # overlay alpha (0..1)

# ---------------- V2V RECEIVER ----------------
class V2VReceiver(threading.Thread):
    def __init__(self, host=V2V_HOST, port=V2V_PORT):
        super().__init__(daemon=True)
        self.host = host; self.port = port
        self.sock = None; self.buffer = b""
        self.lock = threading.Lock(); self.messages = []
        self._stop = threading.Event()
        self._connect()
        self.csv_lock = threading.Lock()
        if not os.path.exists(V2V_CSV_FILE):
            with open(V2V_CSV_FILE,'w',newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp","id","x","y","speed","intent","hazard","hazard_desc","warning"])

    def _connect(self):
        while not self._stop.is_set():
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect((self.host, self.port))
                s.settimeout(0.2); self.sock = s
                print("✅ GoCar connected to V2V server")
                return
            except: time.sleep(1.0)

    def run(self):
        while not self._stop.is_set():
            if not self.sock: self._connect()
            try:
                data = self.sock.recv(4096)
                if not data:
                    if self.sock: self.sock.close(); self.sock = None; continue
                self.buffer += data
                while b"\n" in self.buffer:
                    line, self.buffer = self.buffer.split(b"\n",1)
                    if not line.strip(): continue
                    try:
                        msg = json.loads(line.decode("utf-8","ignore"))
                        with self.lock:
                            self.messages.append(msg)
                            if len(self.messages)>600: self.messages=self.messages[-500:]
                        # CSV
                        with self.csv_lock:
                            with open(V2V_CSV_FILE,'a',newline='') as f:
                                writer=csv.writer(f)
                                writer.writerow([time.time(),
                                                 msg.get("id",""),
                                                 msg.get("x",""),
                                                 msg.get("y",""),
                                                 msg.get("speed",""),
                                                 msg.get("intent",""),
                                                 msg.get("hazard",""),
                                                 msg.get("hazard_desc",""),
                                                 ""])
                    except: pass
            except socket.timeout: continue
            except:
                if self.sock:
                    try: self.sock.close()
                    except: pass
                self.sock = None; time.sleep(1.0)

    def stop(self):
        self._stop.set()
        if self.sock:
            try: self.sock.close()
            except: pass

    def get_messages(self):
        with self.lock:
            msgs = list(self.messages)
        return msgs

# ---------------- EMOTION RECEIVER ----------------
class EmotionUDPReceiver(threading.Thread):
    def __init__(self, hud, ip=EMO_UDP_IP, port=EMO_UDP_PORT):
        super().__init__(daemon=True)
        self.hud = hud
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try: self.sock.bind(self.addr)
        except: pass
        self._stop = threading.Event()
        self.emotion = "neutral"; self.conditions = []; self.condition_text = ""
        self.lock = threading.Lock()
    def run(self):
        while not self._stop.is_set():
            try:
                data,_ = self.sock.recvfrom(65535)
                try: obj = pickle.loads(data)
                except: obj = json.loads(data.decode("utf-8","ignore"))
                if isinstance(obj, dict):
                    emo = str(obj.get("emotion","neutral")).lower()
                    conds = list(obj.get("conditions",[]))
                    cond_text = obj.get("condition_text","")
                    frame = obj.get("frame")
                    with self.lock:
                        self.emotion = emo
                        self.conditions = conds
                        self.condition_text = cond_text
                    if frame is not None:
                        self.hud.set_face_from_jpeg(frame, emo, conds, cond_text)
            except: time.sleep(0.01)
    def get(self):
        with self.lock: return self.emotion, list(self.conditions), self.condition_text
    def stop(self):
        self._stop.set()
        try: self.sock.close()
        except: pass

# ---------------- HUD ----------------
class HUD:
    def __init__(self, width=WIN_W, height=WIN_H):
        pygame.init()
        self.screen = pygame.display.set_mode((width,height))
        pygame.display.set_caption("GoCar HUD")
        self.font = pygame.font.SysFont("Consolas",18)
        self.v2v_table = []
        self.face_surf=None; self.face_label=""; self.face_cond=""
        self.face_lock=threading.Lock()
        self.msgs=[]
        self.collision_shown={}  # track count per vehicle id

    def update_v2v_table(self, entries):
        self.v2v_table = sorted(entries, key=lambda x:x.get("dist",999))[:10]

    def set_face_from_jpeg(self,jpeg_bytes,emotion,conditions,cond_text=""):
        npbuf = np.frombuffer(jpeg_bytes,dtype=np.uint8)
        bgr = cv2.imdecode(npbuf,cv2.IMREAD_COLOR)
        if bgr is None: return
        rgb = bgr[:,:,::-1]
        surf = pygame.surfarray.make_surface(rgb.swapaxes(0,1))
        with self.face_lock:
            self.face_surf = pygame.transform.scale(surf,(220,165))
            self.face_label = emotion.upper()
            self.face_cond = cond_text or ", ".join(conditions)

    def add_message(self,text,color=(255,255,0),sound=False,vehicle_id=None):
        ts=time.time()
        # allow only up to 2 repetition per vehicle (for collision warnings)
        if vehicle_id is not None:
            if self.collision_shown.get(vehicle_id,0) >= 2:
                return
            self.collision_shown[vehicle_id] = self.collision_shown.get(vehicle_id,0) + 1
        self.msgs.append({"text":text,"ts":ts,"color":color})
        if sound:
            try: winsound.Beep(1000,200)
            except: pass

    def render(self,camera_surface,nearby,speed_kmh):
        self.screen.blit(camera_surface,(0,0))
        y=6
        self._draw_text("ID  Dist(m)  Speed(km/h)  Intent  Hazard  Warning",8,y)
        y+=22
        for e in nearby[:8]:
            self._draw_text(f"{e.get('id','-'):4} {e.get('dist',0):6.1f} {e.get('speed_kmh',0):6.1f} "
                            f"{e.get('intent',''):8} {e.get('hazard_desc',''):10} {e.get('warning',''):12}",8,y)
            y+=18
        self._draw_text(f"Ego speed: {speed_kmh:.1f} km/h",8,y+6)
        with self.face_lock:
            if self.face_surf:
                self.screen.blit(self.face_surf,(8,WIN_H-self.face_surf.get_height()-8))
                if self.face_label: self._draw_text(self.face_label,8,WIN_H-self.face_surf.get_height()-28)
                if self.face_cond: self._draw_text(self.face_cond,8,WIN_H-8)
        # fade messages
        now=time.time()
        self.msgs = [m for m in self.msgs if now-m["ts"] < MSG_FADE_TIME]
        y_msg = WIN_H-18
        for m in reversed(self.msgs):
            self._draw_text(m["text"], WIN_W-480, y_msg, m["color"])
            y_msg -= 18
        pygame.display.flip()

    def _draw_text(self,text,x,y,color=(255,255,255)):
        surf=self.font.render(text,True,color)
        self.screen.blit(surf,(x,y))

# ---------------- V2V DEMO ----------------
class V2VDemo:
    def __init__(self, world, bp_lib):
        self.world=world; self.bp_lib=bp_lib
        self.actors=[]
    def spawn_merging(self,ego):
        spawn_points=self.world.get_map().get_spawn_points()
        if len(spawn_points)<2: return
        car_bp=self.bp_lib.filter("model3")[0]
        for i in range(2):
            vehicle=self.world.try_spawn_actor(car_bp,random.choice(spawn_points))
            if vehicle:
                vehicle.set_autopilot(True)
                self.actors.append(vehicle)
    def destroy(self):
        for a in self.actors:
            try: a.destroy()
            except: pass
        self.actors=[]

# ---------------- MAIN ----------------
def main():
    pygame.init()
    client = carla.Client("127.0.0.1",2000)
    client.set_timeout(10.0)
    world = client.get_world()
    bp_lib = world.get_blueprint_library()
    vehicle_bp = bp_lib.filter("model3")[0]
    spawn_points = world.get_map().get_spawn_points()
    ego = world.try_spawn_actor(vehicle_bp, random.choice(spawn_points))
    if not ego:
        raise RuntimeError("Failed to spawn ego vehicle")
    ego.set_autopilot(True)

    manual_mode = False
    v2v_demo = False
    seg_overlay = False   # toggled by key 5
    weather_index = 0
    WEATHERS = [carla.WeatherParameters.ClearNoon,
                carla.WeatherParameters.CloudyNoon,
                carla.WeatherParameters.WetNoon,
                carla.WeatherParameters.WetCloudyNoon,
                carla.WeatherParameters.MidRainyNoon,
                carla.WeatherParameters.HardRainNoon,
                carla.WeatherParameters.SoftRainNoon]
    world.set_weather(WEATHERS[weather_index])

    # cameras
    cam_bp = bp_lib.find("sensor.camera.rgb")
    cam_bp.set_attribute("image_size_x", str(WIN_W))
    cam_bp.set_attribute("image_size_y", str(WIN_H))
    cam_bp.set_attribute("fov", "100")

    front_cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=2.0, z=1.8)), attach_to=ego)
    rear_cam  = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=-3.0, z=1.8), carla.Rotation(yaw=180)), attach_to=ego)
    top_cam   = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=0, y=0, z=25), carla.Rotation(pitch=-90)), attach_to=ego)
    int_cam1  = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=0.8, y=0.0, z=1.2)), attach_to=ego)    # driver-eye
    int_cam2  = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=0.8, y=0.3, z=1.2), carla.Rotation(yaw=15, pitch=-5)), attach_to=ego)  # dash view

    # semantic segmentation sensor (separate sensor)
    seg_bp = bp_lib.find("sensor.camera.semantic_segmentation")
    seg_bp.set_attribute("image_size_x", str(WIN_W))
    seg_bp.set_attribute("image_size_y", str(WIN_H))
    seg_bp.set_attribute("fov", "100")
    seg_cam = world.spawn_actor(seg_bp, carla.Transform(carla.Location(x=2.0, z=1.8)), attach_to=ego)

    # frames storage
    frames = {"front": None, "rear": None, "top": None, "int1": None, "int2": None}
    seg_ids = {"data": None}  # store latest segmentation class ids
    frame_lock = threading.Lock()

    def rgb_listener(name):
        def _cb(img):
            arr = np.frombuffer(img.raw_data, dtype=np.uint8)
            arr = arr.reshape((img.height, img.width, 4))
            bgr = arr[:, :, :3].copy()   # BGR order
            with frame_lock:
                frames[name] = bgr
        return _cb

    def seg_listener(img):
        # CARLA semantic segmentation stores class id in the red channel (index 2) in raw BGRA buffer in most versions
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
        class_ids = arr[:, :, 2].astype(np.uint8)
        with frame_lock:
            seg_ids["data"] = class_ids

    # attach listeners
    front_cam.listen(rgb_listener("front"))
    rear_cam.listen(rgb_listener("rear"))
    top_cam.listen(rgb_listener("top"))
    int_cam1.listen(rgb_listener("int1"))
    int_cam2.listen(rgb_listener("int2"))
    seg_cam.listen(seg_listener)

    # wait for first RGB frame
    print("Waiting for camera frames...")
    while True:
        with frame_lock:
            if frames["front"] is not None and seg_ids["data"] is not None:
                break
        world.tick(); time.sleep(0.05)
    print("Cameras ready!")

    # segmentation color palette (BGR)
    # Using BGR because camera frames are BGR
    PALETTE = {
        7:  (255, 0, 255),   # Road -> Pink (RGB); we'll treat as RGB then convert to BGR
        22: (255, 255, 0),   # Lane markings -> Yellow
        10: (255, 0, 0),     # Vehicles -> Red
        4:  (0, 0, 255),     # Pedestrians -> Blue
        8:  (0, 255, 0),     # Bikes -> Green
    }
    # Convert palette to BGR tuples
    PALETTE_BGR = {k: (v[2], v[1], v[0]) for k, v in PALETTE.items()}  # RGB->BGR
    DEFAULT_BGR = (50, 50, 50)

    # threads and utilities
    v2v = V2VReceiver(); v2v.start()
    hud = HUD(WIN_W, WIN_H)
    emo_rx = EmotionUDPReceiver(hud); emo_rx.start()
    v2v_demo_system = V2VDemo(world, bp_lib)

    clock = pygame.time.Clock()
    current_cam = "front"

    try:
        while True:
            # events
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    raise KeyboardInterrupt
                if ev.type == pygame.KEYDOWN:
                    if ev.key == K_ESCAPE:
                        raise KeyboardInterrupt
                    if ev.key == K_1: current_cam = "front"
                    if ev.key == K_2: current_cam = "rear"
                    if ev.key == K_3: current_cam = "top"
                    if ev.key == K_4: current_cam = "int1"
                    if ev.key == K_6: current_cam = "int2"
                    if ev.key == K_5:
                        seg_overlay = not seg_overlay
                        hud.add_message(f"Segmentation overlay {'ON' if seg_overlay else 'OFF'}", sound=True)
                    if ev.key == K_p:
                        manual_mode = not manual_mode
                        ego.set_autopilot(not manual_mode)
                        hud.add_message(f"{'Manual' if manual_mode else 'Autopilot'} mode toggled", sound=True)
                    if ev.key == K_v:
                        v2v_demo = not v2v_demo
                        if v2v_demo:
                            v2v_demo_system.spawn_merging(ego)
                            hud.add_message("V2V Demo started", sound=True)
                        else:
                            v2v_demo_system.destroy()
                            hud.add_message("V2V Demo stopped", sound=True)
                    if ev.key == K_TAB:
                        weather_index = (weather_index + 1) % len(WEATHERS)
                        world.set_weather(WEATHERS[weather_index])
                        hud.add_message("Weather changed", sound=True)

            # read current camera frame and seg ids under lock
            with frame_lock:
                base_bgr = frames.get(current_cam)
                seg_class = seg_ids.get("data")
            if base_bgr is None:
                base_bgr = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)

            # If overlay requested and segmentation data exists -> compose overlay
            if seg_overlay and seg_class is not None:
                # Build color mask (BGR) from class ids
                mask = np.zeros((seg_class.shape[0], seg_class.shape[1], 3), dtype=np.uint8)
                # fill default
                mask[:, :] = DEFAULT_BGR
                for cid, color_bgr in PALETTE_BGR.items():
                    mask[seg_class == cid] = color_bgr
                # Resize mask if resolution mismatches (shouldn't, but safe)
                if mask.shape[:2] != base_bgr.shape[:2]:
                    mask = cv2.resize(mask, (base_bgr.shape[1], base_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
                # blend: base_bgr (BGR) with mask
                blended = cv2.addWeighted(base_bgr.astype(np.uint8), 1.0 - SEG_ALPHA, mask.astype(np.uint8), SEG_ALPHA, 0)
                display_bgr = blended
            else:
                display_bgr = base_bgr

            # convert to RGB for pygame surf (pygame expects RGB-like with surfarray used swapaxes)
            rgb_display = display_bgr[:, :, ::-1]  # BGR -> RGB
            try:
                cam_surface = pygame.surfarray.make_surface(rgb_display.swapaxes(0, 1))
            except Exception:
                cam_surface = pygame.Surface((WIN_W, WIN_H))
                cam_surface.fill((0, 0, 0))

            # speed
            vel = ego.get_velocity()
            speed_m_s = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
            speed_kmh = speed_m_s * 3.6

            # V2V processing (smooth: keep messages until cleaned; csv logging handled in thread)
            msgs = v2v.get_messages()
            nearby = []
            for m in msgs:
                try:
                    mx, my = float(m.get("x", 0)), float(m.get("y", 0))
                    mid, spd = m.get("id"), float(m.get("speed", 0))
                    hazard = m.get("hazard", False)
                    hazard_desc = m.get("hazard_desc", "") if hazard else ""
                    dx, dy = mx - ego.get_location().x, my - ego.get_location().y
                    dist = math.sqrt(dx*dx + dy*dy)
                    if dist <= V2V_RANGE:
                        warn = "COLLISION_RISK" if (dist / max(speed_m_s, 0.1)) < 2 else ""
                        nearby.append({"id": mid, "dist": dist, "speed_kmh": spd,
                                       "intent": m.get("intent", "unknown"),
                                       "hazard_desc": hazard_desc, "warning": warn})
                        if warn:
                            # hud will ensure we show collision warning at most 2 times per vehicle
                            hud.add_message(f"⚠ Collision risk with {mid}", color=(255,0,0), sound=True, vehicle_id=mid)
                except: pass
            hud.update_v2v_table(nearby)

            # Emotion override
            emo, conds, cond_text = emo_rx.get()
            if emo in ["sad", "angry", "scared", "surprised"]:
                ego.set_autopilot(False)
                ego.apply_control(carla.VehicleControl(brake=1.0))
                hud.add_message(f"Emotion {emo.upper()} detected: car stopped!", color=(255,0,255), sound=True)

            # Maintenance demo (these are generic messages; collision warnings are separate)
            if random.random() < 0.001:
                hud.add_message("⚙ Engine check recommended", color=(255,128,0), sound=True)
            if random.random() < 0.001:
                hud.add_message("⛽ Petrol low", color=(255,255,0), sound=True)

            # Render HUD (HUD unchanged except collision de-dupe logic)
            hud.render(cam_surface, nearby, speed_kmh)

            # Manual control (WASD + arrows)
            keys = pygame.key.get_pressed()
            if manual_mode:
                steer = 0.0; throttle = 0.0; brake = 0.0
                if keys[K_w] or keys[K_UP]: throttle = 0.6
                if keys[K_s] or keys[K_DOWN]: brake = 0.6
                if keys[K_a] or keys[K_LEFT]: steer = -0.4
                if keys[K_d] or keys[K_RIGHT]: steer = 0.4
                ego.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))

            clock.tick(20)

    except KeyboardInterrupt:
        print("Exiting...")
    finally:
        try:
            emo_rx.stop()
            v2v.stop()
        except: pass
        for cam in [front_cam, rear_cam, top_cam, int_cam1, int_cam2, seg_cam]:
            try: cam.stop(); cam.destroy()
            except: pass
        try: v2v_demo_system.destroy()
        except: pass
        try: ego.destroy()
        except: pass
        pygame.quit()

if __name__ == "__main__":
    main()
