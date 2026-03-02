#!/usr/bin/env python3
# npc_v2v.py
"""
Spawn NPC vehicles (crowded) and broadcast V2V telemetry.
Some NPCs (approx 1 in 20) behave unpredictably (run red light / sudden brake / random stops).
"""

import argparse
import random
import time
import math
import socket
import json
import sys
import glob
import os

# try to find CARLA egg if not installed as package
try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major, sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except Exception:
    pass

import carla

V2V_HOST = "127.0.0.1"
V2V_PORT = 9999

def connect_v2v(retries=5, wait=2.0):
    for i in range(retries):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.connect((V2V_HOST, V2V_PORT))
            s.settimeout(0.01)
            print("✅ NPC connected to V2V server")
            return s
        except Exception as e:
            print("⚠️ NPC V2V connection failed:", e, "- retrying...")
            time.sleep(wait)
    print("❌ NPC could not connect to V2V server")
    return None

def spawn_vehicles(world, count, tm_port=None):
    bp_lib = world.get_blueprint_library()
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    vehicles = []
    blueprints = bp_lib.filter('vehicle.*')

    for i in range(min(count, len(spawn_points))):
        bp = random.choice(blueprints)
        transform = spawn_points[i]
        try:
            vehicle = world.try_spawn_actor(bp, transform)
            if vehicle is None:
                continue
            # set autopilot
            vehicle.set_autopilot(True)
            vehicles.append(vehicle)
        except Exception:
            continue
    return vehicles

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--num", type=int, default=40, help="number of vehicles to spawn")
    args = parser.parse_args()

    client = carla.Client("localhost", 2000)
    client.set_timeout(10.0)
    world = client.get_world()

    print("Spawning NPCs...")
    vehicles = spawn_vehicles(world, args.num)
    print(f"✅ Spawned {len(vehicles)} NPCs")

    # pick ~1 in 20 to misbehave (sudden brake, run signal, random stop)
    misbehave_ids = set()
    for v in vehicles:
        if random.random() < 0.05:  # approx 1 in 20
            misbehave_ids.add(v.id)

    sock = connect_v2v()

    try:
        while True:
            world.wait_for_tick()
            for v in vehicles:
                if not v.is_alive:
                    continue
                trans = v.get_transform()
                vel = v.get_velocity()
                speed = math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                yaw = trans.rotation.yaw
                # Intent: choose based on lane or random small change
                intent = "straight"
                # small chance of turning intent whether actual turning may happen later
                r = random.random()
                if r < 0.02:
                    intent = random.choice(["left", "right"])
                # If this vehicle is misbehaving occasionally do sudden brake or stop
                hazard = False
                hazard_desc = ""
                if v.id in misbehave_ids and random.random() < 0.02:
                    # apply sudden brake for a short time
                    try:
                        ctrl = carla.VehicleControl()
                        ctrl.brake = 1.0
                        v.apply_control(ctrl)
                        hazard = True
                        hazard_desc = "unexpected_brake"
                    except Exception:
                        pass
                # occasionally run red lights (approx for misbehave)
                if v.id in misbehave_ids and random.random() < 0.01:
                    hazard = True
                    hazard_desc = "ran_signal"

                msg = {
                    "id": v.id,
                    "type": "vehicle",
                    "x": trans.location.x,
                    "y": trans.location.y,
                    "speed": speed,
                    "yaw": yaw,
                    "vel_x": vel.x,
                    "vel_y": vel.y,
                    "intent": intent,
                    "hazard": hazard,
                    "hazard_desc": hazard_desc
                }
                try:
                    if sock:
                        sock.sendall((json.dumps(msg) + "\n").encode("utf-8"))
                except Exception:
                    # try reconnect
                    sock = connect_v2v(retries=3, wait=1.0)
            # small sleep to limit broadcast frequency
            time.sleep(0.15)
    except KeyboardInterrupt:
        print("Stopping NPC broadcaster...")
    finally:
        print("Cleaning up NPCs...")
        for v in vehicles:
            try:
                v.destroy()
            except Exception:
                pass
        if sock:
            try:
                sock.close()
            except:
                pass

if __name__ == "__main__":
    main()
