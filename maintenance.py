# maintenance.py
# Minimal MaintenanceManager used by gocar.py
# update_status(vehicle_state) -> (warnings, actions)
# vehicle_state: {'speed': float(km/h), 'location': carla.Location, 'camera_index': int, ...}

class MaintenanceManager:
    def __init__(self):
        self.persistent = []
        self.last_warning_time = 0.0

    def update_status(self, vehicle_state):
        warnings = []
        actions = {}

        speed = vehicle_state.get('speed', 0.0)
        cam_idx = vehicle_state.get('camera_index', 0)

        # Example: if front camera is OFF (not index 0) warn driver
        if cam_idx != 0:
            warnings.append("FRONT CAMERA OFF - KEEP EYES ON ROAD")

        # low-speed danger example
        if speed > 120:
            warnings.append("OVERSPEED - SLOW DOWN")
            actions['apply_brake'] = 0.5

        # example hazard: unexpected_brake flagged earlier by v2v could be placed into persistent list externally
        # maintain maximum of few persistent messages
        if len(self.persistent) > 0:
            for p in self.persistent:
                if p not in warnings:
                    warnings.append(p)

        # return warnings and suggested actions (may be empty)
        return warnings, actions

    def add_persistent_warning(self, s):
        if s not in self.persistent:
            self.persistent.insert(0, s)
            if len(self.persistent) > 6:
                self.persistent = self.persistent[:6]
