"""Toy-scale (real toycar physical spec) simulation profile on MetaDrive.

Physical spec (from toycar/sim/report.md + toycar CAD notes):
- mass 0.812 kg, wheelbase 0.160 m, track 0.164 m, wheel radius 0.038 m, width ~0.20 m
- max speed ~0.231 m/s (full throttle, 2S N20 + 16T/40T belt), steering max inner 28.11 deg
- steering command +/-21 deg horn maps to wheel angles; single rear motor, no encoder
- camera at x=+0.0875 m forward, z=0.168 m above ground (on 360 deg pan mast), facing forward
"""
from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.component.pg_space import ParameterSpace, ConstantSpace


# Uniform 10x scale: toycar (0.22 m long, max 0.231 m/s, min turn radius 0.545 m) is simulated
# at 2.2 m long, 2.31 m/s, 5.45 m radius so MetaDrive's 3.2 m lane / PG blocks work natively.
TOY_SCALE = 10.0


class ToyCarVehicle(DefaultVehicle):
    PARAMETER_SPACE = ParameterSpace(
        dict(
            wheel_friction=ConstantSpace(0.85),
            max_engine_force=ConstantSpace(300.0),
            max_brake_force=ConstantSpace(800.0),
            max_steering=ConstantSpace(16.4),  # matches real min turn radius 0.545 m * 10
            max_speed_km_h=ConstantSpace(8.3),  # 2.31 m/s * 10-scale = 8.3 km/h
        )
    )
    TIRE_RADIUS = 0.38
    TIRE_WIDTH = 0.26
    MASS = 812.0  # uniform 10x scale keeps real mass/force ratios (0.812 kg * 1000)
    LATERAL_TIRE_TO_CENTER = 0.82
    FRONT_WHEELBASE = 0.80
    REAR_WHEELBASE = 0.80
    CHASSIS_TO_WHEEL_AXIS = 0.2
    SUSPENSION_LENGTH = 3
    SUSPENSION_STIFFNESS = 30.0
    DEFAULT_LENGTH = 2.2
    DEFAULT_HEIGHT = 1.2
    DEFAULT_WIDTH = 2.0


def register_toycar_vehicle():
    from metadrive.component.vehicle import vehicle_type as vt
    vt.vehicle_type["toycar"] = ToyCarVehicle
    vt.vehicle_class_to_type[ToyCarVehicle] = "toycar"
    return vt.vehicle_type


TOY_VEHICLE_CONFIG = {
    "vehicle_model": "toycar",
    "image_source": "rgb_camera",
    "length": 2.2,
    "width": 2.0,
    "height": 1.2,
    "mass": 812.0,
    "show_navi_mark": False,
    "show_navigation_arrow": False,
}

# lane 0.32 m * 10 = 3.2 m, one lane (0.22 m car -> 2.2 m car)
TOY_MAP_CONFIG = {
    "lane_width": 3.2,
    "lane_num": 1,
    "exit_length": 10.0,
}
TOY_SPEED_LIMIT = 2.31  # m/s in 10x toy scale (= 0.231 m/s real)
