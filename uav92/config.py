"""UAV92-Q-01A: Immutable drone physical parameters and spec accessor."""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DroneSpec:
    """Immutable physical and energy parameters for a drone model."""
    name: str
    battery_rated_energy_wh: float
    initial_full_energy_j: float
    fixed_reserve_ratio: float
    reserve_energy_j: float
    task_available_energy_j: float
    hover_power_w: float
    cruise_power_20ms_w: float
    max_climb_speed_ms: float
    max_descent_speed_ms: float
    fixed_operation_height_m: float
    takeoff_energy_j: float
    landing_energy_j: float
    collection_time_s: float
    collection_energy_j: float
    horizontal_cruise_speed_ms: float
    step_energy_j: float


# Frozen numeric constants from design spec Section 2 (Caliber A)
_M4E = DroneSpec(
    name="DJI M4E",
    battery_rated_energy_wh=99.5,
    initial_full_energy_j=358200.0,
    fixed_reserve_ratio=0.20,
    reserve_energy_j=71640.0,
    task_available_energy_j=286560.0,
    hover_power_w=142.1429,
    cruise_power_20ms_w=215.05,
    max_climb_speed_ms=10.0,
    max_descent_speed_ms=8.0,
    fixed_operation_height_m=50.0,
    takeoff_energy_j=710.7143,
    landing_energy_j=888.3929,
    collection_time_s=2.0,
    collection_energy_j=285.2857,
    horizontal_cruise_speed_ms=20.0,
    step_energy_j=537.6250,
)

_M3E = DroneSpec(
    name="DJI M3E",
    battery_rated_energy_wh=77.0,
    initial_full_energy_j=277200.0,
    fixed_reserve_ratio=0.20,
    reserve_energy_j=55440.0,
    task_available_energy_j=221760.0,
    hover_power_w=121.5789,
    cruise_power_20ms_w=184.40,
    max_climb_speed_ms=8.0,
    max_descent_speed_ms=6.0,
    fixed_operation_height_m=50.0,
    takeoff_energy_j=759.8684,
    landing_energy_j=1013.1579,
    collection_time_s=2.0,
    collection_energy_j=244.1579,
    horizontal_cruise_speed_ms=20.0,
    step_energy_j=461.0000,
)

_DRONE_REGISTRY: Dict[str, DroneSpec] = {
    "DJI M4E": _M4E,
    "DJI M3E": _M3E,
}


def get_spec(drone: str) -> DroneSpec:
    """
    Retrieve the immutable DroneSpec for the given drone name.

    Args:
        drone: Drone model name, e.g. "DJI M4E" or "DJI M3E".

    Returns:
        Frozen DroneSpec instance.

    Raises:
        KeyError: If the drone name is not in the registry.
    """
    return _DRONE_REGISTRY[drone]


GRID_SIZE = 81  # 0, 50, ..., 4000 m: eighty-one reachable positions per axis.
STEP_M = 50.0
N_TARGETS = 20
RADII = (0, 50, 75, 100)  # Horizontal collection radii in metres
MAX_STEPS = 600
ACTIONS = ((1, 0), (0, -1), (-1, 0), (0, 1))
COLLECT_REWARD = 20.0
ENERGY_WEIGHT = 0.001
SHAPING = 0.2
WALL = -2.0
SUCCESS = 150.0
FAILURE = -100.0
RX_W = 0.5


def environment_config():
    """Geometry stored in every new result and checkpoint."""
    return dict(grid_size=GRID_SIZE, step_m=STEP_M,
                coordinate_span_m=(GRID_SIZE - 1) * STEP_M,
                n_targets=N_TARGETS, radii=list(RADII))
