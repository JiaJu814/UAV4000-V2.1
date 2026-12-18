"""Continuous 2D UAV environment constants, reusing frozen M4E/M3E DroneSpec from uav92."""
from uav92.config import (
    DroneSpec,
    get_spec,
    N_TARGETS,
    MAX_STEPS,
    COLLECT_REWARD,
    ENERGY_WEIGHT,
    SHAPING,
    WALL,
    SUCCESS,
    FAILURE,
    RX_W,
)

MAP_SPAN_M = 4000.0
DT_S = 2.5                 # Matches uav92 (50 m / 20 m/s = 2.5 s per step)
V_MAX_MS = 20.0            # Max horizontal speed (m/s)
A_MAX_MS2 = 2.0
PHYSICS_S = 0.1
OBS_DIM = 68
SERVICE_S = (2.0, 5.0)
SHAPING_UNIT_M = 50.0      # Normalizes Euclidean distance shaping to match uav92 scale
BASE_LAND_RADIUS_M = 20.0  # Landing zone radius around base (0, 0) in continuous plane

# In continuous space, exact 0 m contact has probability 0; 10 m represents close-hover collection.
RADII = (10.0, 50.0, 75.0, 100.0)


def environment_config(map_mode: str = "continuous"):
    """Geometry metadata stored in every continuous run config and checkpoint."""
    return dict(
        mode="2d_continuous",
        action_space="velocity_xy",
        map_mode=map_mode,
        coordinate_span_m=MAP_SPAN_M,
        dt_s=DT_S,
        v_max_ms=V_MAX_MS,
        a_max_ms2=A_MAX_MS2, physics_s=PHYSICS_S, obs_dim=OBS_DIM,
        service_s=SERVICE_S, scheduler="shortest_remaining_then_id", rx_w=RX_W,
        base_land_radius_m=BASE_LAND_RADIUS_M,
        n_targets=N_TARGETS,
        radii=list(RADII),
        max_steps=MAX_STEPS,
    )
