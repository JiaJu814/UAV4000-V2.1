"""Step 1: 2D continuous-motion UAV data collection package (parallel to uav92)."""
from .config import get_spec, RADII, MAP_SPAN_M, DT_S, V_MAX_MS, environment_config
from .uav_env import UAVContEnv

__all__ = [
    "get_spec",
    "RADII",
    "MAP_SPAN_M",
    "DT_S",
    "V_MAX_MS",
    "environment_config",
    "UAVContEnv",
]
