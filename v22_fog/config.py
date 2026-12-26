"""Frozen mission and model parameters. Serialized text is also valid YAML."""
from dataclasses import asdict, dataclass, field, fields
import json
import math
from numbers import Real

from uav_cont import config as physical
from uav_cont.training_config import ContinuousTrainConfig

FIRST_ARMS = ("bilinear", "gaussian", "radius_mask")
MODES = FIRST_ARMS + ("zero",)
OBS_DIM = 85


@dataclass(frozen=True)
class Mission:
    span_m: float = physical.MAP_SPAN_M
    n: int = physical.N_TARGETS
    service_s: tuple = physical.SERVICE_S
    dt_s: float = physical.DT_S
    vmax: float = physical.V_MAX_MS
    accel: float = physical.A_MAX_MS2
    physics_s: float = physical.PHYSICS_S
    landing_m: float = physical.BASE_LAND_RADIUS_M
    reserve_ratio: float = .2
    interval_m: float = 100.
    window_s: float = .5
    fine: int = 400
    grid: int = 40
    obs_dim: int = OBS_DIM
    sigma_m: float = 200.
    action_dim: int = 2
    assistance: str = "none"


@dataclass(frozen=True)
class MapConfig:
    # Inclusive endpoints, not half-open slices.
    diagnostic: tuple = (21000, 21049)
    dev: tuple = (23000, 23049)
    test: tuple = (26000, 26099)
    train: tuple = (100000, 109999)
    demand_stream: int = 210
    permutation_stream: int = 2200


@dataclass(frozen=True)
class Rewards:
    collect: float = physical.COLLECT_REWARD
    energy: float = physical.ENERGY_WEIGHT
    wall: float = physical.WALL
    success: float = physical.SUCCESS
    failure: float = physical.FAILURE
    shaping: float = physical.SHAPING
    unit_m: float = physical.SHAPING_UNIT_M
    eval_shaping: float = 1.
    eval_scale: float = .1
    train_shaping: float = 4.9
    rx_per_s: float = 1.2
    step: float = -.2
    coverage: float = 8.
    discovery: float = .4
    discovery_cap: float = 8.


@dataclass(frozen=True)
class NetworkConfig:
    conv_channels: tuple = (2, 8, 16, 16)
    kernel_stride_padding: tuple = (3, 2, 1)
    cnn_projection: tuple = (400, 64)
    mlp_projection: tuple = (OBS_DIM, 128)
    fusion_width: int = 256
    activation: str = "relu"
    ppo_mean: str = "tanh"
    ppo_log_std: float = -1.2
    ppo_clamp: tuple = (-3., 1.)
    sac_clamp: tuple = (-5., 2.)
    sac_auto_temperature: bool = True
    sac_q_projection: tuple = (194, 256, 1)
    ppo_lanes: int = 16
    sac_lanes: int = 8
    checkpoints: tuple = (40000, 80000, 160000)
    # Only checkpoints above are evaluation points, not every multiple of 40k.
    schedule: ContinuousTrainConfig = ContinuousTrainConfig(steps=160000, eval_every=40000)


WORLD = Mission()
MAPS = MapConfig()
REWARDS = Rewards()


@dataclass(frozen=True)
class FogConfig:
    """Caller must choose the position arm. A single radius enforces Rd == Rc."""
    mode: str
    radius_m: float = 600.
    drone: str = "DJI M3E"
    rx_w: float = .5
    query_w: float = .5
    use_explore_bonus: bool = True
    horizon: int = 600
    world: Mission = field(default=WORLD, init=False)
    maps: MapConfig = field(default=MAPS, init=False)
    rewards: Rewards = field(default=REWARDS, init=False)
    network: NetworkConfig = field(default=NetworkConfig(), init=False)

    def __post_init__(self):
        if type(self.horizon) is not int or self.horizon not in (600, 800):
            raise ValueError("expected integer horizon 600 or 800")
        for name in ("radius_m", "rx_w", "query_w"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"expected numeric {name}")
            object.__setattr__(self, name, float(value))
        if self.mode not in MODES or self.radius_m not in (600., 800.):
            raise ValueError("select an R4 mode and Rd=Rc of 600 or 800 m")
        if self.drone not in ("DJI M3E", "DJI M4E"):
            raise ValueError("expected DJI M3E or DJI M4E")
        if any(isinstance(w, bool) or not math.isfinite(w) or w < 0
               for w in (self.rx_w, self.query_w)):
            raise ValueError("power must be finite and nonnegative")
        if type(self.use_explore_bonus) is not bool:
            raise ValueError("use_explore_bonus must be boolean")
        if physical.get_spec(self.drone).fixed_reserve_ratio != .2:
            raise ValueError("incompatible reserve")

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False, indent=2)

    @classmethod
    def from_json(cls, text):
        """Require a complete snapshot, including unchanged fixed fields."""
        data = json.loads(text)
        if cls is FogConfig and isinstance(data, dict) and "observation" in data:
            from .sense import SenseConfig
            return SenseConfig.from_json(text)
        if cls is FogConfig and isinstance(data, dict) and "arm" in data:
            return PilotConfig.from_json(text)
        if not isinstance(data, dict) or set(data) != {f.name for f in fields(cls)}:
            raise ValueError("expected a complete configuration snapshot")
        cfg = cls(**{f.name: data[f.name] for f in fields(cls) if f.init})
        if data != json.loads(cfg.to_json()):
            raise ValueError("incompatible or unknown frozen configuration fields")
        return cfg


@dataclass(frozen=True)
class PilotConfig(FogConfig):
    arm: str = "A"

    def __post_init__(self):
        super().__post_init__()
        if self.arm not in ("A", "B", "C"):
            raise ValueError("unknown reward pilot")
        if self.arm == "C":
            object.__setattr__(self, "rewards", Rewards(coverage=4.))
