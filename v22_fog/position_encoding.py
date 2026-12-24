"""R4 per-frame position channel, reconstructed on the vector's device."""
import torch

from .config import OBS_DIM, WORLD, FogConfig

_GRID = WORLD.grid
_PITCH = WORLD.span_m / _GRID


def cnn_input(vec: torch.Tensor, cov40: torch.Tensor, cfg: FogConfig) -> torch.Tensor:
    """[B,85], uint8[B,40,40] -> float32[B,2,40,40]. No temporal state."""
    if vec.ndim != 2 or vec.shape[1] != OBS_DIM:
        raise ValueError("expected vec[B,85]")
    if cov40.shape != (len(vec), _GRID, _GRID) or cov40.dtype != torch.uint8:
        raise ValueError("expected uint8 coverage[B,40,40]")
    coverage = cov40.to(device=vec.device, dtype=torch.float32) / 100.
    if cfg.mode == "zero":
        return torch.stack((coverage, torch.zeros_like(coverage)), dim=1)

    q = vec[:, :2].float() * WORLD.span_m
    centers = (torch.arange(_GRID, dtype=torch.float32, device=vec.device) + .5) * _PITCH
    if cfg.mode == "bilinear":
        q = q.clamp(.5 * _PITCH, WORLD.span_m - .5 * _PITCH)
    dx = centers[None, None, :] - q[:, 0, None, None]
    dy = centers[None, :, None] - q[:, 1, None, None]
    if cfg.mode == "bilinear":
        # Product of two 1D tent functions, at most two nonzero weights per axis.
        position = (1. - dx.abs() / _PITCH).relu() * (1. - dy.abs() / _PITCH).relu()
    elif cfg.mode == "gaussian":
        position = torch.exp(-(dx.square() + dy.square()) / (2. * WORLD.sigma_m**2))
    elif cfg.mode == "radius_mask":
        position = (dx.square() + dy.square() <= cfg.radius_m**2).float()
    else:
        raise ValueError("unsupported R4 position mode")
    return torch.stack((coverage, position), dim=1)
