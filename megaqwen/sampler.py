"""FlowMatch Euler sampler.

The base checkpoint uses 40 steps with an exponential time shift; the Turbo
checkpoint ships its own 8-step sigma grid.  Both append a terminal 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx

TURBO_SIGMAS = (
    1.0,
    0.978453,
    0.95418,
    0.926626,
    0.89508,
    0.845148,
    0.704534,
    0.414568,
)


@dataclass
class FlowMatchSchedule:
    sigmas: mx.array  # [steps + 1], decreasing, ends at 0
    timesteps: mx.array  # [steps] = sigmas[:-1] * 1000

    @property
    def steps(self) -> int:
        return self.sigmas.shape[0] - 1


def _dynamic_mu(seq_len: int, base_seq_len: int = 256, max_seq_len: int = 4096,
                base_shift: float = 0.5, max_shift: float = 1.15) -> float:
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return seq_len * m + b


def _time_shift(sigmas: mx.array, mu: float) -> mx.array:
    shift = math.exp(mu)
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


def _shift_terminal(sigmas: mx.array, terminal: float) -> mx.array:
    # diffusers stretch_shift_to_terminal: map the last sigma to `terminal`
    one_minus_z = 1.0 - sigmas
    scale = one_minus_z[-1] / (1.0 - terminal)
    return 1.0 - one_minus_z / scale


def base_schedule(num_steps: int = 40, seq_len: int = 4096,
                  shift_terminal: float = 0.02) -> FlowMatchSchedule:
    if num_steps < 2:
        raise ValueError("num_steps must be >= 2")
    sigmas = mx.linspace(1.0, 1.0 / num_steps, num_steps)
    sigmas = _time_shift(sigmas, _dynamic_mu(seq_len))
    if shift_terminal is not None:
        sigmas = _shift_terminal(sigmas, shift_terminal)
    sigmas = mx.concatenate([sigmas, mx.zeros((1,), dtype=sigmas.dtype)])
    return FlowMatchSchedule(sigmas=sigmas, timesteps=sigmas[:-1] * 1000.0)


def turbo_schedule() -> FlowMatchSchedule:
    sigmas = mx.array(TURBO_SIGMAS + (0.0,), dtype=mx.float32)
    return FlowMatchSchedule(sigmas=sigmas, timesteps=sigmas[:-1] * 1000.0)


def euler_step(x: mx.array, velocity: mx.array, sigma: float, sigma_next: float) -> mx.array:
    """One FlowMatch Euler step: x + (sigma_next - sigma) * v."""
    return x + (float(sigma_next) - float(sigma)) * velocity
