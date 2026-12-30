from collections import deque
from typing import NamedTuple

import torch
from torchdiffeq import odeint


class Segment(NamedTuple):
    left: torch.Tensor
    right: torch.Tensor
    slope_left: torch.Tensor | None = None
    slope_right: torch.Tensor | None = None

    def at(self, u):
        if self.slope_left is None:
            return self.left + u * (self.right - self.left)
        return (
            self.left
            + u * u * (3 - 2 * u) * (self.right - self.left)
            + u * (1 - u) * ((1 - u) * self.slope_left - u * self.slope_right)
        )


def solve(func, history, operators, weather, tau, dt):
    if not isinstance(tau, int) or tau < 1 or dt <= 0 or len(history) != tau + 1:
        raise ValueError("Need tau+1 states, positive integer lag and positive step")
    if len(operators) != len(weather) or not len(operators):
        raise ValueError("Expected one operator and weather record per interval")
    segments = deque(
        (Segment(a, b) for a, b in zip(history[:-1], history[1:], strict=True)), maxlen=tau
    )
    state = history[-1]
    grid = state.new_tensor([0.0, 1.0])
    results = []
    for k, (op, factors) in enumerate(zip(operators, weather, strict=True)):
        lagged = segments[0]
        start_slope = []

        def rhs(u, h, *, lagged=lagged, op=op, factors=factors, start_slope=start_slope):
            derivative = dt * func(h, lagged.at(u), op, factors)
            if not start_slope:
                start_slope.append(derivative)
            return derivative

        end = odeint(rhs, state, grid, method="rk4")[-1]
        if k + tau < len(operators):
            end_slope = dt * func(end, lagged.right, op, factors)
            segments.append(Segment(state, end, start_slope[0], end_slope))
        else:
            segments.popleft()
        results.append(end)
        state = end
    return torch.stack(results)
