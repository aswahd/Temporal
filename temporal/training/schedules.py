from collections.abc import Sequence

from fvcore.common.param_scheduler import (
    CosineParamScheduler,
    LinearParamScheduler,
    ParamScheduler,
)


class CompositeParamScheduler(ParamScheduler):
    """
    Chain schedulers across fractional lengths that (after normalization) sum to 1.

    Example:
        CompositeParamScheduler(
            [LinearParamScheduler(a, b), CosineParamScheduler(b, c)],
            lengths=[0.1, 0.9]
        )
    """

    def __init__(
        self, schedulers: Sequence[ParamScheduler], lengths: Sequence[float]
    ) -> None:
        if not schedulers:
            raise ValueError("CompositeParamScheduler requires at least one scheduler.")
        if len(schedulers) != len(lengths):
            raise ValueError("schedulers and lengths must have the same length.")
        L = [float(x) for x in lengths]
        total = sum(L)
        if total <= 0:
            raise ValueError("Sum of lengths must be > 0.")

        # normalize lengths to sum to 1
        self._schedulers: list[ParamScheduler] = list(schedulers)
        self._lengths = [x / total for x in L]

        # build cumulative right-open segments: [start, end)
        self._bounds = []
        s = 0.0
        for seg in self._lengths:
            e = s + seg
            self._bounds.append((s, e))
            s = e
        # Numerically ensure the last segment ends at 1.0 exactly
        self._bounds[-1] = (self._bounds[-1][0], 1.0)

    def __call__(self, where: float) -> float:
        # Clamp into [0, 1 - eps)
        w = max(0.0, min(where, 1.0 - self.WHERE_EPSILON))

        # Find the segment such that start <= w < end (right-open)
        for (start, end), sched in zip(self._bounds, self._schedulers):
            if w < end - self.WHERE_EPSILON or end >= 1.0:
                seg_len = max(end - start, 1e-12)
                local = (w - start) / seg_len  # map to [0,1)
                # Local might hit 1.0 numerically—clip just like above
                local = max(0.0, min(local, 1.0 - self.WHERE_EPSILON))
                return float(sched(local))

        # Fallback: use the last scheduler at its right edge
        return float(self._schedulers[-1](1.0 - self.WHERE_EPSILON))


class WarmupThenCosineParamScheduler(ParamScheduler):
    """
    Linear warmup followed by cosine annealing over explicit optimizer steps.

    Args:
        start_value: Value at optimizer step zero.
        peak_value: Value at `warmup_steps`.
        end_value: Value at `total_steps`.
        warmup_steps: Number of optimizer updates used for linear warmup.
        total_steps: Total optimizer-update budget for the complete schedule.
    """

    def __init__(
        self,
        start_value: float = 1e-3,
        peak_value: float = 1.0,
        end_value: float = 0.0,
        warmup_steps: int = 0,
        total_steps: int = 1,
    ) -> None:
        if type(total_steps) is not int or type(warmup_steps) is not int:
            raise TypeError("warmup_steps and total_steps must be integers")
        self.total_steps = total_steps
        if self.total_steps < 1:
            raise ValueError("total_steps must be positive")
        if not 0 <= warmup_steps < self.total_steps:
            raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < total_steps")
        warmup_ratio = warmup_steps / self.total_steps

        pieces: list[ParamScheduler] = []
        lengths: list[float] = []

        if warmup_ratio > 0.0 and start_value != peak_value:
            pieces.append(LinearParamScheduler(start_value, peak_value))
            lengths.append(warmup_ratio)
        elif warmup_ratio > 0.0:
            # Warmup segment is constant at peak_value
            pieces.append(LinearParamScheduler(peak_value, peak_value))
            lengths.append(warmup_ratio)

        if warmup_ratio < 1.0:
            pieces.append(CosineParamScheduler(peak_value, end_value))
            lengths.append(1.0 - warmup_ratio)

        if not pieces:
            # Degenerate case: no warmup and no remain -> constant at peak_value
            pieces = [LinearParamScheduler(peak_value, peak_value)]
            lengths = [1.0]

        self._composite = CompositeParamScheduler(pieces, lengths)

    def __call__(self, where: float, step: int) -> float:
        del where
        if type(step) is not int:
            raise TypeError("optimizer step must be an integer")
        if step < 0:
            raise ValueError("optimizer step must be non-negative")
        progress = min(step, self.total_steps) / self.total_steps
        return float(self._composite(progress))
