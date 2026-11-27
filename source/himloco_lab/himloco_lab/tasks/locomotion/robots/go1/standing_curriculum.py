"""Progress limits and checkpointed online promotion for the Go1 standing task."""

from bisect import bisect_right
from dataclasses import asdict
import math

from isaaclab.utils import configclass


@configclass
class StandingCurriculumCfg:
    # Reaching a boundary permits progression; the measured behavior gates it.
    iterations: tuple[int, ...] = (500, 1800, 4000, 5000)
    check_interval: int = 250
    consecutive_windows: int = 2
    min_samples: int = 1250  # 25 s of pooled steps in each measured behavior/group.
    anchor_probability: float = 0.20
    max_progress_step: float = 0.10
    min_standing_support: float = 0.90
    min_standing_heading_ok: float = 0.90
    min_slow_motion_success: float = 0.70
    max_slow_leg_contact: float = 0.10
    max_flat_failure_rate: float = 0.10
    enable_speed_curriculum: bool = True
    latest_full_dr_iteration: int | None = None


STAT_NAMES = (
    "stand", "supported", "standing_heading_ok", "forward", "forward_ok", "backward", "backward_ok",
    "slow_contact", "flat_episodes", "flat_failures", "speed_tail", "speed_tail_ok",
)


class StandingCurriculum:
    """The runner updates this at iteration boundaries; reset samples its current distribution."""

    _levels = (0., .25, .65, 1.)
    _delay_probabilities = (
        (1., 0., 0., 0., 0.),
        (.35, .65, 0., 0., 0.),
        (0., .25, .50, .25, 0.),
        (0., 0., 1. / 3., 1. / 3., 1. / 3.),
    )
    _gain_ranges = (0., 0., .05, .10)
    _speed_caps = (1.0, 1.2, 1.5)

    def __init__(self, cfg: StandingCurriculumCfg):
        # Hydra represents list overrides as lists even for tuple-valued fields.
        cfg = cfg.replace(iterations=tuple(cfg.iterations))
        if len(cfg.iterations) != 4 or list(cfg.iterations) != sorted(set(cfg.iterations)):
            raise ValueError("Expected four increasing warmup and DR ramp milestones.")
        if (cfg.iterations[0] < 0 or min(cfg.check_interval, cfg.min_samples, cfg.consecutive_windows) <= 0
                or not 0 < cfg.anchor_probability < 1 or not 0 < cfg.max_progress_step <= 1):
            raise ValueError("Invalid Go1 curriculum timing, mixture, or progression.")
        if cfg.latest_full_dr_iteration is not None and cfg.latest_full_dr_iteration < cfg.iterations[-1]:
            raise ValueError("The deadline for full actuator DR precedes its permitted milestone.")
        self.cfg = cfg
        self.progress = 0.
        self.speed_index = 0
        self.last_check = 0
        self.passing = 0
        self.failing = 0
        self.full_since = None

    @property
    def forward_cap(self):
        return self._speed_caps[self.speed_index]

    def _interpolate(self, knots, values, value):
        high = min(len(knots) - 1, max(1, bisect_right(knots, value)))
        low = high - 1
        fraction = min(1., max(0., (value - knots[low]) / (knots[high] - knots[low])))
        return values[low] + fraction * (values[high] - values[low])

    @property
    def delay_probabilities(self):
        return tuple(self._interpolate(self._levels, values, self.progress)
                     for values in zip(*self._delay_probabilities))

    @property
    def gain_range(self):
        return self._interpolate(self._levels, self._gain_ranges, self.progress)

    def due(self, iteration):
        return iteration - self.last_check >= self.cfg.check_interval

    def update(self, iteration, rows, *, has_randomized, allow_dr=True):
        """Use pooled counts from matched flat regimes, including early falls."""
        if not self.due(iteration):
            return {}
        self.last_check = iteration
        cap = self._interpolate(self.cfg.iterations, self._levels, iteration) if allow_dr else 0.
        minimum = 0.
        if allow_dr and self.cfg.latest_full_dr_iteration is not None:
            # A delayed copy of the permitted ramp guarantees a full-range training tail.
            required_iteration = iteration - (self.cfg.latest_full_dr_iteration - self.cfg.iterations[-1])
            minimum = self._interpolate(self.cfg.iterations, self._levels, required_iteration)
        scopes = ("anchor", "randomized") if has_randomized else ("anchor",)
        logged = {}
        ready = True
        enough = True
        speed_ready = True
        for scope, row in zip(scopes, rows):
            data = dict(zip(STAT_NAMES, row, strict=True))
            def ratio(name, denominator):
                return data[name] / max(1., denominator)
            support = ratio("supported", data["stand"])
            heading = ratio("standing_heading_ok", data["stand"])
            forward = ratio("forward_ok", data["forward"])
            backward = ratio("backward_ok", data["backward"])
            contacts = ratio("slow_contact", data["forward"] + data["backward"])
            failure_rate = ratio("flat_failures", data["flat_episodes"])
            speed = ratio("speed_tail_ok", data["speed_tail"])
            sufficient = (min(data["stand"], data["forward"], data["backward"]) >= self.cfg.min_samples
                          and data["flat_episodes"] >= 8)
            logged.update({f"Curriculum/{scope}/{k}": v for k, v in dict(
                support=support, heading_ok=heading, forward_ok=forward, backward_ok=backward,
                leg_contact=contacts, flat_failures=failure_rate, speed_tail_ok=speed,
                enough_samples=float(sufficient)).items()})
            enough &= sufficient
            ready &= (
                support >= self.cfg.min_standing_support
                and heading >= self.cfg.min_standing_heading_ok
                and min(forward, backward) >= self.cfg.min_slow_motion_success
                and contacts <= self.cfg.max_slow_leg_contact
                and failure_rate <= self.cfg.max_flat_failure_rate
            )
            speed_ready &= data["speed_tail"] >= self.cfg.min_samples and speed >= .75
        self.passing = self.passing + 1 if enough and ready else 0
        self.failing = self.failing + 1 if enough and not ready else 0
        if self.passing >= self.cfg.consecutive_windows:
            if cap > self.progress + 1.e-8:
                self.progress = min(cap, self.progress + self.cfg.max_progress_step)
            elif (self.cfg.enable_speed_curriculum and speed_ready and iteration >= self.cfg.iterations[1]
                  and self.speed_index < len(self._speed_caps) - 1):
                self.speed_index += 1
                self.passing = 0
        elif self.failing >= self.cfg.consecutive_windows:
            # A smaller change gives the policy time to recover without rewinding it.
            self.progress = max(0., self.progress - self.cfg.max_progress_step / 2.)
            self.failing = 0
        self.progress = max(self.progress, minimum)
        if self.progress >= 1.:
            self.full_since = self.full_since if self.full_since is not None else iteration
        else:
            self.full_since = None
        logged.update({
            "Curriculum/dr_progress": self.progress,
            "Curriculum/dr_permitted_progress": cap,
            "Curriculum/dr_required_progress": minimum,
            "Curriculum/plane_forward_cap": self.forward_cap,
            "Curriculum/dr_delay_20ms_probability": self.delay_probabilities[-1] * (1. - self.cfg.anchor_probability),
            "Curriculum/dr_full_range_updates": 0 if self.full_since is None else iteration - self.full_since,
        })
        return logged

    def state_dict(self):
        return {
            "version": 1, "config": asdict(self.cfg), "progress": self.progress, "speed_index": self.speed_index,
            "last_check": self.last_check, "passing": self.passing, "failing": self.failing,
            "full_since": self.full_since,
        }

    def load_state_dict(self, state):
        # Version 1 checkpoints from before the speed switch always allowed speed promotion.
        saved_config = {"enable_speed_curriculum": True, "latest_full_dr_iteration": None, **state["config"]}
        if state["version"] != 1 or saved_config != asdict(self.cfg):
            raise ValueError("Go1 standing curriculum configuration differs from the checkpoint.")
        progress = float(state["progress"])
        speed_index = int(state["speed_index"])
        if (not math.isfinite(progress) or not 0 <= progress <= 1 or not 0 <= speed_index < len(self._speed_caps)
                or (not self.cfg.enable_speed_curriculum and speed_index != 0)):
            raise ValueError("Invalid saved Go1 standing curriculum state.")
        self.progress, self.speed_index = progress, speed_index
        self.last_check, self.passing, self.failing = (int(state[key]) for key in ("last_check", "passing", "failing"))
        self.full_since = state["full_since"]
