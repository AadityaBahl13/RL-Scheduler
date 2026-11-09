"""Gymnasium environment for the RL job-shop scheduling simulator."""

from __future__ import annotations

from typing import Dict, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_scheduler.data.benchmark_loader import create_demo_instance
from rl_scheduler.simulator.job_shop import JobShopInstance, JobShopSimulator


class JobShopEnv(gym.Env):
    """Dispatching environment: each action picks the job whose next operation to schedule.

    Invalid actions (jobs that are already finished) raise ``ValueError``; use the
    ``valid_action_mask`` observation entry or :meth:`action_masks` to avoid them.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        instance: Optional[JobShopInstance] = None,
        step_penalty: float = 0.01,
        insertion: bool = True,
        render_mode: Optional[str] = None,
        reward_mode: str = "legacy",
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode!r}.")
        self.render_mode = render_mode
        self.instance = instance or create_demo_instance()
        self.simulator = JobShopSimulator(
            self.instance, step_penalty=step_penalty, insertion=insertion,
            reward_mode=reward_mode,
        )

        num_jobs = self.instance.num_jobs
        num_machines = self.instance.num_machines

        def times(shape, low=0.0):
            return spaces.Box(low=low, high=np.inf, shape=shape, dtype=np.float32)

        self.action_space = spaces.Discrete(num_jobs)
        self.observation_space = spaces.Dict(
            {
                "current_time": times((1,)),
                "machine_loads": times((num_machines,)),
                "job_progress": spaces.Box(0.0, 1.0, shape=(num_jobs,), dtype=np.float32),
                "remaining_work": times((num_jobs,)),
                "job_ready_times": times((num_jobs,)),
                "deadline_slack": times((num_jobs,), low=-np.inf),
                "next_machine": spaces.Box(
                    low=-1, high=num_machines - 1, shape=(num_jobs,), dtype=np.int64
                ),
                "valid_action_mask": spaces.MultiBinary(num_jobs),
            }
        )

    def _info(self) -> Dict:
        return {
            "instance_name": self.instance.name,
            "action_mask": self.simulator.action_mask(),
            "makespan": self.simulator.makespan,
            "total_tardiness": self.simulator.total_tardiness,
            "total_weighted_tardiness": self.simulator.total_weighted_tardiness,
            "net_revenue": self.simulator.net_revenue,
        }

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        observation = self.simulator.reset()
        return observation, self._info()

    def step(self, action):
        observation, reward, terminated, step_info = self.simulator.step(int(action))
        info = {**self._info(), **step_info}
        return observation, float(reward), terminated, False, info

    def action_masks(self) -> np.ndarray:
        """Boolean mask of valid actions (the hook used by sb3-contrib's MaskablePPO)."""
        return self.simulator.action_mask().astype(bool)

    def render(self):
        if self.render_mode != "ansi":
            return None
        lines = [
            f"{self.instance.name}  t={self.simulator.current_time}  "
            f"reward={self.simulator.total_reward:.2f}"
        ]
        for machine_id in range(self.instance.num_machines):
            entries = sorted(
                (e for e in self.simulator.history if e["machine_id"] == machine_id),
                key=lambda e: e["start_time"],
            )
            ops = [f"J{e['job_id']}[{e['start_time']}-{e['finish_time']})" for e in entries]
            lines.append(f"M{machine_id}: " + " ".join(ops))
        return "\n".join(lines)
