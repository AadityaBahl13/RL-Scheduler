"""Gymnasium environment for the RL job-shop scheduling simulator."""

from __future__ import annotations

from typing import Dict, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from rl_scheduler.data.benchmark_loader import create_demo_instance
from rl_scheduler.simulator.job_shop import JobShopInstance, JobShopSimulator


class JobShopEnv(gym.Env):
    """A simple environment interface for dispatching jobs on machines."""

    metadata = {"render_modes": []}

    def __init__(self, instance: Optional[JobShopInstance] = None):
        self.instance = instance or create_demo_instance()
        self.simulator = JobShopSimulator(self.instance)

        self.action_space = spaces.Discrete(len(self.instance.jobs))
        self.observation_space = spaces.Dict(
            {
                "current_time": spaces.Box(
                    low=0.0, high=np.inf, shape=(), dtype=np.float32
                ),
                "machine_loads": spaces.Box(
                    low=0.0,
                    high=np.inf,
                    shape=(self.instance.num_machines,),
                    dtype=np.float32,
                ),
                "job_progress": spaces.Box(
                    low=0.0,
                    high=np.inf,
                    shape=(len(self.instance.jobs),),
                    dtype=np.float32,
                ),
                "remaining_work": spaces.Box(
                    low=0.0,
                    high=np.inf,
                    shape=(len(self.instance.jobs),),
                    dtype=np.float32,
                ),
                "valid_action_mask": spaces.MultiBinary(len(self.instance.jobs)),
            }
        )

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        observation = self.simulator.reset()
        return observation, {"instance_name": self.instance.name}

    def step(self, action):
        action = int(action)
        valid_actions = self.simulator.available_actions()
        if action not in valid_actions:
            raise ValueError(
                f"Action {action} is not valid. Valid actions are: {valid_actions}"
            )

        observation, reward, done, info = self.simulator.step(action)
        return observation, float(reward), bool(done), False, info

    def render(self):
        return self.simulator.observation()
