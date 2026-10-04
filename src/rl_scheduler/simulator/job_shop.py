"""Core job-shop scheduling simulator used by the RL environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class Operation:
    machine_id: int
    processing_time: int
    order: int


@dataclass
class Job:
    job_id: int
    operations: List[Operation]
    revenue: float = 0.0
    deadline: int = 0
    lateness_penalty: float = 0.0
    release_time: int = 0

    @property
    def total_processing_time(self) -> int:
        return sum(operation.processing_time for operation in self.operations)


@dataclass
class JobShopInstance:
    name: str
    jobs: List[Job]
    num_machines: int

    @property
    def job_ids(self) -> List[int]:
        return [job.job_id for job in self.jobs]


class JobShopSimulator:
    """A lightweight simulator that exposes valid actions and state transitions.

    For the initial milestone, the environment is intentionally compact: each
    dispatch action chooses one ready job whose next operation is scheduled on its
    destination machine. The simulator advances time based on the selected job's
    processing time and computes a revenue-based reward from the job's deadline.
    """

    def __init__(self, instance: JobShopInstance):
        self.instance = instance
        self.current_time = 0
        self.job_progress: Dict[int, int] = {job.job_id: 0 for job in instance.jobs}
        self.machine_end_times: Dict[int, int] = {
            machine_id: 0 for machine_id in range(instance.num_machines)
        }
        self.completed_jobs: set[int] = set()
        self.total_reward = 0.0
        self.history: List[Dict[str, int | float | str]] = []

    def reset(self) -> Dict[str, np.ndarray | float | bool]:
        self.current_time = 0
        self.job_progress = {job.job_id: 0 for job in self.instance.jobs}
        self.machine_end_times = {
            machine_id: 0 for machine_id in range(self.instance.num_machines)
        }
        self.completed_jobs = set()
        self.total_reward = 0.0
        self.history = []
        return self.observation()

    def available_actions(self) -> List[int]:
        actions: List[int] = []
        for job in self.instance.jobs:
            job_id = job.job_id
            if job_id in self.completed_jobs:
                continue
            next_step_index = self.job_progress.get(job_id, 0)
            if next_step_index < len(job.operations):
                actions.append(job_id)
        return actions

    def observation(self) -> Dict[str, np.ndarray | float | bool]:
        ready_mask = np.zeros(len(self.instance.jobs), dtype=np.int8)
        for job_id in self.available_actions():
            ready_mask[job_id] = 1

        machine_loads = np.asarray(
            [
                self.machine_end_times.get(machine_id, 0)
                for machine_id in range(self.instance.num_machines)
            ],
            dtype=np.float32,
        )
        job_progress = np.asarray(
            [self.job_progress.get(job.job_id, 0) for job in self.instance.jobs],
            dtype=np.float32,
        )
        remaining_work = np.asarray(
            [
                sum(
                    op.processing_time
                    for op in job.operations[self.job_progress.get(job.job_id, 0) :]
                )
                for job in self.instance.jobs
            ],
            dtype=np.float32,
        )

        return {
            "current_time": float(self.current_time),
            "machine_loads": machine_loads,
            "job_progress": job_progress,
            "remaining_work": remaining_work,
            "valid_action_mask": ready_mask,
            "done": len(self.completed_jobs) == len(self.instance.jobs),
        }

    def step(
        self, action: int
    ) -> Tuple[
        Dict[str, np.ndarray | float | bool], float, bool, Dict[str, float | int | str]
    ]:
        valid_actions = self.available_actions()
        if action not in valid_actions:
            raise ValueError(
                f"Action {action} is not valid. Valid actions are: {valid_actions}"
            )

        job = next(job for job in self.instance.jobs if job.job_id == action)
        next_operation_index = self.job_progress.get(action, 0)
        operation = job.operations[next_operation_index]

        start_time = max(
            self.current_time, self.machine_end_times.get(operation.machine_id, 0)
        )
        finish_time = start_time + operation.processing_time
        self.machine_end_times[operation.machine_id] = finish_time
        self.current_time = finish_time
        self.job_progress[action] += 1

        if self.job_progress[action] >= len(job.operations):
            self.completed_jobs.add(action)

        completed_reward = 0.0
        if action in self.completed_jobs:
            lateness = max(0, finish_time - job.deadline)
            completed_reward = job.revenue - (lateness * job.lateness_penalty)
            self.total_reward += completed_reward
        else:
            self.total_reward += -0.01 * operation.processing_time

        info = {
            "job_id": action,
            "machine_id": operation.machine_id,
            "start_time": start_time,
            "finish_time": finish_time,
            "reward": completed_reward,
            "total_reward": self.total_reward,
        }
        self.history.append(info)

        done = len(self.completed_jobs) == len(self.instance.jobs)
        return self.observation(), completed_reward, done, info
