"""Core job-shop scheduling simulator used by the RL environment."""

from __future__ import annotations

from dataclasses import dataclass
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

    def __post_init__(self) -> None:
        if self.num_machines <= 0:
            raise ValueError(f"num_machines must be positive, got {self.num_machines}.")
        if not self.jobs:
            raise ValueError("A job-shop instance needs at least one job.")
        # Job ids double as action indices and observation-array positions,
        # so they must be exactly 0..n-1 in list order.
        for index, job in enumerate(self.jobs):
            if job.job_id != index:
                raise ValueError(
                    f"Job ids must be 0..n-1 in order; position {index} has id {job.job_id}."
                )
            if not job.operations:
                raise ValueError(f"Job {job.job_id} has no operations.")
            for operation in job.operations:
                if not 0 <= operation.machine_id < self.num_machines:
                    raise ValueError(
                        f"Job {job.job_id} uses machine {operation.machine_id}, "
                        f"but the instance only has {self.num_machines} machines."
                    )
                if operation.processing_time < 0:
                    raise ValueError(
                        f"Job {job.job_id} has a negative processing time."
                    )

    @property
    def job_ids(self) -> List[int]:
        return [job.job_id for job in self.jobs]

    @property
    def num_jobs(self) -> int:
        return len(self.jobs)

    @property
    def max_operations(self) -> int:
        return max(len(job.operations) for job in self.jobs)

    def makespan_lower_bound(self) -> int:
        """Max of the busiest machine's total load and the longest job's workload."""
        machine_loads = [0] * self.num_machines
        for job in self.jobs:
            for operation in job.operations:
                machine_loads[operation.machine_id] += operation.processing_time
        longest_job = max(job.total_processing_time for job in self.jobs)
        return max(max(machine_loads), longest_job)


class JobShopSimulator:
    """Dispatching simulator for the job-shop problem.

    Each action picks a job that still has operations left; the simulator then
    schedules that job's next operation once the job is ready (released and its
    previous operation finished) and its machine is free. Operations on different
    machines run in parallel.

    With ``insertion=True`` (the default) the operation is left-shifted into the
    earliest idle gap on its machine that fits, which yields active schedules.
    With ``insertion=False`` it is always appended after the machine's last
    operation (semi-active schedules).

    Legacy reward (default): when a job's final operation is scheduled, the agent receives the job's
    revenue minus ``tardiness * lateness_penalty``. Every other step costs
    ``step_penalty * processing_time`` so that the per-step rewards sum exactly to
    ``total_reward``. Dense and sparse modes both sum to net revenue; dense
    uses decreases in a weighted-tardiness lower bound, sparse pays at termination.
    """

    def __init__(
        self,
        instance: JobShopInstance,
        step_penalty: float = 0.01,
        insertion: bool = True,
        reward_mode: str = "legacy",
    ):
        if reward_mode not in {"legacy", "dense", "sparse"}:
            raise ValueError("reward_mode must be legacy, dense, or sparse")
        self.reward_mode = reward_mode
        self.instance = instance
        self.step_penalty = step_penalty
        self.insertion = insertion
        self.reset()

    def reset(self) -> Dict[str, np.ndarray]:
        self.job_progress: Dict[int, int] = {job.job_id: 0 for job in self.instance.jobs}
        self.job_ready_times: Dict[int, int] = {
            job.job_id: job.release_time for job in self.instance.jobs
        }
        self.machine_end_times: Dict[int, int] = {
            machine_id: 0 for machine_id in range(self.instance.num_machines)
        }
        # Busy intervals per machine, sorted by start time.
        self.machine_intervals: Dict[int, List[Tuple[int, int]]] = {
            machine_id: [] for machine_id in range(self.instance.num_machines)
        }
        self.job_completion_times: Dict[int, int] = {}
        self.completed_jobs: set[int] = set()
        self.total_reward = 0.0
        self.history: List[Dict[str, int | float]] = []
        self.initial_tardiness_bound = self.weighted_tardiness_lower_bound()
        return self.observation()

    @property
    def total_weighted_tardiness(self) -> float:
        return sum(
            max(0, finish - self.instance.jobs[j].deadline)
            * self.instance.jobs[j].lateness_penalty
            for j, finish in self.job_completion_times.items()
        )

    @property
    def net_revenue(self) -> float:
        return sum(self.instance.jobs[j].revenue for j in self.completed_jobs) - self.total_weighted_tardiness

    def weighted_tardiness_lower_bound(self) -> float:
        """Ignore future machine contention; exact once all jobs are complete."""
        return sum(
            job.lateness_penalty * max(
                0, self.job_ready_times[job.job_id]
                + self.remaining_work(job.job_id) - job.deadline
            )
            for job in self.instance.jobs
        )

    @property
    def current_time(self) -> int:
        """The makespan of the partial schedule built so far."""
        return max(self.machine_end_times.values(), default=0)

    @property
    def done(self) -> bool:
        return len(self.completed_jobs) == self.instance.num_jobs

    @property
    def makespan(self) -> int:
        return self.current_time

    @property
    def total_tardiness(self) -> int:
        return sum(
            max(0, finish - self.instance.jobs[job_id].deadline)
            for job_id, finish in self.job_completion_times.items()
        )

    def available_actions(self) -> List[int]:
        return [
            job.job_id
            for job in self.instance.jobs
            if self.job_progress[job.job_id] < len(job.operations)
        ]

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(self.instance.num_jobs, dtype=np.int8)
        mask[self.available_actions()] = 1
        return mask

    def next_operation(self, job_id: int) -> Operation | None:
        job = self.instance.jobs[job_id]
        index = self.job_progress[job_id]
        return job.operations[index] if index < len(job.operations) else None

    def remaining_work(self, job_id: int) -> int:
        job = self.instance.jobs[job_id]
        return sum(op.processing_time for op in job.operations[self.job_progress[job_id] :])

    def earliest_start(self, job_id: int) -> int | None:
        """When the job's next operation would start if dispatched now."""
        operation = self.next_operation(job_id)
        if operation is None:
            return None
        ready = self.job_ready_times[job_id]
        if not self.insertion:
            return max(ready, self.machine_end_times[operation.machine_id])
        candidate = ready
        for busy_start, busy_end in self.machine_intervals[operation.machine_id]:
            if candidate + operation.processing_time <= busy_start:
                break
            candidate = max(candidate, busy_end)
        return candidate

    def observation(self) -> Dict[str, np.ndarray]:
        jobs = self.instance.jobs
        num_ops = np.asarray([len(job.operations) for job in jobs], dtype=np.float32)
        progress = np.asarray([self.job_progress[job.job_id] for job in jobs], dtype=np.float32)
        remaining = np.asarray(
            [self.remaining_work(job.job_id) for job in jobs], dtype=np.float32
        )
        ready = np.asarray([self.job_ready_times[job.job_id] for job in jobs], dtype=np.float32)
        deadlines = np.asarray([job.deadline for job in jobs], dtype=np.float32)
        next_machine = np.asarray(
            [
                op.machine_id if (op := self.next_operation(job.job_id)) is not None else -1
                for job in jobs
            ],
            dtype=np.int64,
        )

        return {
            "current_time": np.asarray([self.current_time], dtype=np.float32),
            "machine_loads": np.asarray(
                [self.machine_end_times[m] for m in range(self.instance.num_machines)],
                dtype=np.float32,
            ),
            "job_progress": progress / num_ops,
            "remaining_work": remaining,
            "job_ready_times": ready,
            "deadline_slack": deadlines - (ready + remaining),
            "next_machine": next_machine,
            "valid_action_mask": self.action_mask(),
        }

    def step(
        self, action: int
    ) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, float | int]]:
        if action not in self.available_actions():
            raise ValueError(
                f"Action {action} is not valid. Valid actions are: {self.available_actions()}"
            )

        job = self.instance.jobs[action]
        operation = job.operations[self.job_progress[action]]
        previous_bound = self.weighted_tardiness_lower_bound()

        start_time = self.earliest_start(action)
        finish_time = start_time + operation.processing_time
        intervals = self.machine_intervals[operation.machine_id]
        intervals.append((start_time, finish_time))
        intervals.sort()
        self.machine_end_times[operation.machine_id] = intervals[-1][1]
        self.job_ready_times[action] = finish_time
        self.job_progress[action] += 1

        tardiness = 0
        if self.job_progress[action] == len(job.operations):
            self.completed_jobs.add(action)
            self.job_completion_times[action] = finish_time
            tardiness = max(0, finish_time - job.deadline)
            reward = job.revenue - tardiness * job.lateness_penalty
        else:
            reward = -self.step_penalty * operation.processing_time
        if self.reward_mode == "sparse":
            reward = self.net_revenue if self.done else 0.0
        elif self.reward_mode == "dense":
            reward = previous_bound - self.weighted_tardiness_lower_bound()
            if self.done:
                # Correct for initially unavoidable lateness so dense and sparse
                # undiscounted returns both equal the actual net revenue.
                reward += sum(j.revenue for j in self.instance.jobs) - self.initial_tardiness_bound
        self.total_reward += reward

        info = {
            "job_id": action,
            "operation_index": self.job_progress[action] - 1,
            "machine_id": operation.machine_id,
            "start_time": start_time,
            "finish_time": finish_time,
            "tardiness": tardiness,
            "reward": reward,
            "total_reward": self.total_reward,
            "makespan": self.makespan,
        }
        self.history.append(info)

        return self.observation(), reward, self.done, info
