# RL-Scheduler

CS 4701 project repository for a reinforcement-learning job-shop scheduling system.

## Current milestone: simulator, environment and baselines

- Job-shop instance representation with validation
- Benchmark parsing for OR-Library and Taillard files
- Synthetic, reproducible revenue / deadline / lateness-penalty values
- A dispatching simulator that runs machines in parallel and left-shifts operations into idle gaps
- A Gymnasium environment with action masking
- Classic dispatching-rule baselines (Random, SPT, EDD, MWKR, FIFO)

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/rl_scheduler/simulator/job_shop.py` | `Operation`, `Job`, `JobShopInstance` dataclasses and the `JobShopSimulator` |
| `src/rl_scheduler/data/benchmark_loader.py` | Benchmark parser, synthetic value generator, demo instance, directory loader |
| `src/rl_scheduler/envs/job_shop_env.py` | `JobShopEnv` Gymnasium wrapper |
| `src/rl_scheduler/baselines/dispatch_rules.py` | Priority dispatching rules and a `run_episode` helper |
| `data/benchmarks/` | A 3x3 demo instance in both OR-Library and Taillard format (optimal makespan 11) |
| `tests/` | Pytest suite (`conftest.py` holds a schedule-feasibility checker) |

## Quick start

1. Create and activate a virtual environment.
2. Install the package and dependencies:

   ```bash
   pip install -e ".[dev]"     # or: pip install -r requirements.txt
   ```

3. Run the tests:

   ```bash
   pytest
   ```

4. Compare the baselines on the bundled benchmarks:

   ```bash
   python -c "from rl_scheduler.baselines import DISPATCH_RULES, run_episode; from rl_scheduler.data.benchmark_loader import load_benchmark_instances; from rl_scheduler.envs.job_shop_env import JobShopEnv; [print(b['name'], name, run_episode(JobShopEnv(b['instance']), rule, seed=0)) for b in load_benchmark_instances() for name, rule in DISPATCH_RULES.items()]"
   ```

   If you installed with `requirements.txt` instead of `pip install -e .`, set `PYTHONPATH=src` first.

## How the simulator works

An **action** is a job id. The simulator schedules that job's next operation on its required machine at the earliest time when:

- the job is ready: it has been released and its previous operation has finished, and
- the machine is free for the whole operation.

With `insertion=True` (the default), "free" means any idle gap on the machine that is long enough. This is left-shift insertion, and it produces *active* schedules. With `insertion=False`, the operation always goes after the machine's last operation, which produces *semi-active* schedules. Both modes can reach the optimal schedule, but insertion makes simple rules much stronger (SPT finds the optimum, 11, on the demo instance).

An episode ends when every operation has been scheduled, so the number of steps equals the total number of operations. Picking a job that is already finished raises `ValueError`. Use the action mask to avoid this.

### Reward

| Event | Reward |
| --- | --- |
| A job's final operation is scheduled | `revenue - tardiness * lateness_penalty`, where `tardiness = max(0, completion - deadline)` |
| Any other step | `-step_penalty * processing_time` (default `step_penalty = 0.01`) |

The per-step rewards add up exactly to `simulator.total_reward`.

### Observation (`JobShopEnv.observation_space`)

| Key | Shape | Meaning |
| --- | --- | --- |
| `current_time` | `(1,)` | Makespan of the partial schedule |
| `machine_loads` | `(num_machines,)` | End time of the last operation on each machine |
| `job_progress` | `(num_jobs,)` | Fraction of each job's operations already scheduled, in [0, 1] |
| `remaining_work` | `(num_jobs,)` | Total processing time left for each job |
| `job_ready_times` | `(num_jobs,)` | Earliest time each job's next operation can start, ignoring machine availability |
| `deadline_slack` | `(num_jobs,)` | `deadline - (ready_time + remaining_work)`; negative means the job will be late |
| `next_machine` | `(num_jobs,)` | Machine of each job's next operation, `-1` if the job is done |
| `valid_action_mask` | `(num_jobs,)` | 1 for jobs that still have operations left |

The env also provides `action_masks()`, which is the hook sb3-contrib's `MaskablePPO` uses. `info` includes `action_mask`, `makespan` and `total_tardiness`, plus per-step details: `start_time`, `finish_time`, `machine_id` and `tardiness`. `render_mode="ansi"` returns a text Gantt chart with one line per machine.

## Benchmark formats

`parse_job_shop_text` (and `load_benchmark_instances`, which scans `data/benchmarks/`, `benchmarks/` and `datasets/` for `*.txt`, `*.dat` and `*.csv` files) accepts the following formats:

- **OR-Library** (`jobshop1.txt` style): description lines are skipped. The first all-numeric line is `num_jobs num_machines`, followed by one row per job of `machine processing_time` pairs, with machines numbered from 0. For multi-instance files, only the first instance is read.
- **Taillard**: a numeric header line, then a `Times` matrix and a `Machines` matrix, with machines numbered from 1.
- **Processing-time matrix**: `num_jobs num_machines`, then `n x m` times. Machine ids are inferred as `0..m-1`.
- **Triplets**: `num_jobs num_machines`, then `job machine time` rows.

For the last three numeric formats, the parser decides which one it has from the number of values after the header: exactly `2nm` means pairs, `nm` means a matrix, and `3nm` means triplets. Any other count raises an error. Files that fail to parse are skipped with a warning.

Revenue, deadlines and penalties are generated by `inject_synthetic_job_values`, which returns a copy of the instance:

- **revenue**: `workload * U(2, 4) + 20`
- **deadline**: `workload + U(0, deadline_tightness) * (LB - workload) + 1`, where `LB` is the instance's makespan lower bound
- **lateness penalty**: `U(1.5, 6)`

Each file's seed is the CRC32 of its file name, so the values are the same across runs and machines.

## Next milestone

- Richer state features and a policy network for deep RL (e.g. MaskablePPO or a graph-based policy)
- An exact solver comparison using OR-Tools CP-SAT
- Evaluation on full OR-Library and Taillard benchmark sets
