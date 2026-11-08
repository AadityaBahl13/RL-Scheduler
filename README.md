# RL-Scheduler

CS 4701 project repository for a reinforcement-learning job-shop scheduling system.

## Current milestone: Week 5 (benchmarks, revenue-optimal solver, instance generator)

- Job-shop instance representation with validation
- Benchmark parsing for OR-Library and Taillard files
- Synthetic, reproducible revenue / deadline / lateness-penalty values
- A dispatching simulator that runs machines in parallel and left-shifts operations into idle gaps
- A Gymnasium environment with action masking
- Classic dispatching-rule baselines (Random, SPT, EDD, MWKR, FIFO)
- Two exact CP-SAT models: minimum makespan and minimum total weighted tardiness (= maximum revenue)
- The full OR-Library (82) and Taillard (ta01-ta80) benchmark sets with published optima / bounds
- A Taillard-style random instance generator for training data (reproduces ta01 exactly)

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/rl_scheduler/simulator/job_shop.py` | `Operation`, `Job`, `JobShopInstance` dataclasses and the `JobShopSimulator` |
| `src/rl_scheduler/data/benchmark_loader.py` | Benchmark parser, synthetic value generator, demo instance, directory loader |
| `src/rl_scheduler/envs/job_shop_env.py` | `JobShopEnv` Gymnasium wrapper |
| `src/rl_scheduler/baselines/dispatch_rules.py` | Priority dispatching rules and a `run_episode` helper |
| `src/rl_scheduler/data/generator.py` | Taillard (1993) random instance generator and OR-Library writer |
| `src/rl_scheduler/solvers/cp_sat_solver.py` | CP-SAT models: `solve_min_makespan`, `solve_min_weighted_tardiness` |
| `src/rl_scheduler/solvers/evaluate.py` | Rules vs. both CP-SAT models: makespan and revenue gaps |
| `data/benchmarks/` | Default evaluation suite: 3x3 demo (two formats), 4x3, 5x3, ft06, la01-la05 |
| `data/or_library/`, `data/taillard/` | All 82 OR-Library instances and Taillard ta01-ta80, one file each |
| `data/best_known.json` | Published optimal makespans, or lower/upper bounds when the optimum is open |
| `scripts/fetch_benchmarks.py` | Re-downloads the benchmark sets and `best_known.json` |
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

5. Compare the rules with both CP-SAT models (about 2 minutes on the default suite):

   ```bash
   python -m rl_scheduler.solvers.evaluate --seeds 5 --time-limit 30
   python -m rl_scheduler.solvers.evaluate --data-dir data/or_library   # any directory works
   ```

6. Generate random training instances:

   ```bash
   python -m rl_scheduler.data.generator --jobs 6 --machines 6 --count 1000 --seed 0 --out data/generated/6x6
   ```

   Or generate them in memory, with synthetic values included: `generate_instances(1000, 6, 6, seed=0)`.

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

## Exact baselines and the revenue objective

All jobs are always completed, so total revenue is a constant and maximizing
`revenue - sum(lateness_penalty * tardiness)` is the same as minimizing total
weighted tardiness. `solve_min_weighted_tardiness` optimizes this directly.
CP-SAT needs integer weights, so penalties are scaled by 1000 and rounded; the
reported objective is recomputed with the original float penalties.

`results/solver_comparison.csv` reports for each method:

- `mean_gap_percent`: makespan gap to the CP-SAT makespan optimum (`best_known_makespan` is the published value);
- `revenue_gap_percent`: net-revenue gap to the best CP-SAT-WT schedule. `revenue_proved_optimal` is
  false when CP-SAT hit the time limit (la04 and la05 at 30s), so the reference is only the best schedule found.

On la01-la05 the makespan-optimal schedule earns 75-87% less net revenue than the
revenue-optimal one, so makespan optima do not tell us the best achievable revenue.

## Random instances

`generate_taillard_instance(n, m, time_seed, machine_seed)` implements Taillard's
generator: processing times are U[1, 99] and each job has a random machine order, both drawn from
his LCG. Taillard's published seeds reproduce the `ta` instances exactly. `generate_instance(n, m, seed)`
derives both LCG seeds from one integer and adds synthetic values. Instance `i` of `generate_instances`
uses `seed + i`, so splits with non-overlapping seed ranges never share an instance.

Files written by the CLI hold only routing and times. When they are loaded, the synthetic values are
regenerated from the file name, so they differ from the in-memory values for the same seed.

## Next milestone (Weeks 6-7)

- Replace the constant per-step penalty with a decision-dependent dense reward
  (change in a lower bound on weighted tardiness)
- Implement REINFORCE with action masking in PyTorch and train on generated instances
