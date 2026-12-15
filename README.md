# RL-Scheduler

CS 4701 project repository for a reinforcement-learning job-shop scheduling system.

Team members, their contributions and our disclosure of AI tool use are in [AUTHORS.md](AUTHORS.md).

## Current features

- Job-shop instance representation with validation
- Benchmark parsing for OR-Library and Taillard files
- Synthetic, reproducible revenue / deadline / lateness-penalty values
- A dispatching simulator that runs machines in parallel and left-shifts operations into idle gaps
- A Gymnasium environment with action masking
- Classic dispatching-rule baselines (Random, SPT, EDD, MWKR, FIFO), plus two penalty-aware delay rules
- Two exact CP-SAT models: minimum makespan and minimum total weighted tardiness (= maximum revenue)
- The full OR-Library (82) and Taillard (ta01-ta80) benchmark sets with published optima / bounds
- A Taillard-style random instance generator for training data (reproduces ta01 exactly)
- Masked REINFORCE with dense/sparse rewards, validation checkpoints, and learning diagnostics
- A reproducible multi-seed study with untouched test instances, CP-SAT comparisons, and CSV summaries
- Maskable PPO (sb3-contrib), masked A2C, masked Double DQN and cross-entropy-method (CEM) comparisons
- A cross-size generalization study (3x3/6x6 training, up to 20x15 testing) and CEM feature ablations
- Plotting script that regenerates the report figures from the saved CSVs

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/rl_scheduler/simulator/job_shop.py` | `Operation`, `Job`, `JobShopInstance` dataclasses and the `JobShopSimulator` |
| `src/rl_scheduler/data/benchmark_loader.py` | Benchmark parser, synthetic value generator, demo instance, directory loader |
| `src/rl_scheduler/envs/job_shop_env.py` | `JobShopEnv` Gymnasium wrapper |
| `src/rl_scheduler/envs/check_env.py` | Runs Gymnasium's `check_env` on the default environment |
| `src/rl_scheduler/baselines/dispatch_rules.py` | Priority dispatching rules (`DISPATCH_RULES`, `DELAY_RULES`) and a `run_episode` helper |
| `src/rl_scheduler/baselines/evaluate.py` | Runs every dispatching rule on the benchmarks and writes `results/baseline_results.csv` |
| `src/rl_scheduler/data/generator.py` | Taillard (1993) random instance generator and OR-Library writer |
| `src/rl_scheduler/solvers/cp_sat_solver.py` | CP-SAT models: `solve_min_makespan`, `solve_min_weighted_tardiness` |
| `src/rl_scheduler/agents/reinforce.py` | Shared job-scoring policy, REINFORCE training, checkpointing |
| `src/rl_scheduler/agents/experiments.py` | Multi-seed training, held-out evaluation, and CSV comparisons |
| `src/rl_scheduler/agents/maskable_ppo.py` | Optional Maskable PPO training and dispatch-rule comparison |
| `src/rl_scheduler/agents/learning_suite.py` | Masked A2C, masked Double DQN, cross-entropy policy search, and CEM feature ablations |
| `src/rl_scheduler/agents/generalization.py` | Cross-size transfer study for frozen REINFORCE policies |
| `src/rl_scheduler/solvers/evaluate.py` | Rules vs. both CP-SAT models: makespan and revenue gaps |
| `data/benchmarks/` | Default evaluation suite: 3x3 demo (two formats), 4x3, 5x3, ft06, la01-la05 |
| `data/or_library/`, `data/taillard/` | All 82 OR-Library instances and Taillard ta01-ta80, one file each |
| `data/best_known.json` | Published optimal makespans, or lower/upper bounds when the optimum is open |
| `scripts/fetch_benchmarks.py` | Re-downloads the benchmark sets and `best_known.json` |
| `scripts/plot_results.py` | Regenerates the four figures in `results/` from the saved CSVs |
| `results/` | Saved experiment results, figures and small checkpoints (see [Saved results](#saved-results)) |
| `tests/` | Pytest suite (`conftest.py` holds a schedule-feasibility checker) |
| `AUTHORS.md` | Team contributions and AI-use disclosure |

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
   `requirements.txt` holds only the core dependencies; the training extras (`[rl]`, `[ppo]`, `[plots]`)
   are listed in `pyproject.toml` and in the sections below.

   To save the rule results over several seeds, and to check the environment against Gymnasium's API:

   ```bash
   python -m rl_scheduler.baselines.evaluate --seeds 5   # writes results/baseline_results.csv
   python -m rl_scheduler.envs.check_env
   ```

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

## REINFORCE training and evaluation

Install the optional training dependency:

```bash
pip install -e ".[dev,rl]"
```

The agent uses a shared PyTorch MLP to score jobs, masks finished jobs, and trains
with REINFORCE: undiscounted reward-to-go, a baseline from other episodes in the
batch, entropy regularization, and gradient clipping. Features include remaining
work, deadline slack, the next operation's processing time, earliest feasible
start, and lateness penalty. Training returns are scaled by each instance's total
revenue; evaluation reports raw revenue, weighted tardiness, and makespan.

Run a small end-to-end check:

```bash
python -m rl_scheduler.agents.experiments --sizes 3 --seeds 0 1 \
  --updates 2 --batch-size 2 --validation-count 2 --test-count 2 \
  --solver-seconds 1 --out /tmp/rl-scheduler-check
```

For the full comparison, omit the small-run options:

```bash
python -m rl_scheduler.agents.experiments --out /tmp/rl-scheduler-comparison
```

Use a new output directory for each run. The runner allows other evaluation
files in that directory but refuses to overwrite existing REINFORCE results.
An explicit `--benchmark-dir` must contain usable benchmark files.

The comparison saves only two CSVs:

| File | Contents |
| --- | --- |
| `reinforce_results.csv` | One row per instance, method, and seed: raw metrics, solver references and statuses, selected training update, and run settings |
| `reinforce_comparison.csv` | Means and standard deviations across runs, grouped by test suite and method |

The default output directory is `results/`, alongside the existing
`baseline_results.csv` and `solver_comparison.csv` (all saved results are listed in
[Saved results](#saved-results)). Intermediate training files are temporary and cleaned up
after policy selection; comparison runs do not leave checkpoint folders,
duplicate CSVs, generated reports, or plots.

The included full comparison used both dense and sparse rewards, policy seeds
0, 1, and 2, and 3x3 and 6x6 generated instances. Each of the 12 runs trained for
200 updates of 16 episodes (38,400 episodes total). All runs of a given size
shared the same training instances for a controlled reward comparison.

- Training instance seeds: 0–3199.
- Validation: 30 instances per size, seeds 1000000–1000029.
- Test: 20 instances per size, seeds 2000000–2000019, plus the small benchmarks,
  ft06, and a preliminary 6x6-to-10x5 transfer check on la01–la05.
- The best checkpoint is selected by validation revenue every 25 updates,
  including initialization and the final update. Test data never selects it.
- All five heuristics use the same test instances. Random uses three seeds.
- CP-SAT uses one worker and five seconds per instance/objective. A reference
  without an optimality proof is an incumbent, not an optimum. Revenue penalties
  are rounded at scale 1000 for solving, then metrics use the original weights.

The raw CSV retains solver statuses so gaps can be interpreted correctly.
Negative gaps mean a policy beat the reference incumbent. Revenue percentage
gaps use the absolute reference revenue; undefined percentages are blank.
Summary standard deviations describe variation across run means, not confidence
intervals. Initial-policy rows let you check whether training improved revenue.

For the recorded generated tests, mean dense/sparse revenue was 1088.95/1113.28
on 3x3 and 3187.52/3176.23 on 6x6, compared with FIFO's 1069.19 and 2873.71.
These are preliminary results from three seeds: revenue improved on average,
but makespan often worsened, and neither reward mode consistently dominated.

### Optional Maskable PPO comparison

Install PPO support and compare masked PPO against the dispatch rules on held-out
generated instances and benchmarks with the same job count. PPO’s fixed action head
prevents direct evaluation on instances with a different number of jobs; the saved
REINFORCE results still cover the larger la01–la05 transfer suite:

```bash
pip install -e ".[ppo]"
python -m rl_scheduler.agents.maskable_ppo --out /tmp/ppo-comparison
```

The run saves per-instance `ppo_results.csv`, grouped `ppo_comparison.csv`, and
one checkpoint per training size and seed. If `results/reinforce_results.csv` is
present, its REINFORCE rows are included for the same test instances, alongside
the dispatch rules. Generated test instances use the same seed range as the
REINFORCE study.

### More learning protocols

The comparison suite adds three distinct methods: episodic masked actor-critic
(A2C), masked Double DQN with replay and a target network, and cross-entropy
policy search (CEM). Install the existing PyTorch extra and run them on the same
held-out instances as REINFORCE and PPO:

```bash
pip install -e ".[rl]"
python -m rl_scheduler.agents.learning_suite --out results/learning_suite
```

Use `--algorithms a2c dqn cem`, `--episodes`, and `--seeds` to set the study
budget. By default, policies trained on 3x3 and 6x6 generated instances are tested
on generated 3x3, 6x6, 10x5, and 10x10 cases, plus the matching ft06 and la01-la05
benchmarks. The summary keeps each training size separate so transfer results are
visible. It saves per-instance `learning_results.csv`, grouped
`learning_comparison.csv`, and one checkpoint per method, size, and seed. Saved
REINFORCE/PPO rows are included when available.

### Week 9–10 preliminary generalization results

Each policy trained at 3x3 or 6x6 was evaluated on 20 generated instances at each
generated size and on the five 10x5 la01–la05 benchmarks. The table shows mean net
revenue across three policy seeds; `learning_comparison.csv` also contains makespan,
weighted tardiness, and seed variation.

| Test suite | Train size | A2C | Double DQN | CEM | FIFO |
| --- | ---: | ---: | ---: | ---: | ---: |
| Generated 10x5 | 3x3 | 2,364 | -674 | 2,287 | 1,132 |
| Generated 10x5 | 6x6 | 2,108 | 127 | 2,078 | 1,132 |
| Generated 10x10 | 3x3 | 7,328 | 2,480 | 7,503 | 6,560 |
| Generated 10x10 | 6x6 | 6,919 | 4,907 | 7,511 | 6,560 |
| la01–la05 | 3x3 | 2,298 | -945 | 2,178 | 864 |
| la01–la05 | 6x6 | 2,031 | 151 | 2,112 | 864 |

These are preliminary means from three seeds. A2C and CEM transferred to the larger
instances with positive net revenue, while DQN varied considerably by test size.
PPO has a fixed action head and was not evaluated on the 10-job suites.

### Reward modes

`JobShopEnv(..., reward_mode="legacy")` preserves the previous reward by default.
Training explicitly selects one of the following modes; neither uses the legacy
processing-time penalty:

- `sparse`: zero until the final decision, then the schedule's net revenue.
- `dense`: `L_before - L_after`, where
  `L = sum(penalty * max(0, ready + remaining_work - deadline))`.
  The final decision also receives total revenue minus `L_initial`.

This lower bound ignores future contention and equals weighted tardiness at
termination. The terminal correction handles initially unavoidable lateness.
Both undiscounted returns therefore equal net revenue. Tests independently
check this across different dispatch orders and release times.

To keep a trained policy or inspect detailed training diagnostics, run the
standalone trainer explicitly:

```bash
python -m rl_scheduler.agents.reinforce --out /tmp/rl-scheduler-training
```

That command keeps the final and validation-selected checkpoints plus training
and validation logs in the requested directory. Reload a checkpoint with
`load_policy(path)` from `rl_scheduler.agents.experiments`; use
`evaluate(policy, instances)` to compare it with the heuristics.

### Experiment coverage and figures

The planned experiment types are now covered: generated training data, dense versus
sparse REINFORCE, Maskable PPO, all five dispatch rules, CP-SAT for makespan and
weighted tardiness, multiple training seeds, and small-to-large transfer on
both generated and public benchmarks. A2C, Double DQN, and CEM provide additional
comparisons. These are representative benchmark samples, not exhaustive runs of
the entire downloaded collections.

The transfer study trains REINFORCE on 3x3 and 6x6 shops, with both reward modes
and seeds 0, 1, and 2. Each run uses 200 updates of 16 episodes. Checkpoints are
selected using 30 fixed validation instances; all test sizes use that same frozen
checkpoint without fine-tuning. Training seeds start at 0, validation at 1,000,000,
and the fresh generated tests at 3,000,000. Each model is tested on 20 shops at
each of 3x3, 6x6, 10x5, and 10x10, plus ft06, la01–la05, ta01–ta05 (15x15),
and ta11–ta15 (20x15). CP-SAT gets two seconds per instance per objective.
Published best-known values apply only to makespan; the synthetic revenue
objective has its own solver reference and proof status.

Only two additional data files are retained: `generalization_results.csv` holds
per-instance transfer measurements, references, and run settings;
`training_progress.csv` holds validation curves. Checkpoints and intermediate
training files are temporary. To repeat the experiment, choose a new output
location (existing results are protected from overwriting):

```bash
python -m rl_scheduler.agents.generalization --out /tmp/scheduler-transfer
```

Generate the four figures from the saved CSVs without rerunning training:

```bash
pip install -e ".[plots]"
python scripts/plot_results.py
```

- `results/reward_learning.png`: learning speed and seed variation for dense and
  sparse rewards, measured on validation instances.
- `results/method_comparison.png`: all methods on identical same-size test sets.
  Training budgets differ, so this is not an equal-compute comparison.
- `results/size_generalization.png`: frozen-policy transfer versus the best
  heuristic for each instance, normalized by total job value. This retrospective
  heuristic reference is stronger than choosing one rule for the whole suite.
- `results/revenue_makespan.png`: published makespan gaps alongside revenue,
  showing that the objectives need not favor the same schedules.

Error bars and shading describe variation across three seeds, not confidence
intervals. Time-limited solver incumbents are not called optima unless proved;
weighted-tardiness proofs use the solver's rounded penalty weights. Published
benchmarks use synthetic economic attributes, and favorable results on these
samples do not establish generalization to arbitrary real production shops.

### Penalty-aware baselines and CEM ablations

Run the focused study from the repository root with the RL extra installed:

```sh
python -m rl_scheduler.agents.learning_suite --algorithms cem cem_no_penalty cem_no_slack cem_no_processing \
  --sizes 3 --eval-sizes 3x3 --out results/cem_ablation_3x3
```

These are the settings behind the saved `results/cem_ablation_3x3/`: 3x3 training,
tested on generated 3x3 instances and the small benchmarks. Omit `--sizes` and
`--eval-sizes` to run the ablation on every default training and test size, and
use a new `--out` directory so the saved results are not replaced.

The learning suite includes two matched dispatch rules, `delay` and `weighted_delay` (`DELAY_RULES` in
`dispatch_rules.py`; they are not part of `DISPATCH_RULES`, so the other studies do not run them). Both estimate the extra tardiness caused by a common hypothetical delay (the mean next-operation duration among eligible jobs). Projected completion is earliest feasible start plus remaining work. The weighted rule multiplies the increase by the job’s lateness penalty. Both break ties by shortest next operation, then job ID.

Each CEM variant retrains with identical seeds, rollouts and held-out instances. Excluded feature coefficients are fixed at zero throughout search and evaluation. The penalty variant removes the normalized penalty, the slack variant removes deadline slack, and the processing variant removes next-operation duration, remaining work and slack (which incorporates remaining work). The processing result therefore measures a group effect. Timing and machine-state features can still correlate with workload.

In `cem_revenue_differences.csv`, each value is full CEM net revenue minus the named comparator on the same instance. Positive values favor full CEM. Group by test suite and training size before averaging. The makespan feature is constant across jobs at each decision and the validity feature is constant across eligible jobs, so neither can change a linear policy’s choice.

## Saved results

Everything in `results/` was produced by the commands above and can be regenerated with them.

| Path | Produced by | Contents |
| --- | --- | --- |
| `baseline_results.csv` | `rl_scheduler.baselines.evaluate` | Dispatching rules on the bundled benchmarks, per seed |
| `solver_comparison.csv` | `rl_scheduler.solvers.evaluate` | Rules vs. both CP-SAT models: makespan and revenue gaps |
| `reinforce_results.csv`, `reinforce_comparison.csv` | `rl_scheduler.agents.experiments` | REINFORCE (dense and sparse) vs. rules and CP-SAT |
| `ppo/` | `rl_scheduler.agents.maskable_ppo` | Maskable PPO results and one checkpoint per size and seed |
| `learning_suite/` | `rl_scheduler.agents.learning_suite` | A2C, Double DQN and CEM results and checkpoints |
| `cem_ablation_3x3/` | `rl_scheduler.agents.learning_suite` (ablation) | CEM feature ablations, delay rules and paired revenue differences |
| `generalization_results.csv`, `training_progress.csv` | `rl_scheduler.agents.generalization` | Cross-size transfer results and validation curves |
| `*.png` | `scripts/plot_results.py` | The four report figures |
