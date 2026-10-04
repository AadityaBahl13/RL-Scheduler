# RL-Scheduler

CS 4701 project repository for a reinforcement-learning job-shop scheduling system.

## Step 1: Job-shop simulator scaffold

This milestone sets up the initial simulator and environment for the project described in the proposal:

- job-shop scheduling instance representation
- synthetic revenue, deadline, and lateness-penalty values
- state transitions for dispatched jobs
- valid-action masking for the RL policy
- a Gymnasium environment wrapper for later RL training

## Repository layout

- `src/rl_scheduler/simulator/job_shop.py` — core scheduling instance and simulator logic
- `src/rl_scheduler/data/benchmark_loader.py` — demo benchmark and instance loader stub
- `src/rl_scheduler/envs/job_shop_env.py` — Gymnasium environment wrapper
- `tests/test_job_shop_env.py` — smoke tests for reset/step logic

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the tests:

   ```bash
   pytest
   ```

4. Optional quick smoke check:

   ```bash
   python -c "from rl_scheduler.data.benchmark_loader import create_demo_instance; from rl_scheduler.envs.job_shop_env import JobShopEnv; env = JobShopEnv(create_demo_instance()); obs, _ = env.reset(); print(obs['valid_action_mask']); print(env.step(int(obs['valid_action_mask'].argmax()))[0]['current_time'])"
   ```

## Assumptions for this phase

- The project is using Python with Gymnasium as the RL environment interface.
- The first milestone focuses on a compact simulator and state representation instead of a full OR-Library/Taillard parser.
- The benchmark loader is intentionally structured so we can connect real scheduling instances in the next stage without changing the environment API.

## Next milestone

The next step will add:

- parsing for OR-Library and Taillard benchmark files
- richer job state features for deep RL
- baseline policies such as SPT and EDD
- an exact solver comparison using OR-Tools
