from gymnasium.utils.env_checker import check_env

from rl_scheduler.envs.job_shop_env import JobShopEnv

env = JobShopEnv()
check_env(env)
print("Environment check passed.")
