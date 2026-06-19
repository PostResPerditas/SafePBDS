from gymnasium.envs.registration import register

register(
    id="RobotObjectPBDSEnv-v0",
    entry_point="safepbds.gymnasium_env.envs:RobotObjectPBDSEnv",
)
