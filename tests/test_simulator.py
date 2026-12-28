import numpy as np

from car_rl.simulator import VectorCarEnv


def test_vector_environment_shapes_and_finite_values():
    env = VectorCarEnv(8)
    observations = env.reset()
    assert observations.shape == (8, env.observation_size)
    assert np.isfinite(observations).all()
    next_observations, rewards, done = env.step(np.zeros((8, 2), dtype=np.float32))
    assert next_observations.shape == (8, env.observation_size)
    assert rewards.shape == (8,)
    assert done.shape == (8,)
    assert np.isfinite(rewards).all()


def test_population_environment_runs_independently():
    env = VectorCarEnv(32)
    _, _, done = env.step(np.tile([0.0, 1.0], (32, 1)))
    assert done.shape == (32,)
