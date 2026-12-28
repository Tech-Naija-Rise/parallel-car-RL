import torch

from car_rl.policy import BatchedPolicy


def test_policy_runs_a_batch_of_independent_parameter_vectors():
    policy = BatchedPolicy()
    parameters = torch.randn(6, policy.parameter_count)
    observations = torch.randn(6, policy.observation_size)
    actions = policy(observations, parameters)
    assert actions.shape == (6, policy.action_size)
    assert torch.isfinite(actions).all()
