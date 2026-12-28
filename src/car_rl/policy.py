"""Small batched MLP policy whose parameters are stored as flat vectors."""

import torch


class BatchedPolicy:
    def __init__(self, observation_size: int = 4, hidden_size: int = 32, action_size: int = 2):
        self.observation_size = observation_size
        self.hidden_size = hidden_size
        self.action_size = action_size
        self.parameter_count = (
            observation_size * hidden_size + hidden_size
            + hidden_size * hidden_size + hidden_size
            + hidden_size * action_size + action_size
        )

    def __call__(self, observations: torch.Tensor, flat_parameters: torch.Tensor) -> torch.Tensor:
        """Run one independent MLP per row of flat_parameters."""
        batch = flat_parameters.shape[0]
        i = 0

        def take(rows: int, cols: int):
            nonlocal i
            size = rows * cols
            value = flat_parameters[:, i:i + size].reshape(batch, rows, cols)
            i += size
            return value

        def bias(size: int):
            nonlocal i
            value = flat_parameters[:, i:i + size]
            i += size
            return value

        w1 = take(self.observation_size, self.hidden_size)
        b1 = bias(self.hidden_size)
        w2 = take(self.hidden_size, self.hidden_size)
        b2 = bias(self.hidden_size)
        w3 = take(self.hidden_size, self.action_size)
        b3 = bias(self.action_size)

        x = torch.bmm(observations.unsqueeze(1), w1).squeeze(1) + b1
        x = torch.tanh(x)
        x = torch.bmm(x.unsqueeze(1), w2).squeeze(1) + b2
        x = torch.tanh(x)
        x = torch.bmm(x.unsqueeze(1), w3).squeeze(1) + b3
        return torch.tanh(x)
