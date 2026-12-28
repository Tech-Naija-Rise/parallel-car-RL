"""Chunked, antithetic Evolution Strategies for large policy populations."""

from pathlib import Path
import torch

from .config import SimConfig, TrackConfig
from .policy import BatchedPolicy


class EvolutionTrainer:
    def __init__(
        self,
        population_size: int = 512,
        chunk_size: int = 256,
        episodes_steps: int = 900,
        sigma: float = 0.05,
        learning_rate: float = 0.02,
        device: str = "auto",
        seed: int = 7,
    ):
        if population_size < 2 or population_size % 2:
            raise ValueError("population_size must be an even number >= 2")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        self.population_size = population_size
        self.pairs = population_size // 2
        self.chunk_size = chunk_size
        self.episodes_steps = episodes_steps
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.sim_config = SimConfig(max_steps=episodes_steps)
        self.track = TrackConfig()
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto" else device
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available in this PyTorch installation.")
        self.policy = BatchedPolicy()
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        torch.manual_seed(seed)
        self.theta = torch.randn(self.policy.parameter_count, device=self.device) * 0.05
        self.generation = 0
        self.best_reward = -float("inf")
        self.best_parameters = self.theta.detach().clone()

    @torch.no_grad()
    def _evaluate(self, parameters: torch.Tensor) -> torch.Tensor:
        """Evaluate a batch entirely on the selected torch device."""
        count = parameters.shape[0]
        cfg, track = self.sim_config, self.track
        cx, cy, radius = track.center_x, track.center_y, track.radius

        x = torch.full((count,), cx, device=self.device)
        y = torch.full((count,), cy - radius, device=self.device)
        heading = torch.zeros(count, device=self.device)
        speed = torch.full((count,), 2.0, device=self.device)
        angle = torch.full((count,), -torch.pi / 2, device=self.device)
        alive = torch.ones(count, dtype=torch.bool, device=self.device)
        steps = torch.zeros(count, dtype=torch.int32, device=self.device)
        returns = torch.zeros(count, device=self.device)

        for _ in range(self.episodes_steps):
            dx, dy = x - cx, y - cy
            current_radius = torch.sqrt(dx.square() + dy.square()).clamp_min(1e-6)
            tangent = angle + torch.pi / 2
            heading_error = heading - tangent
            observations = torch.stack((
                torch.sin(heading_error),
                torch.cos(heading_error),
                ((current_radius - radius) / track.half_width).clamp(-2.0, 2.0),
                speed / cfg.max_speed,
            ), dim=1)
            actions = self.policy(observations, parameters)
            active = alive & (steps < self.episodes_steps)
            steer = actions[:, 0].clamp(-1.0, 1.0)
            throttle = ((actions[:, 1] + 1.0) * 0.5).clamp(0.0, 1.0)

            next_heading = heading + steer * cfg.turn_rate
            next_speed = (speed + throttle * cfg.acceleration - cfg.drag).clamp(0.5, cfg.max_speed)
            next_x = x + torch.cos(next_heading) * next_speed * cfg.dt
            next_y = y + torch.sin(next_heading) * next_speed * cfg.dt
            heading = torch.where(active, next_heading, heading)
            speed = torch.where(active, next_speed, speed)
            x = torch.where(active, next_x, x)
            y = torch.where(active, next_y, y)

            dx, dy = x - cx, y - cy
            new_radius = torch.sqrt(dx.square() + dy.square())
            new_angle = torch.atan2(dy, dx)
            delta = torch.remainder(new_angle - angle + torch.pi, 2 * torch.pi) - torch.pi
            forward_delta = delta.clamp_min(-0.03)
            crashed = active & ((new_radius - radius).abs() > track.half_width)
            reward = torch.where(
                active,
                cfg.alive_reward + forward_delta * radius * cfg.progress_scale,
                0.0,
            )
            reward = reward - crashed.float() * cfg.crash_penalty
            returns += reward
            alive = alive & ~crashed
            steps += active.to(torch.int32)
            angle = torch.where(active, new_angle, angle)
            if not alive.any():
                break
        return returns

    def train_generation(self):
        gradient = torch.zeros_like(self.theta)
        reward_chunks = []
        best_in_generation = -float("inf")
        best_candidate = None
        remaining = self.pairs

        while remaining:
            batch = min(self.chunk_size, remaining)
            noise = torch.randn((batch, self.theta.numel()), generator=self.generator, device=self.device)
            plus = self.theta.unsqueeze(0) + self.sigma * noise
            minus = self.theta.unsqueeze(0) - self.sigma * noise
            rewards = self._evaluate(torch.cat((plus, minus), dim=0))
            r_plus, r_minus = rewards[:batch], rewards[batch:]
            difference = r_plus - r_minus
            scale = torch.std(rewards).clamp_min(1e-6)
            gradient += torch.sum((difference / scale).unsqueeze(1) * noise, dim=0)
            reward_chunks.append(rewards)
            local_best = torch.argmax(rewards)
            if rewards[local_best].item() > best_in_generation:
                best_in_generation = rewards[local_best].item()
                candidates = torch.cat((plus, minus), dim=0)
                best_candidate = candidates[local_best].clone()
            remaining -= batch

        gradient /= (self.pairs * 2.0 * self.sigma)
        self.theta += self.learning_rate * gradient
        all_rewards = torch.cat(reward_chunks)
        if best_in_generation > self.best_reward:
            self.best_reward = best_in_generation
            self.best_parameters = best_candidate.detach().clone()
        self.generation += 1
        return {
            "generation": self.generation,
            "population": self.population_size,
            "mean_reward": all_rewards.mean().item(),
            "best_generation_reward": best_in_generation,
            "best_reward": self.best_reward,
            "device": str(self.device),
        }

    def save(self, directory: str = "checkpoints"):
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({
            "generation": self.generation,
            "parameters": self.theta.cpu(),
            "best_parameters": self.best_parameters.cpu(),
            "best_reward": self.best_reward,
            "population_size": self.population_size,
        }, path / "latest.pt")
        torch.save(self.best_parameters.cpu(), path / "best_policy.pt")
