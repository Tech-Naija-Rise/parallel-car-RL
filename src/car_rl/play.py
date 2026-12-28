"""Watch the current best checkpoint drive around the track."""

import argparse
import math
from pathlib import Path

import pygame
import torch

from .config import TrackConfig
from .policy import BatchedPolicy
from .simulator import VectorCarEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best_policy.pt")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint}. Train a policy first.")

    pygame.init()
    screen = pygame.display.set_mode((800, 800))
    pygame.display.set_caption("Parallel Car RL - best policy")
    clock = pygame.time.Clock()
    env = VectorCarEnv(1, TrackConfig())
    policy = BatchedPolicy()
    parameters = torch.load(checkpoint, map_location="cpu", weights_only=True).reshape(1, -1)
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        obs = torch.as_tensor(env.observe())
        with torch.no_grad():
            action = policy(obs, parameters).numpy()
        _, _, done = env.step(action)
        if done[0]:
            env.reset()
        screen.fill((22, 25, 30))
        env.render(screen, pygame)
        pygame.display.flip()
        clock.tick(60)
    pygame.quit()


if __name__ == "__main__":
    main()
