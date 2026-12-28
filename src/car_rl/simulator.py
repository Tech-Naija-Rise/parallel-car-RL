"""Vectorized circular-track simulator. Pygame is only used for rendering."""

import math
import numpy as np

from .config import SimConfig, TrackConfig


class VectorCarEnv:
    observation_size = 4

    def __init__(self, count: int, track: TrackConfig | None = None, config: SimConfig | None = None):
        self.count = count
        self.track = track or TrackConfig()
        self.config = config or SimConfig()
        self.reset()

    def reset(self):
        self.x = np.full(self.count, self.track.center_x, dtype=np.float32)
        self.y = np.full(self.count, self.track.center_y - self.track.radius, dtype=np.float32)
        self.heading = np.zeros(self.count, dtype=np.float32)
        self.speed = np.full(self.count, 2.0, dtype=np.float32)
        self.angle = np.full(self.count, -math.pi / 2, dtype=np.float32)
        self.alive = np.ones(self.count, dtype=bool)
        self.steps = np.zeros(self.count, dtype=np.int32)
        self.returns = np.zeros(self.count, dtype=np.float32)
        self.progress = np.zeros(self.count, dtype=np.float32)
        self.previous_angle = self.angle.copy()
        return self.observe()

    def observe(self):
        dx = self.x - self.track.center_x
        dy = self.y - self.track.center_y
        radius = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-6)
        tangent = self.angle + math.pi / 2
        heading_error = self.heading - tangent
        lateral = (radius - self.track.radius) / self.track.half_width
        speed = self.speed / self.config.max_speed
        return np.stack((
            np.sin(heading_error),
            np.cos(heading_error),
            np.clip(lateral, -2.0, 2.0),
            speed,
        ), axis=1).astype(np.float32)

    def step(self, actions):
        steer = np.clip(actions[:, 0], -1.0, 1.0)
        throttle = np.clip((actions[:, 1] + 1.0) * 0.5, 0.0, 1.0)
        active = self.alive

        self.heading[active] += steer[active] * self.config.turn_rate
        self.speed[active] += (throttle[active] * self.config.acceleration - self.config.drag)
        self.speed[active] = np.clip(self.speed[active], 0.5, self.config.max_speed)
        self.x[active] += np.cos(self.heading[active]) * self.speed[active] * self.config.dt
        self.y[active] += np.sin(self.heading[active]) * self.speed[active] * self.config.dt

        dx = self.x - self.track.center_x
        dy = self.y - self.track.center_y
        radius = np.sqrt(dx * dx + dy * dy)
        new_angle = np.arctan2(dy, dx)
        delta = (new_angle - self.previous_angle + math.pi) % (2 * math.pi) - math.pi
        forward_delta = np.maximum(delta, -0.03)
        self.progress[active] += forward_delta[active] * self.track.radius
        self.angle[active] = new_angle
        self.previous_angle = new_angle.copy()

        crashed = active & (np.abs(radius - self.track.radius) > self.track.half_width)
        self.alive[crashed] = False
        reward = np.zeros(self.count, dtype=np.float32)
        reward[active] = self.config.alive_reward + forward_delta[active] * self.track.radius * self.config.progress_scale
        reward[crashed] -= self.config.crash_penalty
        self.returns += reward
        self.steps[active] += 1
        done = (~self.alive) | (self.steps >= self.config.max_steps)
        return self.observe(), reward, done

    def render(self, surface, pygame, car_index: int = 0):
        cx, cy = int(self.track.center_x), int(self.track.center_y)
        outer = int(self.track.radius + self.track.half_width)
        inner = int(self.track.radius - self.track.half_width)
        pygame.draw.circle(surface, (70, 75, 82), (cx, cy), outer)
        pygame.draw.circle(surface, (35, 39, 45), (cx, cy), inner)
        pygame.draw.circle(surface, (180, 185, 190), (cx, cy), int(self.track.radius), 2)
        if self.alive[car_index]:
            x, y = int(self.x[car_index]), int(self.y[car_index])
            direction = self.heading[car_index]
            nose = (x + int(17 * math.cos(direction)), y + int(17 * math.sin(direction)))
            pygame.draw.circle(surface, (60, 210, 125), (x, y), 9)
            pygame.draw.line(surface, (245, 245, 245), (x, y), nose, 3)
