from dataclasses import dataclass


@dataclass
class TrackConfig:
    center_x: float = 400.0
    center_y: float = 400.0
    radius: float = 220.0
    half_width: float = 48.0


@dataclass
class SimConfig:
    max_steps: int = 900
    dt: float = 1.0
    max_speed: float = 5.5
    acceleration: float = 0.12
    drag: float = 0.025
    turn_rate: float = 0.055
    alive_reward: float = 0.02
    progress_scale: float = 1.0
    crash_penalty: float = 25.0
