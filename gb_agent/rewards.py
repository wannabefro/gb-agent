from typing import Callable
import numpy as np


class UniversalExplorationReward:
    """
    Game-agnostic reward for any GBA ROM (no RAM map required):
    - Rewards visiting novel downscaled screen states (10x15 quantized hash)
    - Small bonus for screen motion (discourages getting stuck on static menus/walls)
    """

    def __init__(self, novelty_scale: float = 0.1, motion_scale: float = 0.005):
        self.novelty_scale = novelty_scale
        self.motion_scale = motion_scale
        self.visited: set[bytes] = set()
        self.prev_small: np.ndarray | None = None

    def reset(self) -> None:
        self.visited.clear()
        self.prev_small = None

    def __call__(self, frame_80x120: np.ndarray) -> float:
        # Downscale 80x120x3 -> 10x15 grayscale quantized to 8 levels
        gray = frame_80x120.mean(axis=2)
        small = gray.reshape(10, 8, 15, 8).mean(axis=(1, 3))
        quant = (small // 32).astype(np.uint8)
        key = quant.tobytes()

        reward = 0.0
        if key not in self.visited:
            self.visited.add(key)
            reward += self.novelty_scale

        if self.prev_small is not None:
            diff = float(np.abs(small - self.prev_small).mean()) / 255.0
            # Clip motion bonus so flashing title screens don't dominate
            reward += min(diff, 0.2) * self.motion_scale
        self.prev_small = small
        return reward


# Registry for optional game-specific RAM reward hooks keyed by ROM stem
REWARD_HOOKS: dict[str, Callable[[], object]] = {}
