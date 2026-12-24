from collections import deque
import multiprocessing as mp
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from gb_agent.config import AgentConfig, NUM_BUTTONS
from gb_agent.emulator import GBAEmulator, downsample_frame
from gb_agent.rewards import REWARD_HOOKS, UniversalExplorationReward


class GBAEnv(gym.Env):
    """Gymnasium environment wrapping a single GBA ROM + optional start state."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        rom_path: str | Path,
        state_path: str | Path | None = None,
        cfg: AgentConfig | None = None,
        max_steps: int = 1800,
    ):
        super().__init__()
        self.cfg = cfg or AgentConfig()
        self.rom_path = Path(rom_path)
        self.state_path = Path(state_path) if state_path else None
        self.max_steps = max_steps

        self.emu: GBAEmulator | None = None
        hook = REWARD_HOOKS.get(self.rom_path.stem)
        self.reward_fn = hook() if hook else UniversalExplorationReward()
        self._uses_ram = bool(getattr(self.reward_fn, "uses_ram", False))

        self.frames: deque[np.ndarray] = deque(maxlen=self.cfg.frame_stack)
        self.steps = 0

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(3 * self.cfg.frame_stack, self.cfg.frame_h, self.cfg.frame_w),
            dtype=np.uint8,
        )
        self.action_space = spaces.MultiBinary(NUM_BUTTONS)

    def _ensure_emu(self) -> GBAEmulator:
        if self.emu is None:
            self.emu = GBAEmulator(self.rom_path, self.state_path)
        return self.emu

    def _get_obs(self) -> np.ndarray:
        stacked = np.concatenate(list(self.frames), axis=2)
        return np.transpose(stacked, (2, 0, 1)).copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        emu = self._ensure_emu()
        raw = emu.reset()
        small = downsample_frame(raw)
        self.frames.clear()
        for _ in range(self.cfg.frame_stack):
            self.frames.append(small)
        ram = emu.get_ram_blocks() if self._uses_ram else None
        self.reward_fn.reset(ram)
        self.steps = 0
        return self._get_obs(), {"game": self.rom_path.stem}

    def step(self, action):
        emu = self._ensure_emu()
        raw = emu.step(
            np.asarray(action, dtype=np.uint8), frame_skip=self.cfg.frame_skip
        )
        small = downsample_frame(raw)
        self.frames.append(small)
        self.steps += 1

        ram = emu.get_ram_blocks() if self._uses_ram else None
        reward = float(self.reward_fn(small, ram))
        terminated = False
        truncated = self.steps >= self.max_steps
        return self._get_obs(), reward, terminated, truncated, {"game": self.rom_path.stem}

    def close(self):
        self.emu = None
        super().close()


def _worker(conn, rom_str: str, state_str: str | None, cfg: AgentConfig, max_steps: int) -> None:
    """Isolated spawn worker: one mGBA instance per OS process, zero CUDA/IPython state."""
    env = GBAEnv(rom_str, state_str, cfg=cfg, max_steps=max_steps)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs, info = env.reset()
                conn.send((obs, info))
            elif cmd == "step":
                obs, rew, term, trunc, info = env.step(payload)
                if term or trunc:
                    obs, _ = env.reset()
                conn.send((obs, rew, term, trunc, info))
            elif cmd == "close":
                env.close()
                conn.close()
                break
    except EOFError:
        env.close()


class SubprocGBAEnv:
    """Minimal spawn-based vectorized GBA env (avoids CUDA-fork and IPython deadlocks)."""

    def __init__(self, pairs: list[tuple[Path, Path | None]], num_envs: int, cfg: AgentConfig, max_steps: int):
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for i in range(num_envs):
            rom, state = pairs[i % len(pairs)]
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker,
                args=(child_conn, str(rom), str(state) if state else None, cfg, max_steps),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def reset(self):
        for c in self.conns:
            c.send(("reset", None))
        results = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in results], axis=0)
        infos = [r[1] for r in results]
        return obs, infos

    def step(self, actions: np.ndarray):
        for c, act in zip(self.conns, actions):
            c.send(("step", act))
        results = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in results], axis=0)
        rews = np.asarray([r[1] for r in results], dtype=np.float32)
        terms = np.asarray([r[2] for r in results], dtype=bool)
        truncs = np.asarray([r[3] for r in results], dtype=bool)
        infos = [r[4] for r in results]
        return obs, rews, terms, truncs, infos

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except BrokenPipeError:
                pass
        for p in self.procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()


def discover_rom_pairs(
    rom_dir: str | Path, state_dir: str | Path | None = None
) -> list[tuple[Path, Path | None]]:
    roms = sorted(Path(rom_dir).glob("*.gba"))
    if not roms:
        raise FileNotFoundError(f"No .gba ROMs found in {rom_dir}")
    sdir = Path(state_dir) if state_dir else None
    pairs = []
    for rom in roms:
        state = (sdir / f"{rom.stem}.state") if sdir else None
        if state and not state.exists():
            state = None
        pairs.append((rom, state))
    return pairs


def make_multi_game_vec_env(
    rom_dir: str | Path,
    state_dir: str | Path | None = None,
    num_envs: int = 8,
    cfg: AgentConfig | None = None,
    max_steps: int = 1800,
) -> SubprocGBAEnv:
    pairs = discover_rom_pairs(rom_dir, state_dir)
    return SubprocGBAEnv(pairs, num_envs=num_envs, cfg=cfg or AgentConfig(), max_steps=max_steps)
