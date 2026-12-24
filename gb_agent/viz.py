"""Colab & notebook visualization: live multi-game grids, training curves, and inline MP4 clips."""

import base64
from collections import deque
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw
import torch

from gb_agent.config import GBA_BUTTONS
from gb_agent.emulator import GBAEmulator, downsample_frame


def obs_to_latest_rgb(obs_chw: np.ndarray) -> np.ndarray:
    """Extract the most recent (80, 120, 3) uint8 RGB frame from a stacked (12, 80, 120) obs."""
    last = obs_chw[-3:]  # (3, H, W)
    return np.transpose(last, (1, 2, 0))


def make_game_grid(
    obs_batch: np.ndarray,
    titles: list[str],
    actions: np.ndarray | None = None,
    cols: int = 3,
    scale: int = 2,
) -> Image.Image:
    """Tile a batch of stacked observations into a labeled RGB PIL Image."""
    n = len(obs_batch)
    rows = (n + cols - 1) // cols
    cell_w, cell_h = 120 * scale, 80 * scale
    header_h = 20
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + header_h)), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)

    for i in range(n):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * (cell_h + header_h)
        rgb = obs_to_latest_rgb(obs_batch[i])
        tile = Image.fromarray(rgb).resize((cell_w, cell_h), Image.Resampling.NEAREST)
        canvas.paste(tile, (x0, y0 + header_h))

        label = titles[i] if i < len(titles) else f"env_{i}"
        if actions is not None:
            btns = "".join(b[0] for b, v in zip(GBA_BUTTONS, actions[i]) if v)
            label = f"{label[:18]} [{btns or '-'}]"
        draw.text((x0 + 4, y0 + 3), label, fill=(235, 235, 245))
    return canvas


class ColabLiveMonitor:
    """Live-updating matplotlib dashboard + multi-game frame grid inside Google Colab."""

    def __init__(self, game_names: list[str], display_every: int = 2, max_tiles: int = 6):
        self.game_names = game_names
        self.display_every = display_every
        self.max_tiles = max_tiles
        self.steps: list[int] = []
        self.rewards: list[float] = []
        self.entropies: list[float] = []
        self.sps_hist: list[float] = []

    def __call__(self, info: dict) -> None:
        self.steps.append(info["step"])
        self.rewards.append(info["mean_rew"])
        self.entropies.append(info["entropy"])
        self.sps_hist.append(info["sps"])

        upd = info["update"]
        if upd != 1 and upd % self.display_every != 0 and upd != info["total_updates"]:
            return

        from IPython.display import clear_output, display
        import matplotlib.pyplot as plt

        clear_output(wait=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
        axes[0].plot(self.steps, self.rewards, color="#22c55e", linewidth=2)
        axes[0].set_title(f"Rollout Reward (upd {upd}/{info['total_updates']}, {info['sps']:.0f} sps)")
        axes[0].set_xlabel("Env steps")
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(self.steps, self.entropies, color="#3b82f6", linewidth=2)
        axes[1].set_title("Policy Entropy")
        axes[1].set_xlabel("Env steps")
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        k = min(self.max_tiles, len(info["obs"]))
        grid = make_game_grid(info["obs"][:k], self.game_names[:k], info["actions"][:k], cols=3, scale=2)
        display(grid)


@torch.no_grad()
def render_eval_mp4(
    model,
    rom_path: str | Path,
    state_path: str | Path | None = None,
    out_mp4: str | Path = "/content/eval.mp4",
    steps: int = 240,  # 16 seconds at 15 Hz
    deterministic: bool = False,
) -> Path:
    """Run the policy on one GBA ROM and encode a 15-FPS H.264 MP4 for inline Colab playback."""
    device = next(model.parameters()).device
    model.eval()
    cfg = model.cfg

    emu = GBAEmulator(rom_path, state_path)
    raw = emu.reset()
    small = downsample_frame(raw)
    frames = deque([small] * cfg.frame_stack, maxlen=cfg.frame_stack)
    hidden = model.init_hidden(1, device)

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "240x160", "-pix_fmt", "rgb24", "-r", "15", "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for _ in range(steps):
            stacked = np.concatenate(list(frames), axis=2)
            obs = torch.from_numpy(np.transpose(stacked, (2, 0, 1))).unsqueeze(0).to(device)
            action, _, _, hidden = model.act(obs, hidden, deterministic=deterministic)
            act_np = action[0].cpu().numpy().astype(np.uint8)
            raw = emu.step(act_np, frame_skip=cfg.frame_skip)
            proc.stdin.write(np.ascontiguousarray(raw).tobytes())
            frames.append(downsample_frame(raw))
    finally:
        proc.stdin.close()
        proc.wait()
        emu.emu = None
    return out_path


def show_mp4_in_colab(mp4_path: str | Path, width: int = 480):
    from IPython.display import HTML, display

    b64 = base64.b64encode(Path(mp4_path).read_bytes()).decode()
    display(
        HTML(
            f'<video width="{width}" controls autoplay loop muted>'
            f'<source src="data:video/mp4;base64,{b64}" type="video/mp4"></video>'
        )
    )
