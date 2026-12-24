"""Watch a trained GBA checkpoint play any .gba ROM locally on macOS at 60 FPS."""

import argparse
from collections import deque
from pathlib import Path
import numpy as np
import pyglet
import torch

from gb_agent.config import GBA_BUTTONS
from gb_agent.emulator import GBAEmulator, downsample_frame
from gb_agent.model import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a trained GBA checkpoint live in a window")
    parser.add_argument("rom", help="Path to .gba ROM")
    parser.add_argument("checkpoint", help="Path to .pt checkpoint")
    parser.add_argument("--state", default=None, help="Optional .state file")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    cfg = model.cfg
    print(f"Loaded {args.checkpoint} (stage={ckpt.get('stage')}, step={ckpt.get('step')}) on {device}")

    rom_path = Path(args.rom)
    emu = GBAEmulator(rom_path, args.state)
    last_screen = emu.reset()

    frames: deque[np.ndarray] = deque(maxlen=cfg.frame_stack)
    small = downsample_frame(last_screen)
    for _ in range(cfg.frame_stack):
        frames.append(small)

    hidden = model.init_hidden(1, device)
    current_act = np.zeros(cfg.num_buttons, dtype=np.uint8)
    frame_idx = 0

    window = pyglet.window.Window(240 * args.scale, 160 * args.scale, caption=f"gb-play | {rom_path.stem}")

    def update(dt):
        nonlocal last_screen, hidden, current_act, frame_idx
        if frame_idx % cfg.frame_skip == 0:
            stacked = np.concatenate(list(frames), axis=2)  # (80, 120, 12)
            obs = torch.from_numpy(np.transpose(stacked, (2, 0, 1))).unsqueeze(0).to(device)
            action, _, _, hidden = model.act(obs, hidden, deterministic=args.deterministic)
            current_act = action[0].cpu().numpy().astype(np.uint8)
            pressed = " ".join(b for b, v in zip(GBA_BUTTONS, current_act) if v) or "-"
            window.set_caption(f"gb-play | {rom_path.stem} | [{pressed}]")

        last_screen = emu.step_raw_frame(current_act)
        if frame_idx % cfg.frame_skip == cfg.frame_skip - 1:
            frames.append(downsample_frame(last_screen))
        frame_idx += 1

    @window.event
    def on_draw():
        window.clear()
        img = pyglet.image.ImageData(
            240, 160, "RGB", np.ascontiguousarray(last_screen[::-1]).tobytes()
        )
        img.blit(0, 0, width=window.width, height=window.height)

    pyglet.clock.schedule_interval(update, 1.0 / 60.0)
    pyglet.app.run()


if __name__ == "__main__":
    main()
