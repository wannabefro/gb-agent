"""Interactive GBA player + demo/save-state recorder for macOS (pyglet)."""

import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pyglet
from pyglet.window import key

from gb_agent.config import AgentConfig, GBA_BUTTONS, NUM_BUTTONS
from gb_agent.emulator import GBAEmulator, downsample_frame

KEY_MAP = {
    key.Z: 0,       # B
    key.TAB: 1,     # SELECT
    key.RSHIFT: 1,  # SELECT
    key.ENTER: 2,   # START
    key.UP: 3,      # UP
    key.DOWN: 4,    # DOWN
    key.LEFT: 5,    # LEFT
    key.RIGHT: 6,   # RIGHT
    key.X: 7,       # A
    key.A: 8,       # L
    key.S: 9,       # R
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Play GBA ROM and record BC demos + save states")
    parser.add_argument("rom", help="Path to .gba ROM")
    parser.add_argument("--state", default=None, help="Optional .state file to load on startup")
    parser.add_argument("--state-dir", default="states")
    parser.add_argument("--demo-dir", default="demos")
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args()

    cfg = AgentConfig()
    rom_path = Path(args.rom)
    state_path = Path(args.state) if args.state else (Path(args.state_dir) / f"{rom_path.stem}.state")
    emu = GBAEmulator(rom_path, state_path if state_path.exists() else None)
    emu.reset()

    held_keys: set[int] = set()
    window = pyglet.window.Window(240 * args.scale, 160 * args.scale, caption=f"gb-record | {rom_path.stem}")

    recording = False
    rec_frames: list[np.ndarray] = []
    rec_actions: list[np.ndarray] = []
    frame_counter = 0
    last_screen = emu.get_screen()

    def flush_demo() -> None:
        if not rec_frames:
            return
        out_dir = Path(args.demo_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"{rom_path.stem}_{ts}.npz"
        np.savez_compressed(
            out_path,
            frames=np.asarray(rec_frames, dtype=np.uint8),    # (T, 80, 120, 3)
            actions=np.asarray(rec_actions, dtype=np.uint8),  # (T, 10)
            game=rom_path.stem,
        )
        print(f"Saved demo ({len(rec_frames)} steps = {len(rec_frames)/15:.1f}s) -> {out_path}")
        rec_frames.clear()
        rec_actions.clear()

    @window.event
    def on_key_press(symbol, modifiers):
        nonlocal recording
        held_keys.add(symbol)
        if symbol == key.F5:
            out = Path(args.state_dir) / f"{rom_path.stem}.state"
            emu.save_state(out)
            print(f"Saved start state -> {out}")
        elif symbol == key.F9:
            recording = not recording
            if recording:
                rec_frames.clear()
                rec_actions.clear()
                print("Recording STARTED (press F9 again to save)")
            else:
                flush_demo()
        elif symbol == key.ESCAPE:
            if recording:
                flush_demo()
            window.close()

    @window.event
    def on_key_release(symbol, modifiers):
        held_keys.discard(symbol)

    def current_action() -> np.ndarray:
        act = np.zeros(NUM_BUTTONS, dtype=np.uint8)
        for k, idx in KEY_MAP.items():
            if k in held_keys:
                act[idx] = 1
        return act

    def update(dt):
        nonlocal frame_counter, last_screen
        act = current_action()
        last_screen = emu.step_raw_frame(act)
        if recording and (frame_counter % cfg.frame_skip == 0):
            rec_frames.append(downsample_frame(last_screen))
            rec_actions.append(act.copy())
        frame_counter += 1
        tag = f"REC ({len(rec_frames)} steps)" if recording else "IDLE (F5=save state, F9=record)"
        window.set_caption(f"gb-record | {rom_path.stem} | {tag}")

    @window.event
    def on_draw():
        window.clear()
        # Pyglet expects bottom-up RGB rows
        img = pyglet.image.ImageData(
            240, 160, "RGB", np.ascontiguousarray(last_screen[::-1]).tobytes()
        )
        img.blit(0, 0, width=window.width, height=window.height)

    print("Controls: Arrows=D-Pad | Z=B | X=A | A=L | S=R | Enter=Start | Tab/RShift=Select")
    print("Hotkeys:  F5=Save gameplay start-state | F9=Toggle demo recording | Esc=Quit")
    pyglet.clock.schedule_interval(update, 1.0 / 60.0)
    pyglet.app.run()


if __name__ == "__main__":
    main()
