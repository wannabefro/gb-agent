import argparse
import json
import os
from pathlib import Path
import numpy as np
import stable_retro as retro

from gb_agent.config import MGBA_MASK_INDICES


def downsample_frame(frame: np.ndarray) -> np.ndarray:
    """Fast exact 2x box downscale from GBA (160, 240, 3) to (80, 120, 3) uint8."""
    return frame.reshape(80, 2, 120, 2, 3).mean(axis=(1, 3)).astype(np.uint8)


def action10_to_mgba_mask(action: np.ndarray) -> np.ndarray:
    """Map 10-button binary vector to mGBA's 12-slot button mask."""
    mask = np.zeros(12, dtype=np.uint8)
    for i, slot in enumerate(MGBA_MASK_INDICES):
        mask[slot] = 1 if action[i] > 0 else 0
    # Prevent GBA soft-reset combo (A+B+START+SELECT) from rebooting to title screen
    if mask[0] and mask[2] and mask[3] and mask[8]:
        mask[2] = 0
        mask[3] = 0
    return mask


class GBAEmulator:
    """Thin wrapper over stable_retro's bundled mGBA libretro core."""

    def __init__(self, rom_path: str | Path, state_path: str | Path | None = None):
        self.rom_path = Path(rom_path)
        if not self.rom_path.exists():
            raise FileNotFoundError(f"ROM not found: {self.rom_path}")
        self.state_path = Path(state_path) if state_path else None
        self.emu = retro.RetroEmulator(str(self.rom_path))
        self._data = retro.data.GameData()
        self.emu.configure_data(self._data)
        self._init_state: bytes | None = None
        if self.state_path and self.state_path.exists():
            self._init_state = self.state_path.read_bytes()
        else:
            # Step 60 boot frames before snapshotting: frame-1 GBA states can
            # restore mid-BIOS/DMA and infinite-loop in mGBA (e.g. DKC).
            zero = np.zeros(12, dtype=np.uint8)
            for _ in range(60):
                self.emu.set_button_mask(zero)
                self.emu.step()
            self._init_state = self.emu.get_state()

    def reset(self) -> np.ndarray:
        if self._init_state is not None:
            self.emu.set_state(self._init_state)
        self.emu.set_button_mask(np.zeros(12, dtype=np.uint8))
        self.emu.step()
        return self.emu.get_screen()

    def step(self, action: np.ndarray, frame_skip: int = 4) -> np.ndarray:
        mask = action10_to_mgba_mask(action)
        for _ in range(frame_skip):
            self.emu.set_button_mask(mask)
            self.emu.step()
        return self.emu.get_screen()

    def step_raw_frame(self, action: np.ndarray) -> np.ndarray:
        self.emu.set_button_mask(action10_to_mgba_mask(action))
        self.emu.step()
        return self.emu.get_screen()

    def get_screen(self) -> np.ndarray:
        return self.emu.get_screen()

    def get_ram_blocks(self) -> dict[int, bytes]:
        """Return hardware-addressed GBA RAM blocks (0x02000000 EWRAM, 0x03000000 IWRAM, ...)."""
        self._data.update_ram()
        return self._data.memory.blocks

    def save_state(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.emu.get_state())
        return p

    def load_state(self, path: str | Path) -> None:
        self.emu.set_state(Path(path).read_bytes())


def download_roms_from_manifest(manifest_path: str | Path, out_dir: str | Path = "roms") -> list[Path]:
    """Download ROMs listed in a local JSON manifest mapping filename -> Google Drive file ID."""
    import gdown

    manifest = json.loads(Path(manifest_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, file_id in manifest.items():
        dest = out / name
        if not dest.exists():
            print(f"Downloading {name}...")
            gdown.download(id=file_id, output=str(dest), quiet=False)
        paths.append(dest)
    return paths


def download_cli() -> None:
    parser = argparse.ArgumentParser(description="Download GBA ROMs listed in a local JSON manifest")
    parser.add_argument("--manifest", default="roms.local.json")
    parser.add_argument("--out-dir", default="roms")
    args = parser.parse_args()
    paths = download_roms_from_manifest(args.manifest, args.out_dir)
    print(f"Ready: {len(paths)} ROMs in {os.path.abspath(args.out_dir)}")
