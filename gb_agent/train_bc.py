"""Behavior Cloning trainer for multi-game GBA demos (.npz)."""

import argparse
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from gb_agent.config import AgentConfig
from gb_agent.model import GBAActorCritic, save_checkpoint


class DemoSequenceDataset(Dataset):
    """Slices recorded (T, 80, 120, 3) demos into stacked (seq_len, 12, 80, 120) chunks."""

    def __init__(self, demo_dir: str | Path, seq_len: int = 32, frame_stack: int = 4, stride: int = 8):
        self.seq_len = seq_len
        self.frame_stack = frame_stack
        self.episodes: list[tuple[np.ndarray, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []

        files = sorted(Path(demo_dir).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No .npz demo files found in {demo_dir}")

        all_actions = []
        for f in files:
            d = np.load(f)
            frames = d["frames"]   # (N, 80, 120, 3) uint8
            actions = d["actions"] # (N, 10) uint8
            if len(frames) < seq_len + frame_stack:
                continue
            ep_idx = len(self.episodes)
            self.episodes.append((frames, actions))
            all_actions.append(actions)
            for start in range(frame_stack - 1, len(frames) - seq_len + 1, stride):
                self.index.append((ep_idx, start))

        if not self.index:
            raise ValueError(f"Demos in {demo_dir} are too short for seq_len={seq_len}")

        cat = np.concatenate(all_actions, axis=0)
        pos_rate = np.clip(cat.mean(axis=0), 1e-3, 0.99)
        # Mildly boost rare button presses (clamped to avoid unstable gradients)
        self.pos_weight = torch.tensor(np.clip((1.0 - pos_rate) / pos_rate, 1.0, 8.0), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        ep_idx, start = self.index[idx]
        frames, actions = self.episodes[ep_idx]
        K = self.frame_stack
        T = self.seq_len
        # Build (T, 3*K, H, W)
        chunks = []
        for t in range(start, start + T):
            stack = frames[t - K + 1 : t + 1]  # (K, H, W, 3)
            # Rearrange to (3*K, H, W)
            chunks.append(np.transpose(stack, (0, 3, 1, 2)).reshape(3 * K, stack.shape[1], stack.shape[2]))
        obs = np.stack(chunks, axis=0)  # (T, 3*K, H, W)
        act = actions[start : start + T].astype(np.float32)
        return torch.from_numpy(obs), torch.from_numpy(act)


def random_shift(obs: torch.Tensor, pad: int = 3) -> torch.Tensor:
    """DrQ-style random spatial shift on (B, T, C, H, W) uint8/float tensors."""
    B, T, C, H, W = obs.shape
    flat = obs.reshape(B * T, C, H, W)
    padded = F.pad(flat, (pad, pad, pad, pad), mode="replicate")
    dy = torch.randint(0, 2 * pad + 1, (1,), device=obs.device).item()
    dx = torch.randint(0, 2 * pad + 1, (1,), device=obs.device).item()
    shifted = padded[:, :, dy : dy + H, dx : dx + W]
    return shifted.reshape(B, T, C, H, W)


def train_bc(
    demo_dir: str | Path,
    out_dir: str | Path = "checkpoints",
    epochs: int = 30,
    batch_size: int = 32,
    seq_len: int = 32,
    lr: float = 3e-4,
    device_str: str | None = None,
) -> Path:
    device = torch.device(
        device_str or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    )
    cfg = AgentConfig()
    ds = DemoSequenceDataset(demo_dir, seq_len=seq_len, frame_stack=cfg.frame_stack)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))

    model = GBAActorCritic(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_weight = ds.pos_weight.to(device)
    use_amp = device.type == "cuda"

    print(f"BC training on {device} | chunks={len(ds)} | params={sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    t0 = time.time()
    step = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        n_batches = 0
        for obs, act in loader:
            obs = obs.to(device, non_blocking=True)
            act = act.to(device, non_blocking=True)
            obs = random_shift(obs, pad=3)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, _, _ = model(obs)
                loss = F.binary_cross_entropy_with_logits(logits, act, pos_weight=pos_weight)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            with torch.no_grad():
                preds = (torch.sigmoid(logits) > 0.5).float()
                total_acc += (preds == act).float().mean().item()
                total_loss += loss.item()
                n_batches += 1
                step += 1

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:3d}/{epochs} | loss={total_loss/n_batches:.4f} | "
                f"btn_acc={total_acc/n_batches:.3f} | elapsed={time.time()-t0:.1f}s"
            )

    ckpt_path = save_checkpoint(Path(out_dir) / "bc_latest.pt", model, stage="bc", step=step)
    print(f"Saved BC checkpoint -> {ckpt_path}")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-game GBA policy with Behavior Cloning")
    parser.add_argument("--demo-dir", default="demos")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()
    train_bc(args.demo_dir, args.out_dir, args.epochs, args.batch_size, args.seq_len, args.lr)


if __name__ == "__main__":
    main()
