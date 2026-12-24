# gb-agent

A small, real-time **multi-game Game Boy Advance (GBA) agent** trained with **Hybrid Behavior Cloning (BC) + Recurrent PPO** on Google Colab (A100) and run locally at 60 FPS on Apple Silicon.

> Follow the build log, design decisions, and gotchas in **[DEVLOG.md](./DEVLOG.md)**.

## Architecture
- **Emulator:** `stable-retro` (bundles prebuilt mGBA libretro core on Linux x86_64 and macOS arm64; ~960 FPS single-core headless).
- **Observation:** 4 stacked RGB frames at `80×120` (exact 2× box downscale of GBA `160×240`) → `(12, 80, 120)` `uint8`.
- **Action space:** 10 independent binary GBA buttons (`B, SELECT, START, UP, DOWN, LEFT, RIGHT, A, L, R`) modeled as `Independent(Bernoulli(logits), 1)` so simultaneous holds work natively in both BC and PPO.
- **Model:** 6.89M-parameter **IMPALA-ResNet + GRU** actor-critic (~27.6 MB `.pt` checkpoint, <1 ms/step on Apple Silicon MPS).
- **Training:**
  1. **Behavior Cloning (`gb-train-bc`):** AMP `bf16`, DrQ random-shift augmentation, pos-weighted BCE over 32-step GRU sequences.
  2. **Multi-Game PPO (`gb-train-rl`):** Warm-started from BC with value-head warmup and a decaying KL-to-BC anchor penalty, running across multiple GBA ROMs in parallel.

## Quickstart (macOS / Linux)
```bash
uv sync --python 3.12

# Drop your legally obtained .gba ROMs into ./roms/
# 1. Play a game, press F5 to save a gameplay start-state, F9 to record BC demos:
uv run gb-record roms/your_game.gba

# 2. Train BC on recorded demos:
uv run gb-train-bc --demo-dir demos --out-dir checkpoints

# 3. Fine-tune across all ROMs in ./roms/ with multi-game PPO:
uv run gb-train-rl --rom-dir roms --state-dir states --init-bc checkpoints/bc_latest.pt

# 4. Watch the trained model play live at 60 FPS:
uv run gb-play roms/your_game.gba checkpoints/rl_latest.pt
```

ROMs are not included in this repository.
