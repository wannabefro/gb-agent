# gb-agent Devlog

A living document of what we built, why we made each design call, and every real-world gotcha we hit along the way.

---

## 2026-12-24 — Day 1: From Idea to Multi-Game GBA Pipeline + Colab MCP

### 1. Problem Framing & Scope
- **Goal:** Train a small, real-time multi-game handheld-playing neural network on Google Colab (A100 High-RAM) that runs locally at 60 FPS on Apple Silicon.
- **Why Hybrid BC + RL (instead of pure RL or a VLM):**
  - A small VLM generalizes best zero-shot across unseen RPGs/menus, but runs at ~1–5 Hz — too slow for real-time GBA action/racing/platformers.
  - Pure RL on a variety of games hits the universal-reward wall (every game stores score/HP/progress in different RAM addresses).
  - **Hybrid BC → RL** lets us bootstrap human skills across many games with Behavior Cloning, then improve and recover from distribution shift using multi-game PPO anchored by a decaying KL-to-BC penalty.
- **Pivot to Game Boy Advance:** Expanded from GB/GBC to GBA (`240×160` RGB, 10 active buttons) with a variety mix across platformers, action-adventure, racing, shoot-'em-up, brawler, and arcade puzzle.

### 2. Connecting the Agent to Google Colab (`colab-mcp`)
- Installed Google's official `googlecolab/colab-mcp` via `uvx git+https://github.com/googlecolab/colab-mcp` as a persistent MCP server.
- **Lesson:** `colab-mcp` bridges to an open Colab browser tab and exposes cell CRUD + execution, not runtime provisioning. Always verify `nvidia-smi` + `free -h` first so you don't accidentally run on an existing runtime you're using elsewhere. Switched to a fresh **A100-SXM4-80GB + 12 vCPU + 167 GiB RAM** runtime.

### 3. Choosing the GBA Emulator Backend
- Checked `mgba` Python bindings (`pip` has no prebuilt wheel; Homebrew `mgba` pulls deprecated Qt5).
- Found **`stable-retro` 1.0.2**: ships prebuilt wheels for both **Colab Linux x86_64 (Python 3.13)** and **macOS arm64 (Python 3.12)** with the compiled **mGBA libretro core** (`mgba_libretro.so`/`.dylib`) bundled inside.
- **Benchmark on Colab A100 runtime:** `RetroEmulator` ran *F-Zero: Maximum Velocity* headless at **963.7 FPS** on a single CPU core (`(160, 240, 3)` `uint8` RGB frames, 397 KB save states).

### 4. Shared Model & Package (`gb_agent`)
- Built a single Python package used identically on Colab (CUDA `bf16`) and macOS (MPS/CPU):
  - **IMPALA-ResNet + GRU** (`6.89M` params, `27.6 MB` `.pt` checkpoint).
  - Input: 4 stacked `80×120` RGB frames (`12×80×120` `uint8`, exact 2× box downscale).
  - Output: 10 independent Bernoulli button logits + scalar value head.
  - Verified locally on Apple Silicon MPS (`act`, sequence forward, checkpoint save/load).
- Added **`gb_agent/viz.py`** for Colab visual feedback: live matplotlib Reward/Entropy curves, a live 2×3 color gameplay grid with active button overlays, and inline H.264 MP4 evaluation clips.

### 5. Real-World Gotchas We Hit (and Fixed)
1. **One `RetroEmulator` per OS process:** `stable-retro` raises `RuntimeError: Cannot create multiple emulator instances per process`. `gymnasium.vector.AsyncVectorEnv` creates a `dummy_env` in the main process during `__init__`, colliding with any existing emulator.
   - *Fix:* Lazy-initialize `GBAEmulator` in `reset()`, never `__init__()`.
2. **CUDA + `fork()` deadlock in Colab notebooks:** Calling `multiprocessing` `fork` after PyTorch initializes CUDA (which happened in cell 1 via `torch.cuda.get_device_name(0)`) deadlocks Linux worker processes.
3. **`AsyncVectorEnv` + `spawn` hang in IPython:** `AsyncVectorEnv(..., context="spawn")` with `shared_memory=True` and closure factories hung inside the Colab IPython kernel.
   - *Fix:* Replaced `AsyncVectorEnv` with a minimal 45-line `SubprocGBAEnv` using `mp.get_context("spawn")` + top-level `_worker` in `gb_agent/env.py` + `Pipe` — zero CUDA-fork deadlock and zero IPython pickling issues.
4. **Frame-1 GBA save-state infinite loop (the real hang culprit!):** When no `.state` file existed, `GBAEmulator.__init__` stepped 1 frame and snapshotted `get_state()`. On *Donkey Kong Country* (`donkey_kong_country.gba`), calling `set_state()` on a frame-1 snapshot (mid-BIOS/DMA init) caused mGBA to infinite-loop forever — which froze both Colab and local multi-process rollouts!
   - *Fix:* Warm up **60 frames** (1 second of GBA boot) before capturing `_init_state`. Verified across all 6 starter ROMs in 1.9s total.

### 6. First End-to-End Multi-Game Visual RL Run (Colab L4)
- **Runtime:** NVIDIA L4 (24 GB VRAM) + 12 vCPUs (High-RAM). Switched from A100 when A100 was unavailable; L4 turned out to be the sweet spot for our 6.89M-param model (~27.6 MB checkpoint) at ~5x lower credit burn.
- **Result:** Installed `gb-agent` directly from `https://github.com/wannabefro/gb-agent`, pulled all 6 starter GBA ROMs, and completed a **20-update multi-game PPO run (12 parallel envs, 15,360 env steps = 61,440 GBA frames)** + inline H.264 MP4 replay in **72.8 seconds** with live Reward/Entropy plots and a 2×3 multi-game gameplay grid rendering in Colab.
- **Next:** Record short gameplay start-states (`F5`) and human BC demos (`F9`) via `gb-record` on macOS so training starts in live gameplay instead of title screens, then run **Hybrid BC → PPO** with Google Drive checkpointing.
5. **macOS `pyglet` 2.x key events swallowed in `gb-record`:** Pushing `KeyStateHandler` before defining `@window.event def on_key_press` caused the decorator handler to consume key events before `KeyStateHandler` saw them.
   - *Fix:* Track pressed keys directly in `held_keys: set[int]` inside `on_key_press` / `on_key_release`.
6. **Pure RL from cold boot:** Added `resume_ckpt` support to `train_rl` so long multi-game RL runs from scratch (learning to navigate title screens and play all 6 games from raw pixels) can resume seamlessly from `My Drive/gb-agent/checkpoints/rl_latest.pt` across Colab sessions.
