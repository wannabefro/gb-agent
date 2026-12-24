from dataclasses import dataclass

# mGBA libretro 12-slot button layout:
# ['B', None, 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A', None, 'L', 'R']
GBA_BUTTONS = ("B", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "L", "R")
MGBA_MASK_INDICES = (0, 2, 3, 4, 5, 6, 7, 8, 10, 11)
NUM_BUTTONS = len(GBA_BUTTONS)


@dataclass
class AgentConfig:
    frame_h: int = 80       # Exact 2x downscale of GBA 160x240
    frame_w: int = 120
    frame_stack: int = 4    # 4 RGB frames -> 12 input channels
    frame_skip: int = 4     # 15 Hz decisions on 60 FPS GBA
    num_buttons: int = NUM_BUTTONS
    hidden_dim: int = 512
    use_gru: bool = True
