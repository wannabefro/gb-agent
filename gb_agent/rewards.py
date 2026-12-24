import struct
from typing import Callable
import numpy as np


class UniversalExplorationReward:
    """
    Game-agnostic reward for any GBA ROM (no RAM map required):
    - Rewards visiting novel downscaled screen states (10x15 quantized hash)
    - Small bonus for screen motion (discourages getting stuck on static menus/walls)
    """

    uses_ram: bool = False

    def __init__(self, novelty_scale: float = 0.1, motion_scale: float = 0.005):
        self.novelty_scale = novelty_scale
        self.motion_scale = motion_scale
        self.visited: set[bytes] = set()
        self.prev_small: np.ndarray | None = None

    def reset(self, ram: dict[int, bytes] | None = None) -> None:
        self.visited.clear()
        self.prev_small = None

    def __call__(self, frame_80x120: np.ndarray, ram: dict[int, bytes] | None = None) -> float:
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


def _popcount_bytes(buf: bytes | memoryview) -> int:
    return int.from_bytes(buf, "little").bit_count()


class PokemonEmeraldReward:
    """
    RAM-grounded progress reward for Pokemon Emerald (USA/Europe, BPEE).
    Tracks ASLR-shifted SaveBlock1/SaveBlock2 via IWRAM pointers so every reward
    reflects real game progress: unique tiles, new maps, event flags, party/levels,
    Pokedex seen/owned, and Gym Badges, plus a tiny visual tie-breaker for menus.
    """

    uses_ram: bool = True

    EWRAM_BASE = 0x02000000
    EWRAM_END = 0x02040000
    IWRAM_BASE = 0x03000000
    SB1_PTR_OFF = 0x5D8C  # gSaveBlock1Ptr in IWRAM (0x03005D8C)
    SB2_PTR_OFF = 0x5D90  # gSaveBlock2Ptr in IWRAM (0x03005D90)

    def __init__(
        self,
        coord_scale: float = 0.25,
        map_scale: float = 2.0,
        flag_scale: float = 2.0,
        party_scale: float = 5.0,
        level_scale: float = 3.0,
        seen_scale: float = 2.0,
        owned_scale: float = 5.0,
        badge_scale: float = 20.0,
    ):
        self.coord_scale = coord_scale
        self.map_scale = map_scale
        self.flag_scale = flag_scale
        self.party_scale = party_scale
        self.level_scale = level_scale
        self.seen_scale = seen_scale
        self.owned_scale = owned_scale
        self.badge_scale = badge_scale
        self.visual = UniversalExplorationReward(novelty_scale=0.02, motion_scale=0.001)
        self.visited_coords: set[tuple[int, int, int, int]] = set()
        self.visited_maps: set[tuple[int, int]] = set()
        self.max_flags = 0
        self.max_party = 0
        self.max_levels = 0
        self.max_seen = 0
        self.max_owned = 0
        self.max_badges = 0

    def _read_state(self, ram: dict[int, bytes] | None) -> dict | None:
        if not ram or self.EWRAM_BASE not in ram or self.IWRAM_BASE not in ram:
            return None
        ewram = ram[self.EWRAM_BASE]
        iwram = ram[self.IWRAM_BASE]
        sb1_addr = struct.unpack_from("<I", iwram, self.SB1_PTR_OFF)[0]
        sb2_addr = struct.unpack_from("<I", iwram, self.SB2_PTR_OFF)[0]
        if not (self.EWRAM_BASE <= sb1_addr < self.EWRAM_END - 0x1400):
            return None
        if not (self.EWRAM_BASE <= sb2_addr < self.EWRAM_END - 0x100):
            return None

        sb1 = sb1_addr - self.EWRAM_BASE
        sb2 = sb2_addr - self.EWRAM_BASE

        x, y = struct.unpack_from("<hh", ewram, sb1)
        map_group = ewram[sb1 + 4]
        map_num = ewram[sb1 + 5]

        party_count = min(ewram[sb1 + 0x234], 6)
        total_levels = 0
        for i in range(party_count):
            lvl = ewram[sb1 + 0x238 + i * 100 + 0x54]
            if 1 <= lvl <= 100:
                total_levels += lvl

        flags_slice = ewram[sb1 + 0x1270 : sb1 + 0x1270 + 300]
        flags_count = _popcount_bytes(flags_slice)

        # Badges are 8 consecutive flags starting at FLAG_BADGE01_GET (0x867)
        badges = 0
        for b in range(8):
            flag_id = 0x867 + b
            if flags_slice[flag_id >> 3] & (1 << (flag_id & 7)):
                badges += 1

        owned = _popcount_bytes(ewram[sb2 + 0x28 : sb2 + 0x28 + 52])
        seen = _popcount_bytes(ewram[sb2 + 0x5C : sb2 + 0x5C + 52])

        return {
            "coord": (map_group, map_num, x, y),
            "map": (map_group, map_num),
            "flags": flags_count,
            "party": party_count,
            "levels": total_levels,
            "seen": seen,
            "owned": owned,
            "badges": badges,
        }

    def reset(self, ram: dict[int, bytes] | None = None) -> None:
        self.visual.reset()
        self.visited_coords.clear()
        self.visited_maps.clear()
        st = self._read_state(ram)
        if st is None:
            self.max_flags = self.max_party = self.max_levels = 0
            self.max_seen = self.max_owned = self.max_badges = 0
            return
        self.visited_coords.add(st["coord"])
        self.visited_maps.add(st["map"])
        self.max_flags = st["flags"]
        self.max_party = st["party"]
        self.max_levels = st["levels"]
        self.max_seen = st["seen"]
        self.max_owned = st["owned"]
        self.max_badges = st["badges"]

    def __call__(self, frame_80x120: np.ndarray, ram: dict[int, bytes] | None = None) -> float:
        reward = self.visual(frame_80x120)
        st = self._read_state(ram)
        if st is None:
            return reward

        if st["coord"] not in self.visited_coords:
            self.visited_coords.add(st["coord"])
            reward += self.coord_scale

        if st["map"] not in self.visited_maps:
            self.visited_maps.add(st["map"])
            reward += self.map_scale

        if st["flags"] > self.max_flags:
            reward += (st["flags"] - self.max_flags) * self.flag_scale
            self.max_flags = st["flags"]

        if st["party"] > self.max_party:
            reward += (st["party"] - self.max_party) * self.party_scale
            self.max_party = st["party"]

        if st["levels"] > self.max_levels:
            reward += (st["levels"] - self.max_levels) * self.level_scale
            self.max_levels = st["levels"]

        if st["seen"] > self.max_seen:
            reward += (st["seen"] - self.max_seen) * self.seen_scale
            self.max_seen = st["seen"]

        if st["owned"] > self.max_owned:
            reward += (st["owned"] - self.max_owned) * self.owned_scale
            self.max_owned = st["owned"]

        if st["badges"] > self.max_badges:
            reward += (st["badges"] - self.max_badges) * self.badge_scale
            self.max_badges = st["badges"]

        return reward


# Registry for optional game-specific RAM reward hooks keyed by ROM stem
REWARD_HOOKS: dict[str, Callable[[], object]] = {
    "pokemon_emerald": PokemonEmeraldReward,
}
