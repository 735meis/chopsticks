"""Per-mission layout of the schematic 100×100 navigation grid.

Every emergency run gets a mission seed. The seed decides where the ship starts, which grid slot
stands in for the destination planet, and where each hazard is drawn, so two runs give different
obstacle fields and corridors, and any single run can be replayed exactly from its seed.
The hazard data itself (NeoWs objects, model probabilities, DONKI flares) is live and does not
depend on the seed; the grid is a schematic, not a sky map.
"""
from __future__ import annotations

import math
import random

SEED_MAX = 2**31 - 1
ENDPOINT_CLEAR = 10.0   # hazards are never drawn on top of the start or destination


def new_seed() -> int:
    return random.SystemRandom().randrange(1, SEED_MAX)


def layout(seed: int) -> dict:
    rng = random.Random(f"layout:{seed}")
    return {
        "seed": seed,
        "start": {"x": rng.randint(6, 14), "y": rng.randint(15, 85)},
        "target": {"x": rng.randint(86, 94), "y": rng.randint(15, 85)},
    }


def endpoints(seed: int) -> tuple[dict, dict]:
    lay = layout(seed)
    return lay["start"], lay["target"]


def clear_of_endpoints(x: float, y: float, seed: int) -> bool:
    return all(math.dist((x, y), (p["x"], p["y"])) >= ENDPOINT_CLEAR for p in endpoints(seed))


def place(key: str, seed: int, lo: int = 5, hi: int = 95) -> tuple[int, int]:
    """Deterministic grid cell for one object in one mission, kept clear of the endpoints."""
    rng = random.Random(f"{seed}:{key}")
    for _ in range(64):
        x, y = rng.randint(lo, hi), rng.randint(lo, hi)
        if clear_of_endpoints(x, y, seed):
            break
    return x, y
