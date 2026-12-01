"""Java 1.21 Minecraft Anvil world parser and 3D semantic evacuation graph builder.

Extracts the full connected multi-floor walkable building + outdoor campus from
``assets/a1``, classifies indoor/outdoor cells, floor levels, stairs, doors,
combustibles, and corridor clearance, and builds a compact architectural layer
snapshot for 3D / floor-plan visualization.
"""
from __future__ import annotations

import json
import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import anvil

Coord = Tuple[int, int, int]

AIR = {"minecraft:air", "minecraft:cave_air", "minecraft:void_air"}
PASSABLE = AIR | {
    "minecraft:short_grass",
    "minecraft:tall_grass",
    "minecraft:fern",
    "minecraft:large_fern",
    "minecraft:poppy",
    "minecraft:dandelion",
    "minecraft:fire",
    "minecraft:soul_fire",
    "minecraft:light_gray_carpet",
    "minecraft:gray_carpet",
    "minecraft:white_carpet",
    "minecraft:red_carpet",
    "minecraft:blue_carpet",
    "minecraft:green_carpet",
    "minecraft:torch",
    "minecraft:wall_torch",
    "minecraft:redstone_torch",
    "minecraft:lever",
    "minecraft:stone_button",
    "minecraft:oak_button",
    "minecraft:oak_pressure_plate",
    "minecraft:stone_pressure_plate",
}
NON_ROOF = PASSABLE | {"minecraft:end_rod", "minecraft:chain", "minecraft:lantern"}
COMBUSTIBLE_KEYWORDS = (
    "oak",
    "spruce",
    "birch",
    "jungle",
    "acacia",
    "dark_oak",
    "mangrove",
    "cherry",
    "bamboo",
    "wool",
    "carpet",
    "bookshelf",
    "lectern",
    "chest",
    "barrel",
    "hay",
    "leaves",
)


def _palette_name(entry) -> str:
    return str(entry["Name"].value)


def _unpack_longs(values, bits: int):
    """Unpack Minecraft 1.16+ padded 64-bit palette long arrays."""
    mask = (1 << bits) - 1
    per_long = 64 // bits
    for signed in values:
        word = int(signed) & ((1 << 64) - 1)
        for _ in range(per_long):
            yield word & mask
            word >>= bits


def is_open(name: str) -> bool:
    return (
        name in PASSABLE
        or name.endswith("_door")
        or name.endswith("_trapdoor")
        or name.endswith("_fence_gate")
        or name.endswith("_sign")
        or name.endswith("_banner")
    )


def is_combustible_block(name: str) -> bool:
    low = name.split(":")[-1]
    return any(k in low for k in COMBUSTIBLE_KEYWORDS)


def classify_floor(y: int, indoor: bool) -> int:
    """Return floor index: 0 = Outdoor ground, 1..4 = 1F..4F."""
    if not indoor and y <= 5:
        return 0
    if y <= 6:
        return 1
    if y <= 11:
        return 2
    if y <= 16:
        return 3
    return 4


def read_blocks(
    world: Path,
    xmin: int,
    xmax: int,
    ymin: int,
    ymax: int,
    zmin: int,
    zmax: int,
) -> Dict[Coord, str]:
    """Read Java 1.21 root-level sections/block_states within bounds."""
    result: Dict[Coord, str] = {}
    for region_file in sorted((world / "region").glob("r.*.*.mca")):
        region = anvil.Region.from_file(str(region_file))
        for local_x in range(32):
            for local_z in range(32):
                try:
                    chunk = region.chunk_data(local_x, local_z)
                except Exception:
                    continue
                if chunk is None or "sections" not in chunk:
                    continue
                cx, cz = int(chunk["xPos"].value), int(chunk["zPos"].value)
                if cx * 16 > xmax or cx * 16 + 15 < xmin or cz * 16 > zmax or cz * 16 + 15 < zmin:
                    continue
                for section in chunk["sections"]:
                    sy = int(section["Y"].value)
                    if sy * 16 > ymax or sy * 16 + 15 < ymin or "block_states" not in section:
                        continue
                    states = section["block_states"]
                    palette = [_palette_name(v) for v in states["palette"]]
                    if len(palette) == 1:
                        if palette[0] in AIR:
                            continue
                        indexes = [0] * 4096
                    else:
                        bits = max(4, math.ceil(math.log2(len(palette))))
                        indexes = list(_unpack_longs(states["data"], bits))[:4096]
                    for idx, pal_idx in enumerate(indexes):
                        name = palette[pal_idx]
                        if name in AIR:
                            continue
                        lx, lz, ly = idx & 15, (idx >> 4) & 15, idx >> 8
                        x, y, z = cx * 16 + lx, sy * 16 + ly, cz * 16 + lz
                        if xmin <= x <= xmax and ymin <= y <= ymax and zmin <= z <= zmax:
                            result[(x, y, z)] = name
    return result


@dataclass
class EvacuationWorld:
    """Rich 3D navigable graph and semantic metadata for the school building."""

    bounds: Tuple[int, int, int, int, int, int]
    nodes: List[Coord]
    node_set: Set[Coord]
    edges: Dict[Coord, List[Coord]]
    indoor: Set[Coord]
    outdoor: Set[Coord]
    floors: Dict[Coord, int]
    is_stair: Set[Coord]
    is_door: Set[Coord]
    fuel_load: Dict[Coord, float]
    clearance: Dict[Coord, int]
    floor_geometry: Dict[str, List[List[int]]]  # compact visual geometry per floor
    wall_geometry: Dict[str, List[List[int]]]
    stair_geometry: List[List[int]]
    door_geometry: List[List[int]]
    outdoor_grass: List[List[int]]

    def snap_node(
        self,
        target: Tuple[int, int, int],
        require_indoor: Optional[bool] = None,
        max_floor: Optional[int] = None,
    ) -> Coord:
        """Snap a target (x, y, z) to the nearest valid walkable node."""
        pool = self.nodes
        if require_indoor is True:
            pool = [n for n in pool if n in self.indoor]
        elif require_indoor is False:
            pool = [n for n in pool if n in self.outdoor]
        if max_floor is not None:
            filtered = [n for n in pool if self.floors[n] <= max_floor]
            if filtered:
                pool = filtered
        tx, ty, tz = target
        return min(pool, key=lambda n: abs(n[0] - tx) + 2 * abs(n[1] - ty) + abs(n[2] - tz))

    def geodesic_distances(
        self,
        targets: List[Coord],
        blocked: Optional[Set[Coord]] = None,
    ) -> Dict[Coord, float]:
        """Exact multi-source shortest-path distance (respecting walls & stairs)."""
        blocked = blocked or set()
        dist: Dict[Coord, float] = {}
        q = deque()
        for t in targets:
            if t in self.node_set and t not in blocked:
                dist[t] = 0.0
                q.append(t)
        while q:
            u = q.popleft()
            du = dist[u]
            for v in self.edges[u]:
                if v in blocked or v in dist:
                    continue
                # Slight extra cost for vertical stair traversal reflects real climbing effort
                step = 1.25 if v[1] != u[1] else 1.0
                dist[v] = du + step
                q.append(v)
        return dist

    def to_cache_dict(self) -> dict:
        return {
            "bounds": list(self.bounds),
            "nodes": [list(n) for n in self.nodes],
            "edges": {"%d,%d,%d" % k: [list(v) for v in vs] for k, vs in self.edges.items()},
            "indoor": [list(n) for n in sorted(self.indoor)],
            "is_stair": [list(n) for n in sorted(self.is_stair)],
            "is_door": [list(n) for n in sorted(self.is_door)],
            "fuel_load": {"%d,%d,%d" % k: round(v, 3) for k, v in self.fuel_load.items() if v > 0.15},
            "clearance": {"%d,%d,%d" % k: v for k, v in self.clearance.items()},
            "visual": {
                "floors": self.floor_geometry,
                "walls": self.wall_geometry,
                "stairs": self.stair_geometry,
                "doors": self.door_geometry,
                "outdoor_grass": self.outdoor_grass,
            },
        }

    @classmethod
    def from_cache_dict(cls, d: dict) -> "EvacuationWorld":
        nodes = [tuple(n) for n in d["nodes"]]
        node_set = set(nodes)
        edges = {tuple(map(int, k.split(","))): [tuple(v) for v in vs] for k, vs in d["edges"].items()}
        indoor = {tuple(n) for n in d["indoor"]}
        outdoor = node_set - indoor
        floors = {n: classify_floor(n[1], n in indoor) for n in nodes}
        is_stair = {tuple(n) for n in d["is_stair"]}
        is_door = {tuple(n) for n in d["is_door"]}
        fuel_raw = {tuple(map(int, k.split(","))): float(v) for k, v in d["fuel_load"].items()}
        fuel_load = {n: fuel_raw.get(n, 0.12) for n in nodes}
        clr_raw = {tuple(map(int, k.split(","))): int(v) for k, v in d["clearance"].items()}
        clearance = {n: clr_raw.get(n, 1) for n in nodes}
        vis = d["visual"]
        return cls(
            bounds=tuple(d["bounds"]),
            nodes=nodes,
            node_set=node_set,
            edges=edges,
            indoor=indoor,
            outdoor=outdoor,
            floors=floors,
            is_stair=is_stair,
            is_door=is_door,
            fuel_load=fuel_load,
            clearance=clearance,
            floor_geometry=vis["floors"],
            wall_geometry=vis["walls"],
            stair_geometry=vis["stairs"],
            door_geometry=vis["doors"],
            outdoor_grass=vis["outdoor_grass"],
        )


def build_evacuation_world(
    world_dir: Path,
    bounds: Tuple[int, int, int, int, int, int] = (0, 87, 0, 26, 0, 71),
) -> EvacuationWorld:
    """Parse Java 1.21 world and construct the primary connected EvacuationWorld."""
    blocks = read_blocks(world_dir, *bounds)
    xmin, xmax, ymin, ymax, zmin, zmax = bounds

    raw_nodes: Set[Coord] = set()
    for (x, y, z), block in blocks.items():
        if not is_open(block):
            b1 = blocks.get((x, y + 1, z), "minecraft:air")
            b2 = blocks.get((x, y + 2, z), "minecraft:air")
            if is_open(b1) and is_open(b2):
                raw_nodes.add((x, y + 1, z))

    # Build 4-connected + vertical step-up/down edges
    raw_edges: Dict[Coord, List[Coord]] = {}
    for x, y, z in raw_nodes:
        nbs = []
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for dy in (0, 1, -1):
                cand = (x + dx, y + dy, z + dz)
                if cand in raw_nodes:
                    # Stepping up requires headroom above current cell
                    if dy == 1 and not is_open(blocks.get((x, y + 2, z), "minecraft:air")):
                        continue
                    nbs.append(cand)
                    break
        raw_edges[(x, y, z)] = nbs

    # Keep the primary connected component (all 4 interior floors + courtyard campus; excludes unreachable roofs)
    visited: Set[Coord] = set()
    best_comp: List[Coord] = []
    for n in raw_nodes:
        if n in visited:
            continue
        comp = []
        q = deque([n])
        visited.add(n)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in raw_edges[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if len(comp) > len(best_comp):
            best_comp = comp

    nodes = sorted(best_comp)
    node_set = set(nodes)
    edges = {n: [v for v in raw_edges[n] if v in node_set] for n in nodes}

    # Classify indoor (solid roof above) vs outdoor (open sky)
    indoor: Set[Coord] = set()
    for x, y, z in nodes:
        roofed = any(
            (b := blocks.get((x, yy, z), "minecraft:air")) not in NON_ROOF and "leaves" not in b
            for yy in range(y + 2, ymax + 1)
        )
        if roofed or y > 5:
            indoor.add((x, y, z))
    outdoor = node_set - indoor
    floors = {n: classify_floor(n[1], n in indoor) for n in nodes}

    # Semantic tags & fuel load (how readily fire burns & spreads here)
    is_stair: Set[Coord] = set()
    is_door: Set[Coord] = set()
    fuel_load: Dict[Coord, float] = {}
    for x, y, z in nodes:
        below = blocks.get((x, y - 1, z), "minecraft:air")
        here = blocks.get((x, y, z), "minecraft:air")
        if "stairs" in below or any(v[1] != y for v in edges[(x, y, z)]):
            is_stair.add((x, y, z))
        if here.endswith("_door") or blocks.get((x, y + 1, z), "minecraft:air").endswith("_door"):
            is_door.add((x, y, z))
        # Check local fuel (floor + surrounding 1-block furniture/walls)
        fuel = 0.12  # baseline concrete/stone indoor conduction
        if is_combustible_block(below) or is_combustible_block(here):
            fuel = 0.95
        else:
            adj_comb = sum(
                1
                for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, -1, 0))
                if is_combustible_block(blocks.get((x + dx, y + dy, z + dz), "minecraft:air"))
            )
            if adj_comb > 0:
                fuel = min(0.85, 0.35 + 0.18 * adj_comb)
            elif (x, y, z) in outdoor:
                fuel = 0.05  # outdoor open air barely sustains fire spread
        fuel_load[(x, y, z)] = fuel

    # Corridor clearance: BFS distance from wall-adjacent cells (deg < 4)
    clearance: Dict[Coord, int] = {}
    cq = deque()
    for n in nodes:
        if len(edges[n]) < 4:
            clearance[n] = 1
            cq.append(n)
    while cq:
        u = cq.popleft()
        if clearance[u] >= 5:
            continue
        for v in edges[u]:
            if v not in clearance:
                clearance[v] = clearance[u] + 1
                cq.append(v)
    for n in nodes:
        clearance.setdefault(n, 5)

    # Compact visual geometry per floor for crisp 2.5D/3D web visualization
    floor_geometry: Dict[str, List[List[int]]] = {str(f): [] for f in range(5)}
    wall_geometry: Dict[str, List[List[int]]] = {str(f): [] for f in range(1, 5)}
    outdoor_grass: List[List[int]] = []

    for n in nodes:
        f = floors[n]
        floor_geometry[str(f)].append([n[0], n[1], n[2]])
        if f == 0 and blocks.get((n[0], n[1] - 1, n[2]), "") in ("minecraft:grass_block", "minecraft:moss_block"):
            outdoor_grass.append([n[0], n[1], n[2]])

    # Extract building walls at each floor's eye level (y=4, 9, 14, 19)
    floor_wall_y = {1: 4, 2: 9, 3: 14, 4: 19}
    for f, wy in floor_wall_y.items():
        pts = []
        for x in range(xmin, xmax + 1):
            for z in range(zmin, zmax + 1):
                b = blocks.get((x, wy, z), "minecraft:air")
                if not is_open(b) and "leaves" not in b:
                    # Only include walls adjacent to walkable or air space (boundary walls)
                    if any(
                        is_open(blocks.get((x + dx, wy, z + dz), "minecraft:air"))
                        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    ):
                        pts.append([x, wy, z])
        wall_geometry[str(f)] = pts

    stair_geometry = [[n[0], n[1], n[2]] for n in sorted(is_stair)]
    door_geometry = [[n[0], n[1], n[2]] for n in sorted(is_door)]

    return EvacuationWorld(
        bounds=bounds,
        nodes=nodes,
        node_set=node_set,
        edges=edges,
        indoor=indoor,
        outdoor=outdoor,
        floors=floors,
        is_stair=is_stair,
        is_door=is_door,
        fuel_load=fuel_load,
        clearance=clearance,
        floor_geometry=floor_geometry,
        wall_geometry=wall_geometry,
        stair_geometry=stair_geometry,
        door_geometry=door_geometry,
        outdoor_grass=outdoor_grass,
    )


def load_or_build_world(
    world_dir: Path,
    cache_path: Path,
    rebuild: bool = False,
) -> EvacuationWorld:
    if cache_path.exists() and not rebuild:
        return EvacuationWorld.from_cache_dict(json.loads(cache_path.read_text(encoding="utf-8")))
    world = build_evacuation_world(world_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(world.to_cache_dict(), ensure_ascii=False), encoding="utf-8")
    return world
