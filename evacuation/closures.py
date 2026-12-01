"""Dynamic roadblock / stairwell closure manager and emergency broadcast bus.

Supports:
- 6 preset multi-floor stairwell shafts extracted from the real ``assets/a1``
  teaching building (one-click closure from frontend or LLM commander)
- Arbitrary user-placed custom closures (center coordinate + radius + floor + timing)
- Dynamic closure injection by the LLM Evacuation Commander mid-simulation
- Broadcast alert log delivered to all agents and rendered in the 3D replay UI
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from evacuation.world import Coord, EvacuationWorld


# Verified bounding boxes of the 6 primary multi-floor stairwells in assets/a1
PRESET_STAIRWELLS: List[dict] = [
    {
        "id": "STAIR_NW",
        "name": "西北楼梯间 (1F-4F)",
        "floors": [1, 2, 3, 4],
        "bbox": (0, 6, 4, 20, 2, 11),
        "center": (3, 10, 6),
        "adjacent_sensors": ["S_1F_NW", "S_1F_WN", "S_2F_NW"],
        "alternatives": ["STAIR_NC", "STAIR_SW"],
    },
    {
        "id": "STAIR_NC",
        "name": "北中主楼梯间 (1F-4F)",
        "floors": [1, 2, 3, 4],
        "bbox": (23, 32, 4, 20, 2, 11),
        "center": (28, 10, 6),
        "adjacent_sensors": ["S_1F_NC", "S_2F_NC", "S_3F_NC", "S_4F_NC"],
        "alternatives": ["STAIR_NW", "STAIR_NE"],
    },
    {
        "id": "STAIR_NE",
        "name": "东北楼梯间 (1F-4F)",
        "floors": [1, 2, 3, 4],
        "bbox": (62, 68, 4, 20, 8, 13),
        "center": (65, 10, 10),
        "adjacent_sensors": ["S_1F_NE", "S_2F_NE", "S_4F_NE"],
        "alternatives": ["STAIR_NC", "STAIR_SE"],
    },
    {
        "id": "STAIR_SW",
        "name": "西南楼梯间 (1F-3F)",
        "floors": [1, 2, 3],
        "bbox": (0, 6, 4, 16, 52, 60),
        "center": (3, 8, 56),
        "adjacent_sensors": ["S_1F_SW", "S_2F_SW", "S_1F_W"],
        "alternatives": ["STAIR_SC", "STAIR_NW"],
    },
    {
        "id": "STAIR_SC",
        "name": "南中楼梯间 (1F-3F)",
        "floors": [1, 2, 3],
        "bbox": (42, 49, 4, 16, 51, 57),
        "center": (45, 8, 54),
        "adjacent_sensors": ["S_1F_SC", "S_2F_SC", "S_3F_SC"],
        "alternatives": ["STAIR_SW", "STAIR_SE"],
    },
    {
        "id": "STAIR_SE",
        "name": "东南楼梯间 (1F-3F)",
        "floors": [1, 2, 3],
        "bbox": (71, 77, 4, 16, 56, 64),
        "center": (74, 8, 60),
        "adjacent_sensors": ["S_1F_SE", "S_2F_SE"],
        "alternatives": ["STAIR_SC", "STAIR_NE"],
    },
]

PRESET_BY_ID: Dict[str, dict] = {p["id"]: p for p in PRESET_STAIRWELLS}


def resolve_preset_cells(world: EvacuationWorld, preset_id: str) -> Set[Coord]:
    """Return all stairwell / vertical transition cells belonging to a preset stairwell."""
    spec = PRESET_BY_ID.get(preset_id)
    if not spec:
        return set()
    x0, x1, y0, y1, z0, z1 = spec["bbox"]
    cells = {
        n
        for n in world.nodes
        if x0 <= n[0] <= x1
        and y0 <= n[1] <= y1
        and z0 <= n[2] <= z1
        and (n in world.is_stair or any(v[1] != n[1] for v in world.edges[n]))
    }
    return cells


def resolve_custom_cells(
    world: EvacuationWorld,
    center: Coord,
    radius: int = 2,
    same_floor_only: bool = True,
) -> Set[Coord]:
    """Return walkable cells within ``radius`` (Manhattan XZ) around ``center``."""
    cx, cy, cz = center
    c_floor = world.floors.get(center)
    r = max(0, min(8, int(radius)))
    out: Set[Coord] = set()
    for n in world.nodes:
        if abs(n[0] - cx) + abs(n[2] - cz) <= r:
            if same_floor_only and c_floor is not None:
                if abs(n[1] - cy) <= 2 or world.floors[n] == c_floor:
                    out.add(n)
            elif abs(n[1] - cy) <= 4:
                out.add(n)
    return out


@dataclass
class ClosureZone:
    id: str
    name: str
    source: str  # "manual" | "llm_commander"
    kind: str    # "preset" | "custom"
    target_id: Optional[str]
    center: Coord
    radius: int
    start_tick: int
    end_tick: int
    reason: str
    cells: Set[Coord] = field(default_factory=set)

    def is_active(self, tick: int) -> bool:
        return self.start_tick <= tick <= self.end_tick

    def to_dict(self) -> dict:
        # Sample up to 90 representative cells for crisp 3D barricade visualization
        pts = sorted(self.cells)
        if len(pts) > 90:
            step = max(1, len(pts) // 90)
            pts = pts[::step]
        return {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "kind": self.kind,
            "target_id": self.target_id,
            "center": list(self.center),
            "radius": self.radius,
            "start_tick": self.start_tick,
            "end_tick": self.end_tick,
            "reason": self.reason,
            "cell_count": len(self.cells),
            "cells": [list(c) for c in pts],
        }


@dataclass
class BroadcastAlert:
    tick: int
    source: str  # "manual" | "llm_commander"
    message: str
    closure_ids: List[str] = field(default_factory=list)
    inferred_fires: List[dict] = field(default_factory=list)
    reasoning: str = ""

    def to_dict(self) -> dict:
        return {
            "tick": self.tick,
            "source": self.source,
            "message": self.message,
            "closure_ids": self.closure_ids,
            "inferred_fires": self.inferred_fires,
            "reasoning": self.reasoning,
        }


class ClosureManager:
    """Tracks manual + LLM-commanded closures and broadcasts across simulation ticks."""

    def __init__(self, world: EvacuationWorld, max_ticks: int = 210):
        self.world = world
        self.max_ticks = max_ticks
        self.zones: List[ClosureZone] = []
        self.broadcasts: List[BroadcastAlert] = []
        self._closed_targets: Set[str] = set()

    @staticmethod
    def preset_manifest() -> List[dict]:
        return [
            {
                "id": p["id"],
                "name": p["name"],
                "floors": p["floors"],
                "center": list(p["center"]),
                "adjacent_sensors": p["adjacent_sensors"],
                "alternatives": p["alternatives"],
            }
            for p in PRESET_STAIRWELLS
        ]

    def add_preset_closure(
        self,
        preset_id: str,
        start_tick: int = 0,
        end_tick: Optional[int] = None,
        source: str = "manual",
        reason: str = "人工封闭楼梯间",
        emit_broadcast: bool = True,
        broadcast_message: Optional[str] = None,
    ) -> Optional[ClosureZone]:
        if preset_id not in PRESET_BY_ID:
            return None
        if preset_id in self._closed_targets:
            return None
        spec = PRESET_BY_ID[preset_id]
        cells = resolve_preset_cells(self.world, preset_id)
        zone = ClosureZone(
            id=f"CL_{len(self.zones) + 1:02d}_{preset_id}",
            name=spec["name"],
            source=source,
            kind="preset",
            target_id=preset_id,
            center=tuple(spec["center"]),
            radius=3,
            start_tick=max(0, int(start_tick)),
            end_tick=self.max_ticks if end_tick is None else int(end_tick),
            reason=reason,
            cells=cells,
        )
        self.zones.append(zone)
        self._closed_targets.add(preset_id)

        if emit_broadcast:
            alts = " / ".join(PRESET_BY_ID[a]["name"] for a in spec["alternatives"] if a in PRESET_BY_ID)
            msg = broadcast_message or f"【封路广播】{spec['name']}因火情/管控已封闭禁止通行（原因：{reason}），请改走 {alts} 撤离！"
            self.broadcasts.append(
                BroadcastAlert(
                    tick=zone.start_tick,
                    source=source,
                    message=msg,
                    closure_ids=[zone.id],
                )
            )
        return zone

    def add_custom_closure(
        self,
        center: Coord,
        radius: int = 2,
        start_tick: int = 0,
        end_tick: Optional[int] = None,
        source: str = "manual",
        name: Optional[str] = None,
        reason: str = "人工设定封锁区",
        emit_broadcast: bool = True,
        broadcast_message: Optional[str] = None,
    ) -> ClosureZone:
        snapped = self.world.snap_node(center)
        cells = resolve_custom_cells(self.world, snapped, radius=radius, same_floor_only=True)
        fl = self.world.floors[snapped]
        zname = name or f"{fl}F封锁区 ({snapped[0]},{snapped[1]},{snapped[2]})"
        zone = ClosureZone(
            id=f"CL_{len(self.zones) + 1:02d}_CUSTOM",
            name=zname,
            source=source,
            kind="custom",
            target_id=None,
            center=snapped,
            radius=int(radius),
            start_tick=max(0, int(start_tick)),
            end_tick=self.max_ticks if end_tick is None else int(end_tick),
            reason=reason,
            cells=cells,
        )
        self.zones.append(zone)
        if emit_broadcast:
            msg = broadcast_message or f"【封路广播】{zname}（半径 {radius} 格）已封闭不可通行，请所有人员绕行！"
            self.broadcasts.append(
                BroadcastAlert(
                    tick=zone.start_tick,
                    source=source,
                    message=msg,
                    closure_ids=[zone.id],
                )
            )
        return zone

    def add_broadcast_only(self, alert: BroadcastAlert) -> None:
        self.broadcasts.append(alert)

    def closed_preset_ids(self) -> Set[str]:
        return set(self._closed_targets)

    def active_blocked_cells(self, tick: int) -> Set[Coord]:
        blocked: Set[Coord] = set()
        for z in self.zones:
            if z.is_active(tick):
                blocked.update(z.cells)
        return blocked

    def active_broadcasts_up_to(self, tick: int) -> List[dict]:
        return [b.to_dict() for b in self.broadcasts if b.tick <= tick]

    def load_manual_closures(self, closure_specs: Optional[List[dict]]) -> None:
        if not closure_specs:
            return
        for item in closure_specs:
            kind = item.get("kind", "preset" if item.get("target_id") else "custom")
            st = int(item.get("startTick", item.get("start_tick", 0)))
            et = item.get("endTick", item.get("end_tick"))
            reason = str(item.get("reason") or "前端手动封路")
            if kind == "preset" and item.get("target_id"):
                self.add_preset_closure(
                    preset_id=str(item["target_id"]),
                    start_tick=st,
                    end_tick=int(et) if et is not None else None,
                    source="manual",
                    reason=reason,
                    emit_broadcast=True,
                )
            elif item.get("center"):
                c = tuple(int(v) for v in item["center"])
                self.add_custom_closure(
                    center=c,
                    radius=int(item.get("radius", 2)),
                    start_tick=st,
                    end_tick=int(et) if et is not None else None,
                    source="manual",
                    name=item.get("name"),
                    reason=reason,
                    emit_broadcast=True,
                )

    def export_zones(self) -> List[dict]:
        return [z.to_dict() for z in self.zones]

    def export_broadcasts(self) -> List[dict]:
        return [b.to_dict() for b in sorted(self.broadcasts, key=lambda x: x.tick)]
