"""Physically-inspired 3D fire, thermal radiation, smoke, and visibility engine.

Models:
- Fuel-dependent flame growth & propagation on the 3D building graph
- Buoyancy-driven upward spread of smoke and heat through stairwells (dy > 0)
- Thermal radiation halo around active flames
- Smoke advection, diffusion, outdoor venting (fast dissipation outdoors), and visibility drop
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from evacuation.world import Coord, EvacuationWorld


@dataclass
class FireIgnition:
    name: str
    position: Coord
    start_tick: int = 0
    initial_intensity: float = 0.85


@dataclass
class HazardConfig:
    total_ticks: int = 160
    base_fire_spread: float = 0.085
    fuel_spread_boost: float = 0.22
    upward_buoyancy_fire: float = 1.45
    downward_fire_factor: float = 0.40
    fire_growth_rate: float = 0.14
    smoke_emission: float = 0.34
    smoke_diffusion: float = 0.22
    smoke_upward_boost: float = 2.1
    smoke_indoor_retention: float = 0.92
    smoke_outdoor_retention: float = 0.35
    lethal_fire_threshold: float = 0.78


class HazardField:
    """Precomputed time-indexed 3D hazard fields (fire, heat, smoke, visibility)."""

    def __init__(
        self,
        world: EvacuationWorld,
        ignitions: List[FireIgnition],
        config: HazardConfig = HazardConfig(),
    ):
        self.world = world
        self.ignitions = ignitions
        self.config = config
        self.total_ticks = config.total_ticks

        # Sparse dictionaries per tick: only store non-negligible (>0.02) cells for speed & memory
        self.fire: List[Dict[Coord, float]] = []
        self.heat: List[Dict[Coord, float]] = []
        self.smoke: List[Dict[Coord, float]] = []
        self.blocked_exits_at: List[Set[Coord]] = []

        self._simulate()

    def _simulate(self) -> None:
        cfg = self.config
        edges = self.world.edges
        indoor = self.world.indoor
        fuel = self.world.fuel_load

        # Precompute vertical shaft couplings (stairs & stairwell openings transmit smoke/heat up faster)
        cur_fire: Dict[Coord, float] = {}
        cur_smoke: Dict[Coord, float] = {}

        for t in range(self.total_ticks + 1):
            # Trigger scheduled ignitions
            for ig in self.ignitions:
                if t == ig.start_tick:
                    cur_fire[ig.position] = max(cur_fire.get(ig.position, 0.0), ig.initial_intensity)
                    cur_smoke[ig.position] = max(cur_smoke.get(ig.position, 0.0), 0.55)

            # Compute thermal radiation field from active fire (direct flame + 1-hop & 2-hop radiation)
            cur_heat: Dict[Coord, float] = {}
            for cell, fval in cur_fire.items():
                cur_heat[cell] = max(cur_heat.get(cell, 0.0), min(1.0, fval))
                for nb in edges[cell]:
                    rad1 = fval * (0.62 if nb[1] >= cell[1] else 0.42)
                    if rad1 > cur_heat.get(nb, 0.0):
                        cur_heat[nb] = min(1.0, rad1)
                    if fval >= 0.65:
                        for nb2 in edges[nb]:
                            if nb2 == cell:
                                continue
                            rad2 = fval * 0.28
                            if rad2 > cur_heat.get(nb2, 0.0):
                                cur_heat[nb2] = min(1.0, rad2)

            self.fire.append(dict(cur_fire))
            self.heat.append(cur_heat)
            self.smoke.append(dict(cur_smoke))

            if t == self.total_ticks:
                break

            # Advance fire state
            next_fire: Dict[Coord, float] = {}
            for cell, fval in cur_fire.items():
                # Local fire intensifies up to fuel-dependent cap
                cap = 1.0 if cell in indoor else 0.55
                grown = min(cap, fval + cfg.fire_growth_rate * (0.4 + fuel.get(cell, 0.15)))
                next_fire[cell] = max(next_fire.get(cell, 0.0), grown)

                # Spread to neighbors once sufficiently intense
                if fval >= 0.45:
                    for nb in edges[cell]:
                        # Outdoor open plaza resists flame engulfment
                        nb_fuel = fuel.get(nb, 0.12)
                        if nb not in indoor:
                            nb_fuel *= 0.25
                        dy = nb[1] - cell[1]
                        buoy = cfg.upward_buoyancy_fire if dy > 0 else (cfg.downward_fire_factor if dy < 0 else 1.0)
                        delta = (cfg.base_fire_spread + cfg.fuel_spread_boost * nb_fuel) * fval * buoy
                        # Keep fire realistic (spreads progressively, doesn't teleport across the entire campus)
                        if delta > 0.025:
                            prev = max(cur_fire.get(nb, 0.0), next_fire.get(nb, 0.0))
                            next_fire[nb] = min(1.0 if nb in indoor else 0.45, prev + delta)

            # Advance smoke state (emission + buoyant diffusion + outdoor venting)
            next_smoke: Dict[Coord, float] = {}
            # 1. Retain & diffuse existing smoke
            for cell, sval in cur_smoke.items():
                if sval < 0.03:
                    continue
                ret = cfg.smoke_indoor_retention if cell in indoor else cfg.smoke_outdoor_retention
                kept = sval * ret * (1.0 - cfg.smoke_diffusion)
                next_smoke[cell] = min(1.0, next_smoke.get(cell, 0.0) + kept)
                nbs = edges[cell]
                if not nbs:
                    continue
                # Weight upward neighbors much higher due to hot smoke buoyancy
                weights = [cfg.smoke_upward_boost if nb[1] > cell[1] else (0.45 if nb[1] < cell[1] else 1.0) for nb in nbs]
                wsum = sum(weights)
                diffused = sval * ret * cfg.smoke_diffusion
                for nb, w in zip(nbs, weights):
                    add = diffused * (w / wsum)
                    if nb not in indoor:
                        add *= 0.45
                    if add >= 0.015:
                        next_smoke[nb] = min(1.0, next_smoke.get(nb, 0.0) + add)

            # 2. Emit fresh smoke from active flames (including vertical chimney plume into stair/above cell)
            for cell, fval in cur_fire.items():
                emit = cfg.smoke_emission * fval
                next_smoke[cell] = min(1.0, next_smoke.get(cell, 0.0) + emit)
                for nb in edges[cell]:
                    factor = 0.65 if nb[1] > cell[1] else 0.35
                    if nb not in indoor:
                        factor *= 0.4
                    next_smoke[nb] = min(1.0, next_smoke.get(nb, 0.0) + emit * factor)

            cur_fire = {k: v for k, v in next_fire.items() if v >= 0.05}
            cur_smoke = {k: v for k, v in next_smoke.items() if v >= 0.04}

    def clamp_t(self, t: int) -> int:
        return max(0, min(self.total_ticks, t))

    def get_fire(self, cell: Coord, t: int) -> float:
        return self.fire[self.clamp_t(t)].get(cell, 0.0)

    def get_heat(self, cell: Coord, t: int) -> float:
        return self.heat[self.clamp_t(t)].get(cell, 0.0)

    def get_smoke(self, cell: Coord, t: int) -> float:
        return self.smoke[self.clamp_t(t)].get(cell, 0.0)

    def get_visibility(self, cell: Coord, t: int) -> float:
        return max(0.15, 1.0 - 0.85 * self.get_smoke(cell, t))

    def is_lethal(self, cell: Coord, t: int) -> bool:
        return self.get_fire(cell, t) >= self.config.lethal_fire_threshold

    def neighborhood_fire_pressure(self, cell: Coord, t: int) -> float:
        """Maximum fire intensity among direct walkable neighbors (safety margin signal)."""
        fmap = self.fire[self.clamp_t(t)]
        best = fmap.get(cell, 0.0)
        for nb in self.world.edges[cell]:
            v = fmap.get(nb, 0.0)
            if v > best:
                best = v
        return best

    def export_compact_frames(self, max_tick: int, step: int = 1) -> List[dict]:
        """Export sparse fire & smoke grids per frame for visualization & MC replay."""
        frames = []
        end_t = min(max_tick, self.total_ticks)
        for t in range(0, end_t + 1, step):
            f_list = [[c[0], c[1], c[2], round(v, 2)] for c, v in self.fire[t].items() if v >= 0.15]
            s_list = [[c[0], c[1], c[2], round(v, 2)] for c, v in self.smoke[t].items() if v >= 0.12]
            frames.append({"t": t, "fire": f_list, "smoke": s_list})
        return frames
