"""Explicit environment observation schema & decomposed reward function.

Defines:
1. ``AgentObservation``: The exact structured environmental data passed to the
   evacuation agent at each decision step (spatial topology, geodesic exit &
   assembly potential fields, real-time & lookahead fire/heat/smoke/visibility
   fields, social crowd density, and physiological FED/health state).
2. ``RewardConfig`` & ``evaluate_transition``: Fully decomposed, policy-shaping
   reward function that directly drives path planning and allows transparent
   post-hoc auditing of every decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from evacuation.hazard import HazardField
from evacuation.world import Coord, EvacuationWorld

# Agent evacuation phases
PHASE_TO_EXIT = "to_exit"
PHASE_TO_ASSEMBLY = "to_assembly"
PHASE_SAFE = "safe"
PHASE_INCAPACITATED = "incapacitated"


@dataclass
class RewardConfig:
    """Tunable weights for the decomposed evacuation reward function."""

    # Positive task milestones & potential-based progress shaping
    reach_exit_bonus: float = 120.0
    reach_assembly_bonus: float = 250.0
    progress_weight: float = 2.8  # potential shaping: w * (Phi(s) - Phi(s'))

    # Time & motion smoothness
    step_time_cost: float = -1.0
    wait_penalty: float = -1.2
    stair_effort_cost: float = -0.35
    turnback_penalty: float = -2.5

    # Environmental hazard penalties (nonlinear for high heat/smoke)
    heat_weight: float = -26.0
    smoke_weight: float = -9.5
    fire_margin_weight: float = -14.0  # safety buffer next to active flames
    low_clearance_smoke_weight: float = -3.0  # narrow corridor + smoke risk

    # Multi-agent social / crowd congestion penalties
    crowd_cell_weight: float = -5.5  # occupying same cell / tight queue
    crowd_local_weight: float = -1.8  # dense 1-hop neighborhood bottleneck

    # Lethal / incapacitation penalty
    lethal_penalty: float = -500.0

    # Physiological FED (Fractional Effective Dose) accumulation rates per tick
    fed_heat_rate: float = 0.09
    fed_smoke_rate: float = 0.032


@dataclass
class AgentObservation:
    """Explicit environmental data vector passed into the robot planner."""

    # 1. Self spatial & physiological state
    agent_id: str
    position: Coord
    prev_position: Optional[Coord]
    tick: int
    floor: int
    phase: str
    fed: float  # Fractional Effective Dose in [0, 1]; >= 1.0 means incapacitated

    # 2. Local architectural topology
    is_indoor: bool
    is_stair: bool
    is_door: bool
    corridor_clearance: int
    valid_neighbors: List[Coord]

    # 3. Geodesic potential fields (respecting real walls & stairs)
    dist_to_safe_exit: float
    dist_to_assembly: float
    active_exits_count: int

    # 4. Local hazard measurements (current tick)
    local_fire: float
    local_heat: float
    local_smoke: float
    local_visibility: float
    neighbor_max_fire: float

    # 5. Crowd density signals (0 in single-agent mode; active in crowd mode)
    cell_crowd: int = 0
    local_crowd_density: float = 0.0

    def to_summary_dict(self) -> dict:
        return {
            "pos": list(self.position),
            "floor": self.floor,
            "phase": self.phase,
            "hp": round(max(0.0, (1.0 - self.fed) * 100.0), 1),
            "clearance": self.corridor_clearance,
            "d_exit": round(self.dist_to_safe_exit, 1) if self.dist_to_safe_exit < 1e8 else None,
            "d_asm": round(self.dist_to_assembly, 1) if self.dist_to_assembly < 1e8 else None,
            "fire": round(self.local_fire, 2),
            "heat": round(self.local_heat, 2),
            "smoke": round(self.local_smoke, 2),
            "vis": round(self.local_visibility, 2),
            "crowd": self.cell_crowd,
        }


def build_observation(
    agent_id: str,
    position: Coord,
    prev_position: Optional[Coord],
    tick: int,
    phase: str,
    fed: float,
    world: EvacuationWorld,
    hazard: HazardField,
    exit_dist: Dict[Coord, float],
    assembly_dist: Dict[Coord, float],
    active_exits_count: int,
    crowd_cell_count: int = 0,
    crowd_local_density: float = 0.0,
) -> AgentObservation:
    """Assemble the structured environmental observation at a given (cell, tick)."""
    return AgentObservation(
        agent_id=agent_id,
        position=position,
        prev_position=prev_position,
        tick=tick,
        floor=world.floors[position],
        phase=phase,
        fed=fed,
        is_indoor=position in world.indoor,
        is_stair=position in world.is_stair,
        is_door=position in world.is_door,
        corridor_clearance=world.clearance[position],
        valid_neighbors=world.edges[position],
        dist_to_safe_exit=exit_dist.get(position, 1e9),
        dist_to_assembly=assembly_dist.get(position, 1e9),
        active_exits_count=active_exits_count,
        local_fire=hazard.get_fire(position, tick),
        local_heat=hazard.get_heat(position, tick),
        local_smoke=hazard.get_smoke(position, tick),
        local_visibility=hazard.get_visibility(position, tick),
        neighbor_max_fire=hazard.neighborhood_fire_pressure(position, tick),
        cell_crowd=crowd_cell_count,
        local_crowd_density=crowd_local_density,
    )


def compute_fed_increment(heat: float, smoke: float, cfg: RewardConfig) -> float:
    """Fractional Effective Dose increment from 1 tick of heat & smoke exposure."""
    heat_dose = cfg.fed_heat_rate * (heat ** 1.8) if heat > 0.15 else 0.0
    smoke_dose = cfg.fed_smoke_rate * (smoke ** 1.4) if smoke > 0.12 else 0.0
    return heat_dose + smoke_dose


def evaluate_transition(
    cur: Coord,
    nxt: Coord,
    prev: Optional[Coord],
    t_next: int,
    phase: str,
    reached_exit_now: bool,
    reached_assembly_now: bool,
    world: EvacuationWorld,
    hazard: HazardField,
    potential_field: Dict[Coord, float],
    cfg: RewardConfig,
    crowd_at_nxt: int = 0,
    local_crowd_at_nxt: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate exact decomposed reward for transition (cur -> nxt) arriving at t_next.

    Returns ``(total_reward, reward_breakdown_dict)``.
    """
    fire = hazard.get_fire(nxt, t_next)
    heat = hazard.get_heat(nxt, t_next)
    smoke = hazard.get_smoke(nxt, t_next)
    nb_fire = hazard.neighborhood_fire_pressure(nxt, t_next)

    if fire >= hazard.config.lethal_fire_threshold:
        terms = {"lethal": cfg.lethal_penalty}
        return cfg.lethal_penalty, terms

    d_cur = potential_field.get(cur, 999.0)
    d_nxt = potential_field.get(nxt, 999.0)
    progress = cfg.progress_weight * (d_cur - d_nxt) if (d_cur < 900 and d_nxt < 900) else 0.0

    r_time = cfg.step_time_cost
    r_wait = cfg.wait_penalty if nxt == cur else 0.0
    r_stair = cfg.stair_effort_cost if nxt[1] != cur[1] else 0.0
    r_turn = cfg.turnback_penalty if (prev is not None and nxt == prev and nxt != cur) else 0.0

    # Nonlinear thermal & smoke risk
    r_heat = cfg.heat_weight * (heat ** 1.5) if heat > 0.05 else 0.0
    r_smoke = cfg.smoke_weight * smoke if smoke > 0.04 else 0.0
    r_margin = cfg.fire_margin_weight * (nb_fire ** 1.6) if nb_fire > 0.25 else 0.0
    # Extra penalty for entering smoky narrow bottlenecks (clearance == 1)
    r_narrow = cfg.low_clearance_smoke_weight * smoke if (smoke > 0.25 and world.clearance[nxt] <= 1) else 0.0

    # Multi-agent congestion cost (strong in indoor bottlenecks, mild in open outdoor plazas)
    c_scale = 1.0 if nxt in world.indoor else 0.12
    r_crowd = (cfg.crowd_cell_weight * crowd_at_nxt + cfg.crowd_local_weight * local_crowd_at_nxt) * c_scale

    # Milestones
    r_milestone = 0.0
    if reached_exit_now:
        r_milestone += cfg.reach_exit_bonus
    if reached_assembly_now:
        r_milestone += cfg.reach_assembly_bonus

    terms = {
        "progress": round(progress, 3),
        "time": round(r_time + r_wait + r_stair, 3),
        "heat": round(r_heat, 3),
        "smoke": round(r_smoke + r_narrow, 3),
        "fire_margin": round(r_margin, 3),
        "crowd": round(r_crowd, 3),
        "turnback": round(r_turn, 3),
        "milestone": round(r_milestone, 3),
    }
    total = (
        progress
        + r_time
        + r_wait
        + r_stair
        + r_turn
        + r_heat
        + r_smoke
        + r_narrow
        + r_margin
        + r_crowd
        + r_milestone
    )
    return total, terms
