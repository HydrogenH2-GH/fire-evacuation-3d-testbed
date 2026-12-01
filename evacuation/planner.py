"""Reference reward-driven space-time A* planner and single-agent runner.

Core example algorithm: **Reward-Driven Time-Stamped Space-Time A***
- Directly optimizes the decomposed transition reward defined in ``evacuation.reward``.
- Uses exact geodesic distance fields (respecting real 3D walls & staircases) as
  both potential-based reward shaping and an admissible A* heuristic.
- Supports two-stage evacuation: Indoor -> Safe Exterior Exit -> Outdoor Assembly.
- Dynamically re-plans whenever newly observed fire/smoke conditions degrade
  the planned route or block an exit.
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from evacuation.hazard import HazardField
from evacuation.reward import (
    PHASE_INCAPACITATED,
    PHASE_SAFE,
    PHASE_TO_ASSEMBLY,
    PHASE_TO_EXIT,
    RewardConfig,
    build_observation,
    compute_fed_increment,
    evaluate_transition,
)
from evacuation.world import Coord, EvacuationWorld


@dataclass
class SingleAgentResult:
    agent_id: str
    algorithm: str
    start: Coord
    final_phase: str
    evacuated_exit_tick: Optional[int]
    assembly_tick: Optional[int]
    total_ticks: int
    total_reward: float
    reward_breakdown: Dict[str, float]
    final_hp: float
    peak_heat: float
    peak_smoke: float
    cumulative_heat: float
    cumulative_smoke: float
    exit_used: Optional[Coord]
    assembly_used: Optional[Coord]
    trajectory: List[dict]
    replans: List[dict]
    compute_ms: float

    def to_dict(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "algorithm": self.algorithm,
            "start": list(self.start),
            "final_phase": self.final_phase,
            "evacuated_exit_tick": self.evacuated_exit_tick,
            "assembly_tick": self.assembly_tick,
            "total_ticks": self.total_ticks,
            "total_reward": round(self.total_reward, 2),
            "reward_breakdown": {k: round(v, 2) for k, v in self.reward_breakdown.items()},
            "final_hp": round(self.final_hp, 1),
            "peak_heat": round(self.peak_heat, 3),
            "peak_smoke": round(self.peak_smoke, 3),
            "cumulative_heat": round(self.cumulative_heat, 3),
            "cumulative_smoke": round(self.cumulative_smoke, 3),
            "exit_used": list(self.exit_used) if self.exit_used else None,
            "assembly_used": list(self.assembly_used) if self.assembly_used else None,
            "replans": self.replans,
            "compute_ms": round(self.compute_ms, 2),
            "trajectory": self.trajectory,
        }


def compute_safe_exits(
    exits: List[Coord],
    hazard: HazardField,
    t: int,
    lookahead: int = 12,
) -> List[Coord]:
    """Filter exits that are not engulfed in lethal fire now or in near lookahead."""
    safe = []
    for e in exits:
        if not any(hazard.is_lethal(e, t + dt) for dt in (0, min(lookahead, 6), lookahead)):
            safe.append(e)
    return safe if safe else list(exits)


class RewardDrivenPlanner:
    """Space-Time Reward-Maximizing A* directly driven by ``evaluate_transition``."""

    def __init__(
        self,
        world: EvacuationWorld,
        hazard: HazardField,
        cfg: RewardConfig = RewardConfig(),
        horizon: int = 140,
        max_expansions: int = 12000,
    ):
        self.world = world
        self.hazard = hazard
        self.cfg = cfg
        self.horizon = horizon
        self.max_expansions = max_expansions

    def plan(
        self,
        start: Coord,
        prev_pos: Optional[Coord],
        start_tick: int,
        targets: Set[Coord],
        potential_field: Dict[Coord, float],
        phase: str,
        crowd_field: Optional[Dict[int, Dict[Coord, int]]] = None,
        local_crowd_field: Optional[Dict[int, Dict[Coord, float]]] = None,
        blocked_cells: Optional[Set[Coord]] = None,
        local_vision_radius: Optional[int] = None,
    ) -> List[Coord]:
        """Find full-path reward-optimal trajectory from ``(start, start_tick)`` to ``targets``.

        Respects ``blocked_cells`` (manual roadblocks & LLM commander broadcasts) as
        hard impassable obstacles (except allowing an agent already standing inside a
        newly closed zone to step out of it). When ``local_vision_radius`` is set,
        only hazards within that Manhattan radius of ``start`` are perceived by the
        individual agent (forcing reliance on commander broadcasts for distant fires).
        """
        if start in targets:
            return [start]

        world = self.world
        hazard = self.hazard
        cfg = self.cfg
        edges = world.edges
        clearance = world.clearance
        fire_tables = hazard.fire
        heat_tables = hazard.heat
        smoke_tables = hazard.smoke
        lethal_thr = hazard.config.lethal_fire_threshold
        total_h_ticks = hazard.total_ticks
        max_t = min(start_tick + self.horizon, total_h_ticks)
        blocked = blocked_cells or set()
        start_in_blocked = start in blocked
        sx0, sy0, sz0 = start
        vis_r = local_vision_radius

        # Scalar weights matching evaluate_transition() in evacuation/reward.py
        w_time = -cfg.step_time_cost
        w_stair = -cfg.stair_effort_cost
        w_turn = -cfg.turnback_penalty
        w_heat = -cfg.heat_weight
        w_smoke = -cfg.smoke_weight
        w_margin = -cfg.fire_margin_weight
        w_narrow = -cfg.low_clearance_smoke_weight
        w_crowd = -cfg.crowd_cell_weight
        w_lcrowd = -cfg.crowd_local_weight
        h_weight = 1.05 * w_time

        h0 = potential_field.get(start, 0.0) * h_weight
        pq: List[Tuple[float, float, int, Coord, Optional[Coord]]] = [(h0, 0.0, start_tick, start, prev_pos)]
        best_g: Dict[Coord, float] = {start: 0.0}
        parent: Dict[Coord, Coord] = {}

        best_goal: Optional[Coord] = None
        best_progress_cell: Coord = start
        best_progress_h: float = potential_field.get(start, 999.0)

        expansions = 0
        while pq and expansions < self.max_expansions:
            _, g_val, t, cell, p_cell = heapq.heappop(pq)
            if g_val > best_g.get(cell, float("inf")) + 1e-9:
                continue
            expansions += 1

            if cell in targets:
                best_goal = cell
                break

            rem_h = potential_field.get(cell, 999.0)
            if rem_h < best_progress_h:
                best_progress_h = rem_h
                best_progress_cell = cell

            if t >= max_t:
                continue

            t_next = t + 1
            ct = t_next if t_next <= total_h_ticks else total_h_ticks
            f_map = fire_tables[ct]
            h_map = heat_tables[ct]
            s_map = smoke_tables[ct]
            c_map = crowd_field.get(t_next) if crowd_field else None
            lc_map = local_crowd_field.get(t_next) if local_crowd_field else None

            cy = cell[1]
            cell_is_blocked = cell in blocked
            for nxt in edges[cell]:
                # Hard roadblock constraint: cannot enter a closed stairwell/zone
                # (only agents already inside a newly closed zone may step through to exit it)
                if nxt in blocked and not (start_in_blocked and cell_is_blocked):
                    continue

                # If local_vision_radius is enabled, agent cannot perceive distant unseen fires
                can_see = (
                    vis_r is None
                    or (abs(nxt[0] - sx0) + abs(nxt[1] - sy0) + abs(nxt[2] - sz0) <= vis_r)
                )

                if can_see and f_map.get(nxt, 0.0) >= lethal_thr:
                    continue

                step_cost = w_time
                if nxt[1] != cy:
                    step_cost += w_stair
                if p_cell is not None and nxt == p_cell:
                    step_cost += w_turn

                if can_see:
                    heat = h_map.get(nxt, 0.0)
                    if heat > 0.05:
                        step_cost += w_heat * (heat ** 1.5)
                    smoke = s_map.get(nxt, 0.0)
                    if smoke > 0.04:
                        step_cost += w_smoke * smoke
                        if smoke > 0.25 and clearance[nxt] <= 1:
                            step_cost += w_narrow * smoke

                    if f_map:
                        nb_fire = f_map.get(nxt, 0.0)
                        for nn in edges[nxt]:
                            fv = f_map.get(nn, 0.0)
                            if fv > nb_fire:
                                nb_fire = fv
                        if nb_fire > 0.25:
                            step_cost += w_margin * (nb_fire ** 1.6)

                if c_map is not None:
                    cn = c_map.get(nxt, 0)
                    if cn:
                        c_scale = 1.0 if nxt in world.indoor else 0.12
                        step_cost += w_crowd * cn * c_scale
                if lc_map is not None:
                    lcn = lc_map.get(nxt, 0.0)
                    if lcn:
                        c_scale = 1.0 if nxt in world.indoor else 0.12
                        step_cost += w_lcrowd * lcn * c_scale

                cand_g = g_val + step_cost
                if cand_g < best_g.get(nxt, float("inf")):
                    best_g[nxt] = cand_g
                    parent[nxt] = cell
                    h_nxt = potential_field.get(nxt, 999.0) * h_weight
                    heapq.heappush(pq, (cand_g + h_nxt, cand_g, t_next, nxt, cell))

        end_cell = best_goal if best_goal is not None else best_progress_cell
        path = []
        cur_c = end_cell
        while cur_c in parent:
            path.append(cur_c)
            cur_c = parent[cur_c]
        path.append(start)
        path.reverse()
        return path


def run_single_agent_episode(
    agent_id: str,
    start: Coord,
    exits: List[Coord],
    assembly_points: List[Coord],
    world: EvacuationWorld,
    hazard: HazardField,
    cfg: RewardConfig = RewardConfig(),
    algorithm: str = "reward_driven",
    max_ticks: int = 210,
    replan_interval: int = 6,
) -> SingleAgentResult:
    """Simulate a single robot evacuating from ``start`` -> Exit -> Assembly Point."""
    from evacuation.algorithms import PlanContext, get_algorithm

    t0_wall = time.perf_counter()

    assembly_set = set(assembly_points)
    asm_dist = world.geodesic_distances(assembly_points)
    active_exits = compute_safe_exits(exits, hazard, 0)
    exit_set = set(active_exits)
    exit_dist = world.geodesic_distances(active_exits)

    algo_obj = get_algorithm(algorithm)

    cur = start
    prev: Optional[Coord] = None
    phase = PHASE_TO_ASSEMBLY if cur in world.outdoor else PHASE_TO_EXIT
    fed = 0.0
    total_reward = 0.0
    reward_totals: Dict[str, float] = {
        "progress": 0.0,
        "time": 0.0,
        "heat": 0.0,
        "smoke": 0.0,
        "fire_margin": 0.0,
        "crowd": 0.0,
        "turnback": 0.0,
        "milestone": 0.0,
        "lethal": 0.0,
    }

    evacuated_exit_tick: Optional[int] = 0 if phase == PHASE_TO_ASSEMBLY else None
    assembly_tick: Optional[int] = None
    exit_used: Optional[Coord] = None
    assembly_used: Optional[Coord] = None
    peak_heat = peak_smoke = cum_heat = cum_smoke = 0.0

    plan_path: List[Coord] = []
    plan_idx = 0
    replans: List[dict] = []
    trajectory: List[dict] = []

    def do_plan(tick: int, reason: str) -> None:
        nonlocal plan_path, plan_idx, active_exits, exit_set, exit_dist
        if phase == PHASE_TO_EXIT:
            new_safe = compute_safe_exits(exits, hazard, tick)
            if set(new_safe) != exit_set:
                active_exits = new_safe
                exit_set = set(active_exits)
                exit_dist = world.geodesic_distances(active_exits)
            targets = exit_set
            pfield = exit_dist
        else:
            targets = assembly_set
            pfield = asm_dist

        ctx = PlanContext(
            agent_id=agent_id,
            start=cur,
            prev_pos=prev,
            start_tick=tick,
            targets=targets,
            potential_field=pfield,
            phase=phase,
            world=world,
            hazard=hazard,
            reward_cfg=cfg,
            fed=fed,
        )
        plan_path = algo_obj.plan(ctx) or [cur]
        plan_idx = 0
        target_end = plan_path[-1] if plan_path else None
        replans.append({
            "tick": tick,
            "reason": reason,
            "pos": list(cur),
            "phase": phase,
            "planned_len": len(plan_path),
            "target": list(target_end) if target_end else None,
        })

    obs0 = build_observation(agent_id, cur, prev, 0, phase, fed, world, hazard, exit_dist, asm_dist, len(active_exits))
    trajectory.append({"t": 0, "obs": obs0.to_summary_dict(), "step_reward": 0.0, "cum_reward": 0.0, "terms": {}})
    do_plan(0, "initial_plan")

    for t in range(max_ticks):
        if phase in (PHASE_SAFE, PHASE_INCAPACITATED):
            break

        need_replan_reason: Optional[str] = None
        if plan_idx + 1 >= len(plan_path):
            need_replan_reason = "horizon_reached"
        else:
            look = plan_path[plan_idx + 1 : min(len(plan_path), plan_idx + 7)]
            for k, cell in enumerate(look, start=1):
                if hazard.is_lethal(cell, t + k):
                    need_replan_reason = "fire_blocked_path"
                    break
                if hazard.get_heat(cell, t + k) > 0.45 or hazard.get_smoke(cell, t + k) > 0.55:
                    need_replan_reason = "hazard_spike_ahead"
                    break
        if need_replan_reason is None and t > 0 and t % replan_interval == 0:
            need_replan_reason = "periodic_sensor_update"

        if need_replan_reason is not None:
            do_plan(t, need_replan_reason)

        nxt = plan_path[plan_idx + 1] if plan_idx + 1 < len(plan_path) else cur
        plan_idx += 1

        t_next = t + 1
        reached_exit_now = False
        reached_asm_now = False

        if phase == PHASE_TO_EXIT and (nxt in exit_set or nxt in world.outdoor):
            reached_exit_now = True
            evacuated_exit_tick = t_next
            exit_used = nxt
        if (phase == PHASE_TO_ASSEMBLY or reached_exit_now) and nxt in assembly_set:
            reached_asm_now = True
            assembly_tick = t_next
            assembly_used = nxt

        pfield = exit_dist if phase == PHASE_TO_EXIT else asm_dist
        step_r, terms = evaluate_transition(
            cur=cur,
            nxt=nxt,
            prev=prev,
            t_next=t_next,
            phase=phase,
            reached_exit_now=reached_exit_now,
            reached_assembly_now=reached_asm_now,
            world=world,
            hazard=hazard,
            potential_field=pfield,
            cfg=cfg,
        )

        h_val = hazard.get_heat(nxt, t_next)
        s_val = hazard.get_smoke(nxt, t_next)
        peak_heat = max(peak_heat, h_val)
        peak_smoke = max(peak_smoke, s_val)
        cum_heat += h_val
        cum_smoke += s_val

        if hazard.is_lethal(nxt, t_next):
            fed = 1.0
            phase = PHASE_INCAPACITATED
        else:
            fed = min(1.0, fed + compute_fed_increment(h_val, s_val, cfg))
            if fed >= 1.0:
                phase = PHASE_INCAPACITATED
                step_r += cfg.lethal_penalty
                terms["lethal"] = cfg.lethal_penalty
            elif reached_asm_now:
                phase = PHASE_SAFE
            elif reached_exit_now:
                phase = PHASE_TO_ASSEMBLY
                plan_path = []

        total_reward += step_r
        for k, v in terms.items():
            reward_totals[k] = reward_totals.get(k, 0.0) + v

        prev, cur = cur, nxt
        obs = build_observation(agent_id, cur, prev, t_next, phase, fed, world, hazard, exit_dist, asm_dist, len(active_exits))
        trajectory.append({
            "t": t_next,
            "obs": obs.to_summary_dict(),
            "step_reward": round(step_r, 3),
            "cum_reward": round(total_reward, 2),
            "terms": terms,
        })

    elapsed_ms = (time.perf_counter() - t0_wall) * 1000.0
    return SingleAgentResult(
        agent_id=agent_id,
        algorithm=algorithm,
        start=start,
        final_phase=phase,
        evacuated_exit_tick=evacuated_exit_tick,
        assembly_tick=assembly_tick,
        total_ticks=trajectory[-1]["t"],
        total_reward=total_reward,
        reward_breakdown=reward_totals,
        final_hp=max(0.0, (1.0 - fed) * 100.0),
        peak_heat=peak_heat,
        peak_smoke=peak_smoke,
        cumulative_heat=cum_heat,
        cumulative_smoke=cum_smoke,
        exit_used=exit_used,
        assembly_used=assembly_used,
        trajectory=trajectory,
        replans=replans,
        compute_ms=elapsed_ms,
    )
