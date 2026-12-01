"""Custom Evacuation Algorithms Extension Module.

See ``ALGORITHM_GUIDE.md`` in the repository root for the full integration manual,
available environment observations (``PlanContext``), reward/FED evaluation rules,
and complete examples (Heuristic / Social Force / RL / PyTorch policies).

Quick start — uncomment the template below and restart ``run_viewer.py``:
-------------------------------------------------------------------------
from typing import List
from evacuation.algorithms import EvacuationAlgorithm, PlanContext, register_algorithm
from evacuation.world import Coord


@register_algorithm
class MyCustomAlgorithm(EvacuationAlgorithm):
    algo_id = "my_custom_algo"
    display_name = "我的自定义算法"
    description = "自定义疏散寻路策略示例"
    color = "#a855f7"
    uses_crowd_field = True

    def plan(self, ctx: PlanContext) -> List[Coord]:
        # Return a path starting at ctx.start toward ctx.targets
        cur = ctx.start
        best_nb = min(
            ctx.world.edges[cur],
            key=lambda nb: (
                1e6 if ctx.hazard.is_lethal(nb, ctx.start_tick + 1) else
                ctx.potential_field.get(nb, 999.0)
                + 20.0 * ctx.hazard.get_heat(nb, ctx.start_tick + 1)
                + 8.0 * ctx.hazard.get_smoke(nb, ctx.start_tick + 1)
            ),
            default=cur,
        )
        return [cur, best_nb]
"""
from __future__ import annotations
