"""Building 3D Temperature Sensor Network and LLM-readable vector serializer.

Places named physical temperature sensors across Floors 1–4 (stairwell lobbies,
corridor junctions, and main wings), samples realistic physical temperatures
(24 °C ambient up to ~680 °C near active flame) and rate-of-rise (dT/dt), and
produces:
1. An aligned numeric feature matrix ``[[temp_c, delta_t, smoke, alert_level], ...]``
   suitable for LLMs, ML models, or custom anomaly detectors.
2. A compact static spatial topology manifest mapping each sensor to its floor,
   zone name, 3D coordinates, and monitored stairwells/exits so an LLM can
   triangulate fire origins and issue accurate stairwell closures.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from evacuation.hazard import HazardField
from evacuation.world import Coord, EvacuationWorld

AMBIENT_TEMP_C = 24.0


@dataclass
class TemperatureSensor:
    id: str
    name: str
    zone: str
    floor: int
    position: Coord
    monitored_targets: List[str]  # Preset stairwell / exit IDs monitored by this sensor

    def to_manifest_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "zone": self.zone,
            "floor": self.floor,
            "pos": list(self.position),
            "monitors": self.monitored_targets,
        }


# Default 18-sensor layout covering all 4 floors, 6 major stairwells & key corridors
DEFAULT_SENSOR_SPECS: List[dict] = [
    # 1F (Ground Floor)
    {"id": "S_1F_NW", "name": "1F西北楼梯口", "zone": "1F西北翼", "floor": 1, "pos": (6, 3, 8), "monitors": ["STAIR_NW"]},
    {"id": "S_1F_WN", "name": "1F北西教室走廊", "zone": "1F北西教室", "floor": 1, "pos": (14, 4, 10), "monitors": ["STAIR_NW"]},
    {"id": "S_1F_NC", "name": "1F北中主大厅", "zone": "1F北中大厅", "floor": 1, "pos": (32, 3, 13), "monitors": ["STAIR_NC"]},
    {"id": "S_1F_NE", "name": "1F东北楼梯口", "zone": "1F东北翼", "floor": 1, "pos": (61, 3, 11), "monitors": ["STAIR_NE"]},
    {"id": "S_1F_W",  "name": "1F西翼中段", "zone": "1F西翼走廊", "floor": 1, "pos": (11, 3, 37), "monitors": ["STAIR_NW", "STAIR_SW"]},
    {"id": "S_1F_SW", "name": "1F西南楼梯口", "zone": "1F西南翼", "floor": 1, "pos": (8, 3, 56), "monitors": ["STAIR_SW"]},
    {"id": "S_1F_SC", "name": "1F南中主门厅", "zone": "1F南中门厅", "floor": 1, "pos": (46, 3, 55), "monitors": ["STAIR_SC"]},
    {"id": "S_1F_SE", "name": "1F东南楼梯口", "zone": "1F东南翼", "floor": 1, "pos": (71, 3, 60), "monitors": ["STAIR_SE"]},
    # 2F
    {"id": "S_2F_NW", "name": "2F西北楼梯口", "zone": "2F西北翼", "floor": 2, "pos": (7, 8, 8), "monitors": ["STAIR_NW"]},
    {"id": "S_2F_NC", "name": "2F北中主楼梯口", "zone": "2F北中走廊", "floor": 2, "pos": (29, 8, 11), "monitors": ["STAIR_NC"]},
    {"id": "S_2F_NE", "name": "2F东北楼梯口", "zone": "2F东北翼", "floor": 2, "pos": (62, 8, 11), "monitors": ["STAIR_NE"]},
    {"id": "S_2F_SW", "name": "2F西南楼梯口", "zone": "2F西南翼", "floor": 2, "pos": (8, 8, 56), "monitors": ["STAIR_SW"]},
    {"id": "S_2F_SC", "name": "2F南中教室走廊", "zone": "2F南中走廊", "floor": 2, "pos": (45, 9, 56), "monitors": ["STAIR_SC"]},
    {"id": "S_2F_SE", "name": "2F东南楼梯口", "zone": "2F东南翼", "floor": 2, "pos": (71, 8, 60), "monitors": ["STAIR_SE"]},
    # 3F
    {"id": "S_3F_NC", "name": "3F北中主楼梯口", "zone": "3F北中走廊", "floor": 3, "pos": (29, 13, 11), "monitors": ["STAIR_NC"]},
    {"id": "S_3F_SC", "name": "3F南中楼梯口", "zone": "3F南中走廊", "floor": 3, "pos": (46, 13, 56), "monitors": ["STAIR_SC"]},
    # 4F
    {"id": "S_4F_NC", "name": "4F北中主楼梯口", "zone": "4F北中走廊", "floor": 4, "pos": (29, 18, 11), "monitors": ["STAIR_NC"]},
    {"id": "S_4F_NE", "name": "4F东北楼梯口", "zone": "4F东北翼", "floor": 4, "pos": (62, 18, 11), "monitors": ["STAIR_NE"]},
]


def _alert_level(temp_c: float, delta_t: float, smoke: float) -> int:
    """Classify sensor urgency: 0=Normal, 1=Warning, 2=Severe, 3=Critical."""
    if temp_c >= 260.0 or smoke >= 0.65:
        return 3
    if temp_c >= 95.0 or delta_t >= 6.0 or smoke >= 0.35:
        return 2
    if temp_c >= 42.0 or delta_t >= 2.0 or smoke >= 0.14:
        return 1
    return 0


class SensorNetwork:
    """3D temperature sensor array with physical readout and LLM vector export."""

    VECTOR_SCHEMA = ["temp_c", "delta_t", "smoke", "alert_level"]

    def __init__(self, world: EvacuationWorld, custom_specs: Optional[List[dict]] = None):
        self.world = world
        specs = custom_specs if custom_specs else DEFAULT_SENSOR_SPECS
        self.sensors: List[TemperatureSensor] = []
        # Precompute small spatial sampling neighborhood (radius <= 6 indoor) for realistic thermal radiation pickup
        self._receptive_fields: Dict[str, List[Tuple[Coord, float]]] = {}

        indoor_by_floor: Dict[int, List[Coord]] = {}
        for n in world.indoor:
            indoor_by_floor.setdefault(world.floors[n], []).append(n)

        for spec in specs:
            raw_p = tuple(int(v) for v in spec["pos"])
            fl = int(spec.get("floor", 1))
            pool = indoor_by_floor.get(fl) or list(world.indoor)
            snapped = min(pool, key=lambda n: abs(n[0] - raw_p[0]) + abs(n[2] - raw_p[2]) + 2 * abs(n[1] - raw_p[1]))
            s = TemperatureSensor(
                id=str(spec["id"]),
                name=str(spec.get("name", spec["id"])),
                zone=str(spec.get("zone", "")),
                floor=world.floors[snapped],
                position=snapped,
                monitored_targets=list(spec.get("monitors", [])),
            )
            self.sensors.append(s)

            # Collect nearby walkable cells within radius 6 (same floor or 1 floor below for rising thermal plume)
            sx, sy, sz = snapped
            rf: List[Tuple[Coord, float]] = []
            for cand in world.indoor:
                dx = abs(cand[0] - sx)
                dz = abs(cand[2] - sz)
                dy = sy - cand[1]  # positive if cand is below sensor (hot plume rises!)
                if dx + dz <= 7 and -2 <= dy <= 6:
                    dist = (dx * dx + dz * dz + (0.6 * dy if dy > 0 else 1.5 * dy) ** 2) ** 0.5
                    if dist <= 6.5:
                        weight = 1.0 / (1.0 + 0.42 * dist * dist)
                        if dy >= 2:
                            weight *= 0.62  # buoyant plume from floor below
                        rf.append((cand, weight))
            self._receptive_fields[s.id] = rf

        self._prev_temps: Dict[str, float] = {s.id: AMBIENT_TEMP_C for s in self.sensors}

    def reset(self) -> None:
        self._prev_temps = {s.id: AMBIENT_TEMP_C for s in self.sensors}

    def topology_manifest(self) -> List[dict]:
        return [s.to_manifest_dict() for s in self.sensors]

    def sample(self, hazard: HazardField, tick: int) -> dict:
        """Sample all sensors at ``tick`` and build both human-readable readings & aligned LLM vectors."""
        t = hazard.clamp_t(tick)
        f_map = hazard.fire[t]
        h_map = hazard.heat[t]
        s_map = hazard.smoke[t]

        readings: List[dict] = []
        sensor_ids: List[str] = []
        feature_matrix: List[List[float]] = []
        normalized_vector: List[float] = []

        for s in self.sensors:
            max_fire = f_map.get(s.position, 0.0)
            weighted_heat = h_map.get(s.position, 0.0)
            weighted_smoke = s_map.get(s.position, 0.0)

            # Aggregate local thermal radiation & hot gas plume around the sensor
            for cell, w in self._receptive_fields[s.id]:
                fv = f_map.get(cell, 0.0)
                if fv * w > max_fire:
                    max_fire = fv * w
                hv = h_map.get(cell, 0.0)
                if hv * w > weighted_heat:
                    weighted_heat = hv * w
                sv = s_map.get(cell, 0.0)
                if sv * w > weighted_smoke:
                    weighted_smoke = sv * w

            # Convert [0, 1] physical intensity to °C (24°C ambient -> up to ~680°C direct flame)
            temp_c = AMBIENT_TEMP_C + 460.0 * (max_fire ** 1.15) + 170.0 * weighted_heat + 55.0 * weighted_smoke
            temp_c = round(min(720.0, temp_c), 1)
            prev_t = self._prev_temps.get(s.id, AMBIENT_TEMP_C)
            delta_t = round(temp_c - prev_t, 1)
            self._prev_temps[s.id] = temp_c

            smoke_r = round(min(1.0, weighted_smoke), 3)
            lvl = _alert_level(temp_c, delta_t, smoke_r)

            sensor_ids.append(s.id)
            feature_matrix.append([temp_c, delta_t, smoke_r, lvl])
            normalized_vector.extend([
                round(min(1.0, max(0.0, (temp_c - AMBIENT_TEMP_C) / 500.0)), 3),
                round(min(1.0, max(-1.0, delta_t / 40.0)), 3),
                smoke_r,
                round(lvl / 3.0, 2),
            ])
            readings.append({
                "id": s.id,
                "name": s.name,
                "zone": s.zone,
                "floor": s.floor,
                "pos": list(s.position),
                "monitors": s.monitored_targets,
                "temp_c": temp_c,
                "delta_t": delta_t,
                "smoke": smoke_r,
                "alert_level": lvl,
            })

        return {
            "t": tick,
            "vector_schema": list(self.VECTOR_SCHEMA),
            "sensor_ids": sensor_ids,
            "feature_matrix": feature_matrix,
            "normalized_vector": normalized_vector,
            "readings": readings,
        }

    def to_llm_payload(self, snapshot: dict) -> dict:
        """Compact, semantically aligned JSON payload tailored for LLM prompts."""
        anomalies = [
            {
                "id": r["id"],
                "zone": r["zone"],
                "floor": r["floor"],
                "pos": r["pos"],
                "monitors": r["monitors"],
                "temp_c": r["temp_c"],
                "delta_t": r["delta_t"],
                "smoke": r["smoke"],
                "alert": r["alert_level"],
            }
            for r in sorted(snapshot["readings"], key=lambda x: (-x["temp_c"], -x["delta_t"]))
            if r["alert_level"] >= 1 or r["temp_c"] >= 32.0
        ]
        return {
            "tick": snapshot["t"],
            "vector_schema": snapshot["vector_schema"],
            "sensor_ids": snapshot["sensor_ids"],
            "feature_matrix": snapshot["feature_matrix"],
            "anomalous_sensors_ranked": anomalies[:10],
        }
