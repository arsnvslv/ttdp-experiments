"""Method abstract base class — all retrieval+ordering methods implement this.

Same signature for all 5 methods, enables fair comparison in evaluation.
"""
from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod


@dataclasses.dataclass
class Route:
    """Output of any Method.solve() call."""
    poi_ids: list[int]            # real POI IDs (from pois.csv 'id')
    distance_m: float             # total walking distance
    prize: float                  # method-specific score (sum of retrieval scores)
    solve_time_sec: float = 0.0   # wall-clock total
    meta: dict = dataclasses.field(default_factory=dict)  # method-specific extras


class Method(ABC):
    """Abstract base for all itinerary planning methods."""

    name: str = "method"  # override in subclass

    @abstractmethod
    def solve(
        self,
        query_id: int,
        city_id: int,
        target_distance_m: float,
        target_n_pois: int,
        target_time_h: float,
    ) -> Route:
        """Plan a route satisfying the given constraints.

        Args:
            query_id: identifies the user request via DecompositionCache.
            city_id: which city POIs to use.
            target_distance_m: budget in meters.
            target_n_pois: how many POIs to include (most methods enforce this).
            target_time_h: equivalent walking time, computed by caller.

        Returns:
            Route with ordered POI IDs and metadata.
        """
        ...