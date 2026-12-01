"""Earth observation target representation and procedural swath generator.

Models target priority, cloud occlusion probability, data volume, and effective value.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ImagingTarget:
    target_id: str
    latitude_deg: float
    longitude_deg: float
    priority: float            # 0.0 - 1.0 (scientific urgency)
    cloud_prob: float          # 0.0 - 1.0 (weather forecast)
    data_size_gb: float        # Required mass memory
    description: str

    @property
    def effective_value(self) -> float:
        """Effective expected scientific value discounted by cloud obscuration."""
        return self.priority * (1.0 - self.cloud_prob)


class TargetCatalog:
    """Generates and manages terrestrial observation targets along the satellite trajectory."""

    CITIES_AND_REGIONS = [
        ("Amazon Rainforest Canopy", -3.46, -62.21, 0.95),
        ("Tokyo Urban Thermal", 35.68, 139.76, 0.85),
        ("Sahara Solar Array", 23.41, 25.66, 0.65),
        ("Himalayan Glacial Flow", 28.59, 83.93, 0.92),
        ("Great Barrier Reef", -18.28, 147.70, 0.88),
        ("Suez Maritime Corridor", 30.58, 32.57, 0.90),
        ("San Francisco Bay", 37.77, -122.41, 0.80),
        ("Greenland Ice Sheet", 71.70, -42.60, 0.94),
        ("Atacama Desert Observatory", -24.62, -70.40, 0.70),
        ("Ganges Agricultural Basin", 25.31, 82.97, 0.82),
        ("Dubai Coastal Development", 25.20, 55.27, 0.75),
        ("Congo Basin Wetland", -0.78, 17.66, 0.89)
    ]

    @classmethod
    def generate_random_targets(cls, count: int = 40, seed: int = 42) -> list[ImagingTarget]:
        rng = random.Random(seed)
        targets = []
        for i in range(count):
            name, lat, lon, base_pri = rng.choice(cls.CITIES_AND_REGIONS)
            # Add small random spatial jitter around region
            target_lat = lat + rng.uniform(-3.0, 3.0)
            target_lon = lon + rng.uniform(-3.0, 3.0)
            priority = min(1.0, max(0.2, base_pri + rng.uniform(-0.15, 0.1)))
            cloud = rng.betavariate(2.0, 4.0) # beta distribution skewed toward low-to-medium cloud cover
            size = rng.uniform(6.0, 12.0)

            t = ImagingTarget(
                target_id=f"TGT-{i+1:03d}",
                latitude_deg=round(target_lat, 2),
                longitude_deg=round(target_lon, 2),
                priority=round(priority, 3),
                cloud_prob=round(cloud, 3),
                data_size_gb=round(size, 1),
                description=f"{name} #{i+1}"
            )
            targets.append(t)
        return targets
