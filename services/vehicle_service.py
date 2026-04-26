from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class VehicleNodeService:
    vehicle_id: str
    capability: str

    def heartbeat(self) -> Dict[str, str]:
        return {"vehicle_id": self.vehicle_id, "capability": self.capability, "status": "ready"}
