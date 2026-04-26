from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class RSURelayService:
    rsu_id: str = "rsu-0"

    def relay(self, payload: Dict[str, object]) -> Dict[str, object]:
        return {"rsu_id": self.rsu_id, "payload": payload, "relayed": True}
