from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


def summarize_training_log(log_path: str | Path) -> Dict[str, object]:
    log_path = Path(log_path)
    if not log_path.exists():
        return {"exists": False, "rounds": 0}
    rounds = 0
    latest = {}
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            rounds += 1
            latest = payload
    return {"exists": True, "rounds": rounds, "latest": latest}
