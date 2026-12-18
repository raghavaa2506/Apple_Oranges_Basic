"""Create the compact final table from a completed agent_scores.json file."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


run_dir = Path(sys.argv[1])
rows = json.loads((run_dir / "agent_scores.json").read_text(encoding="utf-8"))
fields = ["repo_a", "repo_b", "embedding_method", "emb_combined", "agent_judgment"]
with (run_dir / "pairs.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
print(run_dir / "pairs.csv")
