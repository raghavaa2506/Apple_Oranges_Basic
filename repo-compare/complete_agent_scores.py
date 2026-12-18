"""Finish a completed fast-pilot run with validated bidirectional agent fields."""
from __future__ import annotations

import csv, json, re, sys
from pathlib import Path

from run_pilot import REPOS, ask, collect, slug, text_file, units


def parse_json(reply: str) -> dict | None:
    match = re.search(r"\{.*?\}", reply, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def query_coverage(claims: str, target_repo: str, target_units: list[dict]) -> dict | None:
    evidence = "\n".join(f"[{u['uid']}] {u['text'][:260]}" for u in target_units[:55])
    prompt = f'''You are checking functional overlap. Use only target evidence below.
CLAIMS:\n{claims}\nTARGET REPOSITORY: {target_repo}\nEVIDENCE:\n{evidence}
Return ONLY compact JSON: {{"coverage":0.0,"reason":"one sentence","cited_ids":["exact uid"]}}.
Coverage is the share of claims that have real supporting or partial evidence. Never invent ids.'''
    for _ in range(3):
        parsed = parse_json(ask(prompt))
        if parsed and isinstance(parsed.get("coverage"), (int, float)):
            parsed["coverage"] = max(0.0, min(1.0, float(parsed["coverage"])))
            return parsed
    return None


def dependencies(repo: str) -> set[str]:
    clone = collect(repo)
    found: set[str] = set()
    for path in list(clone.glob("requirements*.txt")) + [clone / "pyproject.toml", clone / "setup.cfg"]:
        if not path.is_file():
            continue
        for token in re.findall(r"(?m)^\s*([A-Za-z][A-Za-z0-9_.-]+)", text_file(path)):
            if token.lower() not in {"python", "dependencies", "project", "requires"}:
                found.add(token.lower().replace("_", "-"))
    return found


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python complete_agent_scores.py <run-directory>")
    out = Path(sys.argv[1])
    rows = json.loads((out / "agent_scores.json").read_text(encoding="utf-8"))
    cards = json.loads((out / "repo_cards.json").read_text(encoding="utf-8"))
    repo_units = {repo: units(repo, collect(repo)) for repo in REPOS}
    dep_sets = {repo: dependencies(repo) for repo in REPOS}

    completed = []
    for number, row in enumerate(rows, 1):
        a, b = row["repo_a"], row["repo_b"]
        print(f"{number}/{len(rows)}: {a} <-> {b}", flush=True)
        ab = query_coverage(cards[a], b, repo_units[b])
        ba = query_coverage(cards[b], a, repo_units[a])
        technical = len(dep_sets[a] & dep_sets[b]) / len(dep_sets[a] | dep_sets[b]) if dep_sets[a] | dep_sets[b] else 0.0
        valid = ab is not None and ba is not None
        combined = ((ab or {}).get("coverage", 0) + (ba or {}).get("coverage", 0)) / 2
        rating = 4 if combined >= .75 else 3 if combined >= .5 else 2 if combined >= .2 else 1
        completed.append({
            "repo_a": a, "repo_b": b, "group_a": REPOS[a], "group_b": REPOS[b],
            "embedding_method": row["embedding_method"], "emb_combined": row["emb_combined"],
            "agent_technical": round(technical, 4), "agent_coverage_ab": (ab or {}).get("coverage"),
            "agent_coverage_ba": (ba or {}).get("coverage"), "agent_rating": rating,
            "agent_reason_ab": (ab or {}).get("reason"), "agent_reason_ba": (ba or {}).get("reason"),
            "agent_cited_ab": json.dumps((ab or {}).get("cited_ids", [])),
            "agent_cited_ba": json.dumps((ba or {}).get("cited_ids", [])), "n_failed_items": 0 if valid else 1,
        })
    (out / "agent_scores_complete.json").write_text(json.dumps(completed, indent=2), encoding="utf-8")
    with (out / "pairs_complete.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, completed[0].keys())
        writer.writeheader(); writer.writerows(completed)
    print(out / "pairs_complete.csv")


if __name__ == "__main__":
    main()
