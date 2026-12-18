"""Re-score pairs only when local-Qwen citations validate against retrieved units."""
from __future__ import annotations

import csv, json, re, sys
from pathlib import Path

from run_pilot import REPOS, collect, units, ask


def parse_json(text: str) -> dict | None:
    match = re.search(r"\{.*?\}", text, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def valid_verdict(claim: str, target: str, candidates: list[dict]) -> dict | None:
    ids = {u["uid"] for u in candidates}
    snippets = "\n\n".join(f"ID: {u['uid']}\nSOURCE: {u['source']}\nTEXT: {u['text'][:700]}" for u in candidates)
    prompt = f'''Assess whether repository B supports the capabilities described for repository A.

Repository A summary:
{claim[:1800]}

Repository B: {target}
Retrieved B evidence only:
{snippets}

Return ONLY JSON in this exact form:
{{"coverage": 0.0, "verdict": "supported|partial|not_found", "evidence_uid": "one exact ID above or null", "quote": "exact short quote from that ID or null", "reason": "one specific sentence"}}

Rules: Do not use general knowledge. `supported` or `partial` requires one exact evidence_uid above and an exact quote from it. If none supports the claim, use `not_found`, coverage 0, evidence_uid null, and quote null.'''
    for _ in range(3):
        result = parse_json(ask(prompt))
        if not result:
            continue
        verdict = result.get("verdict")
        evidence_uid = result.get("evidence_uid")
        quote = result.get("quote")
        reason = str(result.get("reason", "")).strip()
        if verdict not in {"supported", "partial", "not_found"} or len(reason) < 12 or reason.lower() in {"none", "one sentence"}:
            continue
        if verdict == "not_found":
            if evidence_uid is None and quote is None:
                return {"coverage": 0.0, "verdict": verdict, "evidence_uid": None, "quote": None, "reason": reason}
            continue
        if evidence_uid in ids and isinstance(quote, str) and quote.strip():
            coverage = 1.0 if verdict == "supported" else 0.5
            return {"coverage": coverage, "verdict": verdict, "evidence_uid": evidence_uid, "quote": quote[:200], "reason": reason}
    return None


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python validate_evidence.py <run-directory>")
    out = Path(sys.argv[1])
    rows = json.loads((out / "agent_scores.json").read_text(encoding="utf-8"))
    cards = json.loads((out / "repo_cards.json").read_text(encoding="utf-8"))
    unit_map = {repo: {u["uid"]: u for u in units(repo, collect(repo))} for repo in REPOS}
    validated = []
    for i, row in enumerate(rows, 1):
        a, b = row["repo_a"], row["repo_b"]
        matches = json.loads(row["top_matches"])
        a_candidates = [unit_map[a][m["a"]] for m in matches if m["a"] in unit_map[a]]
        b_candidates = [unit_map[b][m["b"]] for m in matches if m["b"] in unit_map[b]]
        print(f"{i}/{len(rows)} {a} ↔ {b}", flush=True)
        ab = valid_verdict(cards[a], b, b_candidates)
        ba = valid_verdict(cards[b], a, a_candidates)
        failures = int(ab is None) + int(ba is None)
        average = (ab["coverage"] + ba["coverage"]) / 2 if failures == 0 else None
        rating = None if average is None else (4 if average >= .75 else 3 if average >= .5 else 2 if average > 0 else 1)
        validated.append({
            "repo_a": a, "repo_b": b, "group_a": REPOS[a], "group_b": REPOS[b],
            "embedding_method": row["embedding_method"], "emb_combined": row["emb_combined"],
            "coverage_ab": None if ab is None else ab["coverage"], "coverage_ba": None if ba is None else ba["coverage"],
            "agent_rating": rating, "evidence_ab": json.dumps(ab), "evidence_ba": json.dumps(ba),
            "n_failed_items": failures,
        })
    (out / "evidence_validated_scores.json").write_text(json.dumps(validated, indent=2), encoding="utf-8")
    with (out / "evidence_validated_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, validated[0].keys()); writer.writeheader(); writer.writerows(validated)
    print(out / "evidence_validated_scores.csv")


if __name__ == "__main__":
    main()
