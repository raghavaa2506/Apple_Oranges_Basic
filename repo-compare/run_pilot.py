"""Local, reproducible 10-repository comparison pilot (inference only)."""
from __future__ import annotations

import ast, csv, hashlib, itertools, json, os, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "outputs"
REPOS = {
    "celery/celery": "task_queue", "rq/rq": "task_queue", "Bogdanp/dramatiq": "task_queue",
    "pallets/flask": "web_framework", "bottlepy/bottle": "web_framework", "falconry/falcon": "web_framework",
    "pallets/click": "cli", "fastapi/typer": "cli", "google/python-fire": "cli", "psf/requests": "hard_negative",
}

def slug(repo: str) -> str: return repo.replace("/", "__")
def run(*cmd: str, cwd: Path | None = None) -> None: subprocess.run(cmd, cwd=cwd, check=True)

def collect(repo: str) -> Path:
    target = RAW / slug(repo) / "clone"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        run("git", "clone", "--depth", "1", f"https://github.com/{repo}.git", str(target))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=target, text=True).strip()
    (target.parent / "meta.json").write_text(json.dumps({"repo": repo, "sha": sha, "crawl_date": datetime.now(timezone.utc).isoformat()}, indent=2))
    return target

def text_file(path: Path) -> str:
    try: return path.read_text(encoding="utf-8", errors="replace")
    except OSError: return ""

def units(repo: str, clone: Path) -> list[dict]:
    result: list[dict] = []
    readmes = list(clone.glob("README*"))
    for file in readmes[:1]:
        for i, part in enumerate(re.split(r"(?m)^#{1,3} ", text_file(file))):
            if part.strip(): result.append({"uid": f"{repo}:readme:{i}", "type": "readme", "text": part[:2500], "source": file.name})
    for file in list(clone.rglob("*.py"))[:500]:
        relative = file.relative_to(clone).as_posix()
        if any(x in relative for x in ("/tests/", "/migrations/", "/vendor/")): continue
        source = text_file(file)
        if len(source.splitlines()) > 3000: continue
        try: tree = ast.parse(source)
        except SyntaxError: continue
        lines = source.splitlines()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                excerpt = "\n".join(lines[node.lineno - 1 : min(getattr(node, "end_lineno", node.lineno), node.lineno + 40)])
                result.append({"uid": f"{repo}:code:{relative}:{node.lineno}", "type": "code", "text": excerpt[:2500], "source": f"{relative}:L{node.lineno}"})
    return result[:800]

def score_embeddings(all_units: dict[str, list[dict]], out: Path) -> list[dict]:
    """Fast deterministic lexical embedding fallback; no model weights required."""
    def embed(text: str, dimensions: int = 2048) -> np.ndarray:
        vector = np.zeros(dimensions, dtype=np.float32)
        for token in re.findall(r"[A-Za-z_][A-Za-z_0-9]{1,}", text.lower()):
            index = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % dimensions
            vector[index] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector
    vectors = {}
    for repo, rows in all_units.items():
        print("Embedding", repo, flush=True)
        vectors[repo] = np.vstack([embed(r["text"]) for r in rows])
    results=[]
    for a, b in itertools.combinations(REPOS, 2):
        matrix = vectors[a] @ vectors[b].T
        best_a, best_b = matrix.max(axis=1), matrix.max(axis=0)
        top = np.argpartition(matrix.ravel(), -5)[-5:]
        matches=[]
        for idx in top[np.argsort(matrix.ravel()[top])[::-1]]:
            i,j=np.unravel_index(idx, matrix.shape); matches.append({"a":all_units[a][i]["uid"],"b":all_units[b][j]["uid"],"score":round(float(matrix[i,j]),4)})
        results.append({"repo_a":a,"repo_b":b,"embedding_method":"hashing_2048_lexical_fallback","emb_combined":round(float((best_a.mean()+best_b.mean())/2),4),"top_matches":json.dumps(matches)})
    with (out/"embed_scores.csv").open("w",newline="",encoding="utf-8") as f: csv.DictWriter(f,fieldnames=results[0].keys()).writeheader(); csv.DictWriter(f,fieldnames=results[0].keys()).writerows(results)
    return results

def ask(prompt: str) -> str:
    """Use curl.exe for the local OpenAI-compatible server.

    This avoids a Windows socket-policy conflict observed with the Python client.
    """
    base = os.getenv("OPENAI_BASE_URL", "http://localhost:8000/v1").rstrip("/")
    body = json.dumps({"model": "Qwen/Qwen2.5-Coder-7B-Instruct", "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 700})
    completed = subprocess.run(["curl.exe", "-sS", "--fail", "--max-time", "180", "-X", "POST", f"{base}/chat/completions", "-H", "Content-Type: application/json", "-d", body], capture_output=True, text=True, check=True)
    return json.loads(completed.stdout)["choices"][0]["message"]["content"]

def agent_scores(all_units: dict[str,list[dict]], emb: list[dict], out: Path) -> list[dict]:
    cards={}
    for repo, rows in all_units.items():
        evidence="\n".join(f"[{r['uid']}] {r['text'][:350]}" for r in rows[:45])
        cards[repo]=ask(f"Profile this Python project using only supplied evidence. Give purpose plus 5 concrete capabilities; cite ids.\nREPO:{repo}\n{evidence}")
    (out/"repo_cards.json").write_text(json.dumps(cards,indent=2),encoding="utf-8")
    results=[]
    for pair in emb:
        a,b=pair["repo_a"],pair["repo_b"]
        evidence="\n".join(f"[{r['uid']}] {r['text'][:280]}" for r in all_units[b][:55])
        print("Agent judging", a, "vs", b, flush=True)
        verdict=ask(f"Compare repo A to repo B. Use only B evidence. Return exactly JSON with rating (1-4), coverage_ab (0-1), reason, and cited_ids. Do not claim support without an id.\nA CARD:\n{cards[a]}\nB:{b}\nB EVIDENCE:\n{evidence}")
        pair["agent_judgment"]=verdict
    with (out/"agent_scores.json").open("w",encoding="utf-8") as f: json.dump(emb,f,indent=2)
    return emb

def main() -> None:
    run_id=datetime.now().strftime("%Y%m%dT%H%M%SZ"); out=OUT/run_id; out.mkdir(parents=True)
    all_units={}
    for repo in REPOS:
        print("Collecting",repo,flush=True); all_units[repo]=units(repo,collect(repo))
    (out/"manifest.json").write_text(json.dumps({r:len(u) for r,u in all_units.items()},indent=2))
    emb=score_embeddings(all_units,out)
    agent_scores(all_units,emb,out)
    with (out/"pairs.csv").open("w",newline="",encoding="utf-8") as f:
        fields=["repo_a","repo_b","embedding_method","emb_combined","agent_judgment"]
        w=csv.DictWriter(f,fields,extrasaction="ignore")
        w.writeheader()
        w.writerows(emb)
    print(out)
if __name__=="__main__": main()
