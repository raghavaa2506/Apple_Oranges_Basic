"""Bounded, read-only tools available to the inference agent."""

from __future__ import annotations

import ast
import operator
from pathlib import Path

from langchain_core.tools import tool


KNOWLEDGE_DIR = Path(__file__).resolve().parents[1] / "knowledge"
ALLOWED_KNOWLEDGE_SUFFIXES = {".md", ".txt"}

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node: ast.AST) -> int | float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    raise ValueError("Only arithmetic expressions with numbers are allowed.")


@tool
def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression, such as '(24 * 17) / 2'."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_evaluate(tree.body))
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError) as exc:
        return f"Calculation error: {exc}"


@tool
def read_knowledge(query: str) -> str:
    """Search trusted local Markdown/text notes and return matching excerpts with filenames."""
    terms = {term.lower() for term in query.split() if len(term) > 2}
    if not KNOWLEDGE_DIR.exists():
        return "Knowledge directory is empty."

    matches: list[str] = []
    for path in sorted(KNOWLEDGE_DIR.glob("*")):
        if path.suffix.lower() not in ALLOWED_KNOWLEDGE_SUFFIXES or not path.is_file():
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        if not terms or any(term in content.lower() for term in terms):
            excerpt = content[:2_000].strip()
            matches.append(f"SOURCE: {path.name}\n{excerpt}")
    return "\n\n---\n\n".join(matches[:5]) or "No matching local knowledge found."


@tool
def list_knowledge_files() -> str:
    """List the readable Markdown and text files available in the local knowledge base."""
    if not KNOWLEDGE_DIR.exists():
        return "Knowledge directory is empty."
    files = [
        f"{path.name} ({path.stat().st_size} bytes)"
        for path in sorted(KNOWLEDGE_DIR.iterdir())
        if path.is_file() and path.suffix.lower() in ALLOWED_KNOWLEDGE_SUFFIXES
    ]
    return "\n".join(files) if files else "No readable Markdown or text files found."


@tool
def read_knowledge_file(filename: str, max_chars: int = 6_000) -> str:
    """Read one named Markdown/text file from the local knowledge base, with its filename."""
    requested = Path(filename)
    if requested.name != filename or requested.suffix.lower() not in ALLOWED_KNOWLEDGE_SUFFIXES:
        return "Only a filename ending in .md or .txt is allowed."
    path = KNOWLEDGE_DIR / requested.name
    if not path.is_file():
        return f"Knowledge file not found: {requested.name}"
    limit = min(max(1, max_chars), 12_000)
    content = path.read_text(encoding="utf-8", errors="replace")[:limit]
    return f"SOURCE: {path.name}\n{content}"


TOOLS = [calculate, read_knowledge, list_knowledge_files, read_knowledge_file]
