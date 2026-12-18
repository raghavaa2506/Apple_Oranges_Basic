"""Run a local, inference-only LangGraph agent with tools and a skill."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Annotated, TypedDict
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from .tools import TOOLS


ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "skills"


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def load_skill() -> str:
    skill_files = sorted(SKILLS_DIR.glob("*/SKILL.md"))
    if not skill_files:
        raise FileNotFoundError(f"No skill files found under {SKILLS_DIR}")
    return "\n\n---\n\n".join(
        path.read_text(encoding="utf-8") for path in skill_files
    )


def build_agent():
    """Build the graph. This only invokes an existing model; it never trains one."""
    load_dotenv(ROOT / ".env")
    model = ChatOpenAI(
        model=os.environ["MODEL_NAME"],
        base_url=os.environ["OPENAI_BASE_URL"],
        api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        temperature=float(os.environ.get("TEMPERATURE", "0")),
    ).bind_tools(TOOLS)
    system = SystemMessage(content=load_skill())
    tool_map = {tool.name: tool for tool in TOOLS}

    def recover_text_tool_call(message: AIMessage) -> AIMessage:
        """Accept a valid JSON tool request when a small model emits it as text.

        Some locally served instruction models produce a fenced JSON object instead
        of an OpenAI-compatible ``tool_calls`` field. This fallback keeps the
        agent usable without granting it any extra tools or permissions.
        """
        if message.tool_calls or not isinstance(message.content, str):
            return message
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", message.content, re.DOTALL)
        if not match:
            return message
        try:
            request = json.loads(match.group(1))
            name = request["name"]
            args = request.get("arguments", request.get("args", {}))
            if name not in tool_map or not isinstance(args, dict):
                return message
        except (json.JSONDecodeError, KeyError, TypeError):
            return message
        return AIMessage(
            content="",
            tool_calls=[{"name": name, "args": args, "id": f"fallback_{uuid4().hex}"}],
        )

    def call_model(state: AgentState) -> dict:
        response = model.invoke([system, *state["messages"]])
        return {"messages": [recover_text_tool_call(response)]}

    def call_tools(state: AgentState) -> dict:
        response = state["messages"][-1]
        if not isinstance(response, AIMessage):
            raise TypeError("Expected an AI tool-call message.")
        results = []
        for call in response.tool_calls:
            tool = tool_map.get(call["name"])
            content = tool.invoke(call["args"]) if tool else f"Unknown tool: {call['name']}"
            results.append(ToolMessage(content=str(content), tool_call_id=call["id"]))
        return {"messages": results}

    def route(state: AgentState) -> str:
        latest = state["messages"][-1]
        return "tools" if isinstance(latest, AIMessage) and latest.tool_calls else "done"

    graph = StateGraph(AgentState)
    graph.add_node("model", call_model)
    graph.add_node("tools", call_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"tools": "tools", "done": END})
    graph.add_edge("tools", "model")
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the inference-only agent.")
    parser.add_argument("prompt", help="Question or task for the agent")
    args = parser.parse_args()
    result = build_agent().invoke({"messages": [HumanMessage(content=args.prompt)]})
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
