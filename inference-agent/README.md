# Inference-only LangGraph agent

This starter creates an agent that **only runs inference**. It sends prompts to an OpenAI-compatible model endpoint and may call attached tools. It contains no training loop, optimizer, gradient calculation, or model-weight changes.

## What is included

- `src/agent.py` — explicit LangGraph tool-calling loop.
- `src/tools.py` — four read-only tools: calculator, knowledge search, file listing, and exact-file reader.
- `skills/` — reusable operating playbooks. The agent loads every `SKILL.md` in this folder at startup.
- `knowledge/` — put trusted `.txt` or `.md` reference files here.

## Setup (PowerShell)

```powershell
cd 'C:\Users\RISHA LAB\Documents\Codex\2026-12-06\ex\outputs\inference-agent'
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to select an inference server. For a local vLLM server, the defaults work. Start it separately, for example:

```powershell
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000
```

Run the agent:

```powershell
python -m src.agent "What does the knowledge base say, and what is 24 * 17?"
```

The agent is allowed to use its tools when useful. Add facts for it to cite to `knowledge/notes.md`.

## How the pieces fit

```text
User prompt → LangGraph agent → skill instructions → model inference
                              ↘ tools: calculator / read_knowledge
```

The skill specifies behavior; tools perform bounded operations. LangGraph decides whether to loop through tool calls or finish.
