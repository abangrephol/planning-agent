# Planning Agent

> A tool-using agent that decomposes complex goals into executable sub-tasks, executes them with visible reasoning steps, and remembers the session.

**Demo:** [Live Streamlit →]()

**Repo:** [github.com/abangrephol/planning-agent →]()

---

## What This Project Demonstrates

**Goal decomposition with a task graph.**  
Complex queries ("research this topic AND write a summary AND save it") are broken into a directed acyclic graph of sub-tasks. Dependencies are resolved so independent tasks can run in parallel. Each step is visible in the UI — you see the plan before it's executed.

**Stack:**
- **LangGraph** — state machine for planner → executor loop
- **ChromaDB** — persistent conversation memory per thread
- **DuckDuckGo** — web search tool
- **Ollama (`qwen3.5:9b`)** — local LLM

---

## Architecture

```
User Query
    │
    ▼
┌─────────────┐
│   Planner   │ ← Decomposes goal into task graph
│   (LLM)     │   Returns: list of {id, description, depends_on}
└──────┬──────┘
       │ task graph
       ▼
┌──────────────────────────────────────┐
│         Executor Loop                │
│                                      │
│  while unblocked tasks remain:       │
│    → pick next unblocked task        │
│    → run ReAct agent on it           │
│    → mark complete, unblock dependents│
└──────────────┬───────────────────────┘
               │
               ▼
         Final Response
```

**Key design decision: DAG over linear chain.**  
A task graph (DAG) handles parallel sub-tasks naturally. If task B and C both depend only on A, they can run in sequence or be shown as parallel branches. This makes the visible plan richer than a simple numbered list.

---

## Running Locally

```bash
# 1. Start Ollama (in another terminal)
brew services start ollama   # macOS
# or: ollama serve

# 2. Clone and install
git clone https://github.com/abangrephol/planning-agent
cd planning-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. CLI demo
python agent.py

# 4. Streamlit web UI
streamlit run streamlit_app.py
```

---

## Key Decisions

| Decision | Why |
|----------|-----|
| Task graph (DAG) | Parallel sub-tasks are visible, not collapsed into sequential steps |
| Planner runs before any execution | User sees the plan first — builds trust and lets them catch errors |
| ChromaDB persistence | Task results persist across sessions — useful for long research tasks |
| Same tool set as memory-agent | web_search, calculator, file_read — proven tools, no new failure modes |

---

## Extend

- **Add more tools** — code execution, image generation, API calls
- **Streaming output** — stream task results as they complete, not all at once at the end
- **Checkpointing** — save partial task graph state so long-running plans survive restarts
- **Retry logic** — if a task fails, re-plan around it instead of failing the whole goal

---

## Files

```
planner.py          — TaskGraph class: decompose() and execute()
agent.py            — LangGraph state machine + CLI entry point
streamlit_app.py    — Web UI with visible task decomposition
memory.py           — ChromaDB memory (same as memory-agent)
requirements.txt    — Dependencies
```
