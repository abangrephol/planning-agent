# Development Notes

## Architecture

The agent is built in layers:

1. **memory.py** — ChromaDB persistence (imported directly from memory-agent, no changes)
2. **planner.py** — TaskGraph: decomposes a complex goal into a DAG of sub-tasks
3. **agent.py** — LangGraph state machine: planner → executor loop
4. **streamlit_app.py** — Web UI

## Key Patterns

- Task IDs are generated as `task_0`, `task_1`, etc. — stable across planner calls so dependency references resolve correctly
- Dependencies are resolved by topological sort — tasks with no unmet dependencies are marked `READY`
- The planner itself uses an LLM call with a structured prompt to generate the task graph
- All task results are stored in ChromaDB so they survive session restarts

## Testing

```bash
source .venv/bin/activate
python -c "from planner import TaskGraph; p = TaskGraph(); print(p.decompose('tell me about AI agents')); print('OK')"
```

## Ollama

Must be running: `ollama serve` or `brew services start ollama`  
Model: `qwen3.5:9b`  
Base URL: `http://localhost:11434`
