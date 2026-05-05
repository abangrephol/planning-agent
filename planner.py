"""
TaskGraph — goal decomposition and execution engine.

Decomposes a complex user goal into a directed acyclic graph (DAG) of sub-tasks,
resolves dependencies, and executes tasks in dependency order.

Run:
  source .venv/bin/activate
  python planner.py
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, AIMessage
from langchain_ollama import ChatOllama


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class Task:
    """A single sub-task in the decomposition graph."""

    id: str
    description: str
    depends_on: list[str] = field(default_factory=list)
    status: str = "pending"   # pending | ready | running | done | failed
    result: str = ""


# ─── TaskGraph ────────────────────────────────────────────────────────────────

class TaskGraph:
    """Decomposes goals into a task DAG and executes them in dependency order.

    Usage:
        graph = TaskGraph()
        plan = graph.decompose("research AI agents and write a summary")
        results = graph.execute(plan)
        print(results)
    """

    def __init__(self, model_name: str = "qwen3.5:9b", base_url: str = "http://localhost:11434"):
        self.llm = ChatOllama(model=model_name, base_url=base_url, temperature=0.3)

    # ── Decomposition ──────────────────────────────────────────────────────

    def decompose(self, goal: str) -> list[Task]:
        """Break a goal into a list of Tasks with dependency edges.

        Returns a list of Task objects. The LLM generates task descriptions
        and IDs; we parse the output and build the Task list.
        """
        prompt = f"""You are a goal decomposition planner. Given a user goal, break it into
2–6 sub-tasks that can be executed independently. Each task should be a coherent,
self-contained unit of work.

RULES:
- Each task has: id, description, depends_on (list of task IDs it depends on)
- Only list a dependency if that task's output is needed
- Tasks with no dependencies can run in parallel
- Keep task descriptions concise (1–2 sentences)
- Output ONLY valid JSON. No text before or after the JSON.
- Format: [{"id":"task_0","description":"...","depends_on":[]},...]

Examples:
Goal: "search for AI news and save it to a file"
[{"id":"task_0","description":"Search the web for latest AI news","depends_on":[]},{"id":"task_1","description":"Save results to a text file","depends_on":["task_0"]}]

Goal: "compare Python vs Go and tell me which is faster"
[{"id":"task_0","description":"Research Python performance characteristics","depends_on":[]},{"id":"task_1","description":"Research Go performance characteristics","depends_on":[]},{"id":"task_2","description":"Compare and summarize findings","depends_on":["task_0","task_1"]}]

Goal: "{goal}"

JSON:"""

        response = self.llm.invoke([HumanMessage(content=prompt)])
        text = response.content.strip()

        # Try to extract JSON block
        json_text = self._extract_json(text)
        tasks = self._parse_tasks(json_text)
        return tasks

    def _extract_json(self, text: str) -> str:
        """Strip markdown fences if present."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])
        return text.strip()

    def _parse_tasks(self, json_text: str) -> list[Task]:
        """Parse JSON into a list of Task objects."""
        import json
        try:
            data = json.loads(json_text)
        except json.JSONDecodeError:
            # Fallback: try to find JSON array in text
            import re as _re
            match = _re.search(r'\[[\s\S]+]', json_text)
            if match:
                data = json.loads(match.group())
            else:
                return [Task(id="task_0", description=json_text, depends_on=[])]

        tasks = []
        for item in data:
            tasks.append(Task(
                id=item.get("id", f"task_{len(tasks)}"),
                description=item.get("description", ""),
                depends_on=item.get("depends_on", []),
            ))
        return tasks

    # ── Dependency Resolution ──────────────────────────────────────────────

    def _resolve_next(self, tasks: list[Task]) -> Task | None:
        """Find a task whose dependencies are all satisfied (status == 'done').

        Returns None if all tasks are done or no task is ready.
        """
        for task in tasks:
            if task.status == "pending":
                deps_done = all(
                    next((t for t in tasks if t.id == dep), None)
                    and next((t for t in tasks if t.id == dep), None).status == "done"
                    for dep in task.depends_on
                )
                if deps_done:
                    task.status = "ready"
                    return task
        return None

    # ── Single-Task Execution ───────────────────────────────────────────────

    def _execute_task(self, task: Task, context: str) -> str:
        """Execute a single task using the ReAct agent loop."""
        from langgraph.prebuilt import create_react_agent
        from langchain_core.tools import tool

        @tool
        def web_search(query: str) -> str:
            """Search the web using DuckDuckGo. Use for factual queries, current events, or anything requiring up-to-date information."""
            from ddgs import DDGS
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=5))
            if not results:
                return "No results found."
            return "\n".join(
                f"- {r['title']}: {r['body']} (URL: {r['href']})"
                for r in results
            )

        @tool
        def calculator(expression: str) -> str:
            """Evaluate a mathematical expression. Only handles safe arithmetic."""
            safe = re.sub(r"[^0-9+\-*/.()% ]", "", expression)
            try:
                result = eval(safe, {"__builtins__": {}}, {})
                return f"{expression} = {result}"
            except Exception as e:
                return f"Error: {e}"

        @tool
        def file_read(path: str) -> str:
            """Read the contents of a text file. Returns full content or an error message."""
            try:
                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()
            except Exception as e:
                return f"Error reading {path}: {e}"
            if len(content) > 5000:
                content = content[:5000] + f"\n\n[... Truncated at 5000 chars. Full: {len(content)} chars ...]"
            return content

        tools = [web_search, calculator, file_read]
        agent = create_react_agent(self.llm, tools)

        # Build context-aware prompt
        prompt = (
            f"Task: {task.description}\n\n"
            f"Context from prior tasks:\n{context}\n\n"
            f"Execute this task and return the result. Be specific and thorough."
        )

        result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
        return result["messages"][-1].content

    # ── Full Execution ─────────────────────────────────────────────────────

    def execute(self, tasks: list[Task], verbose: bool = False) -> list[Task]:
        """Execute all tasks in dependency order.

        Prints progress if verbose=True.
        Returns the list of tasks with results filled in.
        """
        task_map = {t.id: t for t in tasks}
        completed_results = {}   # task_id -> result string

        while True:
            next_task = self._resolve_next(tasks)
            if next_task is None:
                # Check if all done or everything is blocked
                if all(t.status in ("done", "failed") for t in tasks):
                    break
                # Deadlocked or all pending — nothing ready
                if verbose:
                    print("[planner] No tasks ready, but not all done. Possible circular dependency.")
                break

            next_task.status = "running"
            if verbose:
                print(f"[planner] Running: {next_task.id} — {next_task.description}")

            # Build context from completed dependencies
            context = "\n".join(
                f"[{dep_id}] {task_map[dep_id].result}"
                for dep_id in next_task.depends_on
                if task_map[dep_id].result
            )

            try:
                result = self._execute_task(next_task, context)
                next_task.result = result
                next_task.status = "done"
            except Exception as e:
                next_task.status = "failed"
                next_task.result = f"Task failed: {e}"
                if verbose:
                    print(f"[planner] Failed: {next_task.id} — {e}")

        return tasks

    # ── Formatting ─────────────────────────────────────────────────────────

    @staticmethod
    def plan_summary(tasks: list[Task]) -> str:
        """Render the task graph as a readable plan summary."""
        lines = ["**Plan:**"]
        for task in tasks:
            deps = f" (depends on: {', '.join(task.depends_on)})" if task.depends_on else ""
            lines.append(f"- [{task.id}] {task.description}{deps}")
        return "\n".join(lines)

    @staticmethod
    def results_summary(tasks: list[Task]) -> str:
        """Render task results as a readable summary."""
        lines = ["**Results:**"]
        for task in tasks:
            status_icon = {"done": "✅", "failed": "❌", "pending": "⏳", "ready": "🔲", "running": "⚙️"}.get(task.status, "?")
            summary = task.result[:200] + "..." if len(task.result) > 200 else task.result
            lines.append(f"**{status_icon} {task.id}** — {task.description}")
            lines.append(f"   {summary}\n")
        return "\n".join(lines)


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Planning Agent — Goal Decomposition Demo")
    print("Model: Ollama qwen3.5:9b")
    print("Type 'exit' to quit")
    print("=" * 60)

    planner = TaskGraph()

    while True:
        goal = input("\n📋 Enter a complex goal: ").strip()
        if goal.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if not goal:
            continue

        print("\n[Planner] Decomposing goal...")
        tasks = planner.decompose(goal)
        print(f"\n{planner.plan_summary(tasks)}\n")

        confirm = input("Execute this plan? [y/N]: ").strip().lower()
        if confirm != "y":
            print("Plan skipped.")
            continue

        print("\n[Planner] Executing...\n")
        planner.execute(tasks, verbose=True)

        print(f"\n{planner.results_summary(tasks)}")


if __name__ == "__main__":
    main()
