"""
Planning Agent — LangGraph state machine with goal decomposition.

The agent takes a complex query, decomposes it into a task graph via the LLM,
executes each sub-task with a ReAct loop, and returns a synthesized response.

Run:
  source .venv/bin/activate
  python agent.py
"""

from langchain_core.messages import HumanMessage, AIMessage
from langchain_ollama import ChatOllama

from memory import ChromaMemory
from planner import TaskGraph, Task


# ─── Planning Agent ───────────────────────────────────────────────────────────

def build_planning_agent(thread_id: str = "default", persist_dir: str = None):
    """Build a planning agent with task decomposition.

    Args:
        thread_id: Unique identifier for this conversation thread.
        persist_dir: Where to store ChromaDB data (default: ~/.chromadb/planning-memory)
    """
    memory = ChromaMemory(persist_dir=persist_dir)
    model = ChatOllama(
        model="qwen3.5:9b",
        base_url="http://localhost:11434",
        temperature=0.3,
    )
    planner = TaskGraph(model_name="qwen3.5:9b", base_url="http://localhost:11434")

    return PlanningAgent(planner, memory, thread_id), planner


class PlanningAgent:
    """Wrapper that adds goal decomposition to a tool-use agent.

    On invoke():
        1. Load prior history from ChromaDB
        2. Run the planner to decompose the goal into sub-tasks
        3. Execute each task in dependency order
        4. Synthesize a final response from task results
        5. Save exchange to ChromaDB
    """

    def __init__(self, planner: TaskGraph, memory: ChromaMemory, thread_id: str):
        self.planner = planner
        self.memory = memory
        self.thread_id = thread_id

    def invoke(self, user_message: str) -> dict:
        """Run one planning turn.

        Returns a dict with:
          - response: final synthesized answer
          - tasks: list of Task objects with results
          - plan_summary: human-readable decomposition plan
        """
        # 1. Load prior history
        history = self.memory.get_history(self.thread_id, limit=20)

        # 2. Decompose the goal
        tasks = self.planner.decompose(user_message)
        plan_text = TaskGraph.plan_summary(tasks)

        # 3. Execute the task graph
        self.planner.execute(tasks, verbose=False)
        results_text = TaskGraph.results_summary(tasks)

        # 4. Synthesize a final response
        synthesis = self._synthesize(user_message, tasks)
        response_text = f"{plan_text}\n\n{results_text}\n\n**Final Answer:**\n{synthesis}"

        # 5. Save to memory
        self.memory.add_messages(
            self.thread_id,
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": response_text},
            ],
        )

        return {
            "response": response_text,
            "tasks": tasks,
            "plan_summary": plan_text,
        }

    def _synthesize(self, original_goal: str, tasks: list[Task]) -> str:
        """Synthesize a final answer from completed task results."""
        from langchain_ollama import ChatOllama

        model = ChatOllama(
            model="qwen3.5:9b",
            base_url="http://localhost:11434",
            temperature=0.3,
        )

        task_results = "\n".join(
            f"[{t.id}] {t.description}\nResult: {t.result}"
            for t in tasks if t.status == "done"
        )

        prompt = f"""You are a research assistant. The user asked:

"{original_goal}"

You decomposed this into sub-tasks and executed them. Here are the results:

{task_results}

Write a clear, concise final answer that directly addresses the user's question.
Synthesize the findings — don't just list what each task did. Draw a conclusion.
"""

        response = model.invoke([HumanMessage(content=prompt)])
        return response.content.strip()

    def clear_history(self):
        """Wipe memory for current thread_id."""
        self.memory.clear(self.thread_id)

    def history_count(self) -> int:
        """Number of messages stored for this thread."""
        return self.memory.count(self.thread_id)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Planning Agent — Goal Decomposition")
    print("Model: Ollama qwen3.5:9b | Memory: ChromaDB")
    print("Type 'exit' to quit | 'clear' to wipe memory")
    print("=" * 60)

    thread_id = input("\nThread ID [default]: ").strip() or "default"
    agent, planner = build_planning_agent(thread_id=thread_id)
    print(f"Ready. Prior messages: {agent.history_count()}")

    while True:
        user = input("\nYou: ").strip()
        if user.lower() in ("exit", "quit"):
            print("Goodbye!")
            break
        if user.lower() == "clear":
            agent.clear_history()
            print("Memory cleared.")
            continue

        print("\n[Planner] Decomposing goal...")
        result = agent.invoke(user)
        print(f"\n{result['response']}")
        print(f"\n[{agent.history_count()} messages in this thread]")


if __name__ == "__main__":
    main()
