"""
Streamlit web UI for Planning Agent.
Shows visible task decomposition — you see the plan before it's executed,
watch each task complete, and get a synthesized final answer.
"""

import datetime
import os
import re

import streamlit as st
from langchain_core.messages import HumanMessage

# ── LLM Config ────────────────────────────────────────────────────────────────

def get_model():
    """Connect to Ollama or Groq based on available secrets."""
    groq_key = os.getenv("GROQ_API_KEY") or st.secrets.get("GROQ_API_KEY")

    if groq_key:
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", api_key=groq_key)

    from langchain_ollama import ChatOllama
    base = os.getenv("OLLAMA_BASE_URL") or st.secrets.get("OLLAMA_BASE_URL", "http://localhost:11434")
    return ChatOllama(model="qwen3.5:9b", base_url=base, temperature=0.3)


# ── Tools ────────────────────────────────────────────────────────────────────

def _make_tools():
    from ddgs import DDGS
    from langchain_core.tools import tool

    @tool
    def web_search(query: str) -> str:
        """Search the web using DuckDuckGo."""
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
        """Read the contents of a text file."""
        try:
            with open(os.path.expanduser(path), "r", encoding="utf-8") as f:
                content = f.read()
            if len(content) > 5000:
                content = content[:5000] + "\n\n[... Truncated at 5000 chars ...]"
            return content
        except Exception as e:
            return f"Error reading {path}: {e}"

    return [web_search, calculator, file_read]


# ── Task Execution ───────────────────────────────────────────────────────────

def _execute_single_task(task_desc: str, context: str, model, tools) -> str:
    """Execute a single task through the ReAct agent."""
    from langgraph.prebuilt import create_react_agent

    agent = create_react_agent(model, tools)
    prompt = (
        f"Task: {task_desc}\n\n"
        f"Context from prior tasks:\n{context}\n\n"
        f"Execute this task and return the result."
    )
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    return result["messages"][-1].content


def _run_planner(goal: str, model, tools, progress_callback=None):
    """Decompose a goal into tasks and execute them, yielding status updates.

    Yields dicts: {"event": "plan", "tasks": [...]}, {"event": "task_start", "task_id": "..."},
                  {"event": "task_done", "task_id": "...", "result": "..."},
                  {"event": "done", "response": "..."}
    """
    # Step 1: decompose
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model="qwen3.5:9b", base_url=model.base_url, temperature=0.3)

    prompt = f"""You are a goal decomposition planner. Given a user goal, break it into
2–6 sub-tasks that can be executed independently. Each task should be a coherent,
self-contained unit of work.

RULES:
- Each task has: id, description, depends_on (list of task IDs it depends on)
- Only list a dependency if that task's output is needed
- Tasks with no dependencies can run in parallel
- Keep task descriptions concise (1–2 sentences)
- Output ONLY valid JSON array like: [{{"id": "task_0", "description": "...", "depends_on": []}}]
- No text before or after the JSON

Goal: "{goal}"

JSON:"""

    response = llm.invoke([HumanMessage(content=prompt)])
    text = response.content.strip()

    # Parse JSON
    import json, re as _re
    text_clean = text.strip()
    if text_clean.startswith("```"):
        lines = text_clean.split("\n")
        text_clean = "\n".join(lines[1:-1])
    try:
        data = json.loads(text_clean)
    except json.JSONDecodeError:
        match = _re.search(r'\[[\s\S]+]', text_clean)
        data = json.loads(match.group()) if match else []

    # Build task objects
    tasks = []
    task_map = {}
    for item in data:
        tid = item.get("id", f"task_{len(tasks)}")
        t = {"id": tid, "description": item.get("description", ""),
             "depends_on": item.get("depends_on", []),
             "status": "pending", "result": ""}
        tasks.append(t)
        task_map[tid] = t

    yield {"event": "plan", "tasks": tasks}

    # Step 2: execute in dependency order
    from concurrent.futures import ThreadPoolExecutor

    max_iterations = len(tasks) * 2  # safety limit
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        # Find a task that is pending and all dependencies are done
        ready_task = None
        for t in tasks:
            if t["status"] == "pending":
                deps_done = all(task_map[d]["status"] == "done" for d in t["depends_on"])
                if deps_done:
                    ready_task = t
                    break

        if ready_task is None:
            # No task is ready — either all done or deadlocked
            if all(t["status"] in ("done", "failed") for t in tasks):
                break
            # Check for tasks that are still pending but can't run
            pending = [t for t in tasks if t["status"] == "pending"]
            if pending:
                # Mark remaining as failed (circular deps or unmet conditions)
                for t in pending:
                    t["status"] = "failed"
                    t["result"] = "Could not resolve dependencies."
                break
            continue

        ready_task["status"] = "running"
        yield {"event": "task_start", "task_id": ready_task["id"]}

        # Build context from completed deps
        context = "\n".join(
            f"[{d}] {task_map[d]['result']}"
            for d in ready_task["depends_on"]
            if task_map[d]["result"]
        )

        try:
            result = _execute_single_task(ready_task["description"], context, model, tools)
            ready_task["result"] = result
            ready_task["status"] = "done"
        except Exception as e:
            ready_task["result"] = f"Failed: {e}"
            ready_task["status"] = "failed"

        yield {"event": "task_done", "task_id": ready_task["id"],
               "status": ready_task["status"], "result": ready_task["result"]}

    # Step 3: synthesize
    done_tasks = [t for t in tasks if t["status"] == "done"]
    task_results = "\n".join(
        f"[{t['id']}] {t['description']}\nResult: {t['result']}"
        for t in done_tasks
    )

    synth_prompt = f"""You are a research assistant. The user asked:

"{goal}"

You decomposed this into sub-tasks and executed them. Here are the results:

{task_results}

Write a clear, concise final answer that directly addresses the user's question.
Synthesize the findings — don't just list what each task did. Draw a conclusion.
"""

    synth_response = llm.invoke([HumanMessage(content=synth_prompt)])
    final_answer = synth_response.content.strip()

    yield {"event": "done", "response": final_answer, "tasks": tasks}


# ── Memory Helpers ────────────────────────────────────────────────────────────

def get_persist_dir():
    return os.getenv("CHROMA_PERSIST_DIR") or st.secrets.get(
        "CHROMA_PERSIST_DIR", "/tmp/chromadb-planning"
    )


def get_thread_collection(memory_store, thread_id):
    safe_name = f"thread_{abs(hash(thread_id)) % (10**12)}"
    return memory_store.get_or_create_collection(
        name=safe_name,
        metadata={"thread_id": thread_id},
    )


def load_history(memory_store, thread_id, limit=20):
    col = get_thread_collection(memory_store, thread_id)
    try:
        results = col.get(limit=limit, include=["documents", "metadatas"])
    except Exception:
        return []
    msgs = []
    for doc, meta in zip(results.get("documents", []), results.get("metadatas", [])):
        if ": " in doc:
            _, content = doc.split(": ", 1)
            msgs.append({"role": meta.get("role", "unknown"), "content": content})
    return msgs


def save_messages(memory_store, thread_id, user_msg, assistant_msg):
    col = get_thread_collection(memory_store, thread_id)
    ts = datetime.datetime.now().timestamp()
    ids = [f"{thread_id}_{ts:.0f}_0", f"{thread_id}_{ts:.0f}_1"]
    docs = [f"user: {user_msg}", f"assistant: {assistant_msg}"]
    metas = [
        {"role": "user", "timestamp": datetime.datetime.now().isoformat()},
        {"role": "assistant", "timestamp": datetime.datetime.now().isoformat()},
    ]
    col.add(ids=ids, documents=docs, metadatas=metas)


def clear_thread(memory_store, thread_id):
    col = get_thread_collection(memory_store, thread_id)
    all_items = col.get()
    if all_items.get("ids"):
        col.delete(ids=all_items["ids"])


# ── Streamlit UI ─────────────────────────────────────────────────────────────

st.set_page_config(page_title="Planning Agent", page_icon="🗺️")
st.title("🗺️ Planning Agent")
st.markdown(
    "Enter a complex goal. The agent decomposes it into sub-tasks, shows you the plan, "
    "executes each step, and synthesizes a final answer."
)

# Init memory store
if "memory_store" not in st.session_state:
    import chromadb
    persist_dir = get_persist_dir()
    os.makedirs(persist_dir, exist_ok=True)
    st.session_state.memory_store = chromadb.PersistentClient(path=persist_dir)

# Init model + tools
if "model" not in st.session_state:
    try:
        st.session_state.model = get_model()
        st.session_state.tools = _make_tools()
        st.success("Agent ready.")
    except Exception as e:
        st.error(f"LLM connection failed: {e}")
        st.stop()

# Thread selector
st.sidebar.title("Thread Settings")
thread_id = st.sidebar.text_input(
    "Thread ID", value=st.session_state.get("thread_id", "default")
)
if thread_id != st.session_state.get("thread_id"):
    st.session_state.thread_id = thread_id
    st.session_state.chat_history = []
    st.rerun()

# Message count
msg_count = 0
if st.session_state.get("thread_id"):
    try:
        col = get_thread_collection(st.session_state.memory_store, st.session_state.thread_id)
        msg_count = col.count()
    except Exception:
        msg_count = 0
st.sidebar.markdown(f"**Messages stored:** {msg_count}")

if st.sidebar.button("🗑️ Clear thread memory"):
    clear_thread(st.session_state.memory_store, st.session_state.thread_id)
    st.session_state.chat_history = []
    st.rerun()

# Chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
if prompt := st.chat_input("Enter a complex goal..."):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        plan_placeholder = st.empty()
        status_placeholder = st.empty()
        response_placeholder = st.empty()

        all_tasks = []
        final_response = ""

        for event in _run_planner(
            prompt, st.session_state.model, st.session_state.tools
        ):
            if event["event"] == "plan":
                all_tasks = event["tasks"]
                # Show plan
                plan_md = "**Plan:**\n"
                for t in all_tasks:
                    deps = f" ← depends on: {', '.join(t['depends_on'])}" if t['depends_on'] else ""
                    plan_md += f"- **`{t['id']}`** — {t['description']}{deps}\n"
                plan_placeholder.markdown(plan_md)
                status_placeholder.markdown("⏳ Executing tasks...")

            elif event["event"] == "task_start":
                status_placeholder.markdown(f"⚙️ Running: `{event['task_id']}`...")

            elif event["event"] == "task_done":
                t = next((x for x in all_tasks if x["id"] == event["task_id"]), None)
                if t:
                    t["status"] = event["status"]
                    t["result"] = event["result"]

                icon = "✅" if event["status"] == "done" else "❌"
                status_placeholder.markdown(
                    f"{icon} `{event['task_id']}` — {event['status']}\n\n"
                    + "⏳ Executing remaining tasks..."
                )

            elif event["event"] == "done":
                final_response = event["response"]
                status_placeholder.markdown("✅ All tasks complete.")
                response_placeholder.markdown(f"**Final Answer:**\n\n{final_response}")

        # Save to memory
        save_messages(
            st.session_state.memory_store,
            st.session_state.thread_id,
            prompt,
            final_response,
        )
        st.session_state.chat_history.append(
            {"role": "assistant", "content": final_response}
        )
