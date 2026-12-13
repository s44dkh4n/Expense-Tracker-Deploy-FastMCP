"""Streamlit chat UI for the expense agent.

    streamlit run client/app.py

The agent is async and keeps an open MCP connection, so it lives on one event loop running in a
background thread (created once per server process). Each chat turn is submitted to that loop.
"""
import asyncio
import threading
import uuid
from contextlib import AsyncExitStack

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from agent import EXPENSE_MCP_URL, open_agent, pending_approval, thread_config

st.set_page_config(page_title="Expense Agent", page_icon="💸")


@st.cache_resource(show_spinner="Connecting to the expense MCP server...")
def get_runtime():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True, name="agent-loop").start()
    stack = AsyncExitStack()  # keeps the MCP connection and chat DB open for the app's lifetime
    graph, tool_names = asyncio.run_coroutine_threadsafe(open_agent(stack), loop).result()
    # Return the stack too: if nothing references it, garbage collection closes the DB and MCP connections
    return loop, stack, graph, tool_names


loop, _stack, graph, tool_names = get_runtime()


def run(coro):
    """Run a coroutine on the agent's event loop and wait for the result."""
    return asyncio.run_coroutine_threadsafe(coro, loop).result()


# One conversation thread per browser tab, kept in the URL so a refresh reopens it
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = st.query_params.get("thread") or f"ui-{uuid.uuid4()}"
thread_id = st.session_state["thread_id"]
if st.query_params.get("thread") != thread_id:
    st.query_params["thread"] = thread_id
config = thread_config(thread_id)


def history() -> list[tuple[str, str]]:
    """Visible chat rebuilt from the checkpointer: user messages, assistant replies and tool use."""
    state = run(graph.aget_state(config))
    rows = []
    for msg in (state.values or {}).get("messages", []):
        if isinstance(msg, HumanMessage):
            rows.append(("user", msg.content))
        elif isinstance(msg, ToolMessage):
            rows.append(("tool", msg.name))
        elif isinstance(msg, AIMessage) and msg.content:
            rows.append(("assistant", msg.content))
    return rows


# ---- Sidebar ----
with st.sidebar:
    st.subheader("Expense Agent")
    expense_tools = [t for t in tool_names if t.startswith("expenses_")]
    if expense_tools:
        st.success(f"Connected to MCP server ({len(expense_tools)} expense tools)")
    else:
        st.error(f"Expense MCP server not reachable at {EXPENSE_MCP_URL}. Check EXPENSE_MCP_URL / EXPENSE_MCP_TOKEN.")
    st.caption("Tools: " + ", ".join(tool_names))
    st.caption(f"Thread: `{thread_id}`")
    if st.button("New chat"):
        st.session_state["thread_id"] = f"ui-{uuid.uuid4()}"
        st.rerun()

st.title("💸 Expense Agent")
st.caption("A LangGraph agent using the Expense Tracker MCP server. Edits and deletions need your approval.")

# ---- Conversation so far ----
for role, content in history():
    if role == "tool":
        st.caption(f"🔧 used `{content}`")
    else:
        with st.chat_message(role):
            st.markdown(content)

# ---- Pending approval (graph paused inside an edit/delete tool) ----
request = run(pending_approval(graph, config))
if request is not None:
    with st.chat_message("assistant"):
        st.warning(f"**Approval needed:** `{request.get('tool')}` with `{request.get('args')}`")
        approve, reject = st.columns(2)
        decision = None
        if approve.button("✅ Approve", use_container_width=True):
            decision = True
        if reject.button("❌ Reject", use_container_width=True):
            decision = False
        if decision is not None:
            with st.spinner("Continuing..."):
                run(graph.ainvoke(Command(resume={"approved": decision}), config=config))
            st.rerun()

# ---- New message ----
prompt = st.chat_input("e.g. Add 1200 for groceries today, or summarize my spending this month",
                       disabled=request is not None)
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.spinner("Thinking..."):
        run(graph.ainvoke({"messages": [HumanMessage(prompt)]}, config=config))
    st.rerun()
