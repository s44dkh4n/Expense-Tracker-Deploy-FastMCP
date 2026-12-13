"""LangGraph agent that uses the Expense Tracker MCP server as its tools.

Destructive tools (edit_expense, delete_expense) pause the graph with interrupt() and only run
after a human approves. Run it in the terminal:

    python client/agent.py

or use the Streamlit UI in client/app.py. Configuration comes from environment variables
(see example.env at the repo root).
"""
import asyncio
import os
import sys
import uuid
from contextlib import AsyncExitStack
from datetime import date
from pathlib import Path
from typing import Annotated, TypedDict

import aiohttp
from dotenv import load_dotenv
from langchain_community.tools.ddg_search import DuckDuckGoSearchRun
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_tools import load_mcp_tools  # noqa: E402

CLIENT_DIR = Path(__file__).resolve().parent
load_dotenv(CLIENT_DIR.parent / ".env")  # the repo-root .env (copy example.env to create it)

# ---- Configuration (all from environment variables) ----
# gpt-oss-20b is the default: in testing, qwen/qwen3.8-27b on Groq often produced malformed tool calls
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# Used when the main model is rate-limited (Groq quotas are per model) or keeps failing tool calls
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")
EXPENSE_MCP_URL = os.getenv("EXPENSE_MCP_URL", "http://127.0.0.1:8000/mcp")
EXPENSE_MCP_TOKEN = os.getenv("EXPENSE_MCP_TOKEN")      # must match MCP_AUTH_TOKEN on the server
ALPHAVANTAGE_API_KEY = os.getenv("ALPHAVANTAGE_API_KEY")  # optional: enables the stock price tool
CHAT_DB_PATH = Path(os.getenv("CHAT_DB_PATH", str(CLIENT_DIR / "chats.db")))

# Tools that change data must be approved by a human before they run
APPROVAL_REQUIRED = {"delete_expense", "edit_expense"}


# ---- Local tools ----
@tool
async def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """Perform a basic arithmetic operation on two numbers. Supported operations: add, sub, mul, div."""
    ops = {
        "add": lambda a, b: a + b,
        "sub": lambda a, b: a - b,
        "mul": lambda a, b: a * b,
        "div": lambda a, b: a / b,
    }
    if operation not in ops:
        return {"error": f"Unsupported operation '{operation}'"}
    if operation == "div" and second_num == 0:
        return {"error": "Division by zero is not allowed"}
    return {"first_num": first_num, "second_num": second_num, "operation": operation,
            "result": ops[operation](first_num, second_num)}


@tool
async def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock price for a ticker symbol (e.g. 'AAPL', 'TSLA') using Alpha Vantage."""
    params = {"function": "GLOBAL_QUOTE", "symbol": symbol.strip().upper(), "apikey": ALPHAVANTAGE_API_KEY}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.get("https://www.alphavantage.co/query", params=params) as response:
                data = await response.json(content_type=None)
    except Exception as e:
        return {"error": f"Stock API request failed: {e}"}

    # Alpha Vantage returns HTTP 200 with a "Note"/"Information" message when rate-limited
    if "Note" in data or "Information" in data:
        return {"error": "Alpha Vantage rate limit reached", "detail": data.get("Note") or data.get("Information")}
    if not data.get("Global Quote"):
        return {"error": f"No quote found for symbol '{params['symbol']}'"}
    return data


_search = DuckDuckGoSearchRun(region="us-en")


@tool
async def web_search(query: str) -> str:
    """Search the web for current public information (news, facts, prices, people, companies)."""
    # The search backend sometimes times out; retry once, then report the problem instead of raising
    last_error = None
    for _ in range(2):
        try:
            return await _search.ainvoke(query)
        except Exception as e:
            last_error = e
    return f"Web search failed ({type(last_error).__name__}: {last_error}). Tell the user search is unavailable right now."


def base_tools() -> list:
    tools = [calculator, web_search]
    if ALPHAVANTAGE_API_KEY:
        tools.append(get_stock_price)
    return tools


def system_prompt() -> SystemMessage:
    return SystemMessage(content=(
        f"You are a personal finance assistant. Today's date is {date.today().isoformat()}.\n"
        "Tools:\n"
        "- Tools starting with 'expenses_': add, list, summarize, edit or delete the user's expenses. "
        "Use ISO dates (YYYY-MM-DD); 'today' means today's date above.\n"
        "- calculator: precise arithmetic (add, sub, mul, div).\n"
        "- web_search: current public information from the web.\n"
        "- get_stock_price (if available): stock quotes.\n"
        "When the user asks to edit or delete an expense, call the tool directly. Do NOT ask for confirmation "
        "in chat: the app automatically shows the user an Approve/Reject prompt before the tool runs. "
        "If a call is rejected, tell the user and do not retry it unless they ask again.\n"
        "Never invent expense data: always read it with the expense tools."
    ))


# ---- Graph ----
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def build_graph(tools: list) -> StateGraph:
    """Tool-calling loop: the model either answers or calls tools, whose results go back to the model."""
    def make_model(name: str):
        extra = {"reasoning_format": "hidden"} if name.startswith("qwen") else {}  # keep <think> text out
        # Few client-side retries: a per-day quota (429) won't clear by waiting a few seconds
        return ChatGroq(model=name, temperature=0.3, max_retries=3, max_tokens=1000, **extra).bind_tools(tools)

    model_names = [GROQ_MODEL] + ([GROQ_FALLBACK_MODEL] if GROQ_FALLBACK_MODEL and GROQ_FALLBACK_MODEL != GROQ_MODEL else [])
    models = [(name, make_model(name)) for name in model_names]

    async def chat_node(state: ChatState):
        messages = [system_prompt()] + state["messages"]
        last_problem = "tool"
        for name, model in models:
            # Groq rejects malformed tool calls with HTTP 400 "tool_use_failed": retry, then try the next model.
            # A 429 rate limit (e.g. the daily token quota) moves straight to the next model.
            for _ in range(2):
                try:
                    return {"messages": [await model.ainvoke(messages)]}
                except Exception as e:
                    text = str(e)
                    if "tool_use_failed" in text:
                        last_problem = "tool"
                        continue
                    if "rate_limit" in text or "429" in text:
                        last_problem = "quota"
                        print(f"[agent] {name} is rate-limited, trying the next model")
                        break
                    raise
        # Answer instead of raising, so a bad turn never crashes the chat or the Streamlit page
        reason = ("the AI service's usage limit has been reached; please try again later"
                  if last_problem == "quota" else "the model produced an invalid tool call; please try rephrasing it")
        return {"messages": [AIMessage(f"Sorry, I couldn't process that request: {reason}.")]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    # handle_tool_errors: an exception in any tool becomes an error message for the model instead of
    # crashing the turn (approval interrupts still pass through, they are not errors)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
    return graph


async def open_agent(stack: AsyncExitStack):
    """Connect to the MCP server and open the chat history DB; both stay open until `stack` closes.

    Returns (compiled_graph, tool_names). If the expense server is unreachable the agent still
    starts with its local tools and prints a warning.
    """
    CHAT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpointer = await stack.enter_async_context(AsyncSqliteSaver.from_conn_string(str(CHAT_DB_PATH)))
    servers = {"expenses": {"transport": EXPENSE_MCP_URL, "auth": EXPENSE_MCP_TOKEN}}
    mcp_tools = await load_mcp_tools(stack, servers, approval_required=APPROVAL_REQUIRED)
    tools = base_tools() + mcp_tools
    return build_graph(tools).compile(checkpointer=checkpointer), [t.name for t in tools]


def thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "metadata": {"thread_id": thread_id}}


async def pending_approval(graph, config) -> dict | None:
    """Return the interrupt payload if the graph is paused waiting for approval, else None."""
    state = await graph.aget_state(config)
    pending = [i for task in state.tasks for i in task.interrupts]
    return pending[0].value if pending else None


# ---- Terminal chat ----
async def main():
    async with AsyncExitStack() as stack:
        graph, tool_names = await open_agent(stack)
        print(f"Tools: {tool_names}")
        thread_id = os.getenv("CHAT_THREAD_ID") or f"cli-{uuid.uuid4()}"
        config = thread_config(thread_id)
        print(f"Thread: {thread_id}\nType a message (or 'exit').")

        while True:
            text = input("\nYou: ").strip()
            if text.lower() in ("exit", "quit"):
                break
            if not text:
                continue
            result = await graph.ainvoke({"messages": [HumanMessage(text)]}, config=config)
            while (request := await pending_approval(graph, config)) is not None:
                print(f"\n[APPROVAL NEEDED] {request.get('message', request)}")
                answer = input("Approve? [y/N]: ").strip().lower()
                result = await graph.ainvoke(Command(resume={"approved": answer in ("y", "yes")}), config=config)
            print("\nAssistant:", result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
