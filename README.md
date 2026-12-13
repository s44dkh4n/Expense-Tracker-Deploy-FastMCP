# Expense Tracker: MCP Server + LangGraph Agent

A remote **Model Context Protocol (MCP)** server for tracking expenses, backed by PostgreSQL, plus a **LangGraph agent** that uses it as its tools, with human approval before any edit or deletion.

```
.
├── ExpenseTrackerRemote.py   # MCP server (FastMCP, HTTP, bearer-token auth, PostgreSQL)
├── client/
│   ├── agent.py              # LangGraph tool-calling agent (terminal chat)
│   ├── app.py                # Streamlit chat UI with Approve / Reject for edits and deletes
│   └── mcp_tools.py          # Adapter: MCP tools -> LangChain tools, with interrupt() approvals
├── requirements.txt
└── example.env
```

## MCP server

Five tools: `add_expense`, `list_expense` (paged), `summarize_expense` (totals per category), `edit_expense`, `delete_expense`.

- Async PostgreSQL connection pool (`asyncpg`) with fully parameterized SQL
- Bearer-token authentication when `MCP_AUTH_TOKEN` is set
- Advisory lock so several instances starting together don't race on schema creation
- Money stored as `NUMERIC(12, 2)`; timezone-aware dates converted to UTC

## LangGraph agent

- Loads the server's tools at startup through `client/mcp_tools.py` (built on `fastmcp.Client`)
- `edit_expense` and `delete_expense` call LangGraph's `interrupt()`, so the graph pauses until a human approves or rejects. A rejected call is reported back to the model instead of running.
- Extra local tools: calculator, web search, and stock quotes (when `ALPHAVANTAGE_API_KEY` is set)
- Conversation history persisted in SQLite (`AsyncSqliteSaver`), one thread per chat

## Setup

```bash
pip install -r requirements.txt
cp example.env .env   # then fill in the values
```

## Run

1. **Start the server** (it reads `DATABASE_URL` and `MCP_AUTH_TOKEN` from the environment):

   ```bash
   python ExpenseTrackerRemote.py      # serves http://0.0.0.0:8000/mcp
   ```

2. **Chat with the agent** in the terminal or the browser:

   ```bash
   python client/agent.py
   streamlit run client/app.py
   ```

   Try: *"Add 1200 for groceries today"*, *"Summarize my spending this month"*, *"Delete expense 3"* (asks for approval first).

To use a deployed server instead, set `EXPENSE_MCP_URL` to its URL (ending in `/mcp`) and `EXPENSE_MCP_TOKEN` to its token.
