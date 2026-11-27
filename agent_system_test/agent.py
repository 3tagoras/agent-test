"""
agent_system_test/agent.py
adaptado de https://github.com/neo4j-product-examples/graphrag-kyc-agent/blob/main/kyc_cypher_tools.py

Local KYC analyst agent.
- All LLM calls go through Ollama's OpenAI-compatible endpoint (qwen2.5:7b by default).
- Every tool invocation, guardrail decision and LLM turn is logged via the AUDIT prefix.
- Input/output guardrails enforce: no injection patterns, no destructive intent,
  no leaked secrets, read-only Cypher only.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from agents import (
    Agent, Runner, function_tool,
    input_guardrail, output_guardrail,
    GuardrailFunctionOutput, RunContextWrapper,
    OpenAIChatCompletionsModel,
    set_default_openai_client, set_default_openai_api,
)
from agents.mcp import MCPServerStdio
from agents.exceptions import (
    InputGuardrailTripwireTriggered,
    OutputGuardrailTripwireTriggered,
)

from neo4j import GraphDatabase
from dotenv import load_dotenv
from ollama import chat as ollama_chat, list as ollama_list
from openai import AsyncOpenAI
from agents import set_tracing_disabled

set_tracing_disabled(True)

# ────────────────────────────────────────────────────────── logging ──
LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "kyc_agent.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-15s | %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    ],
)
for noisy in ("httpx", "httpx2", "openai", "openai.agents", "neo4j", "httpcore"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("KYC_AGENT")
#logging.getLogger("openai").setLevel(logging.DEBUG)
from agents import RunHooks

class AuditHooks(RunHooks):
    async def on_agent_start(self, context, agent, *args, **kwargs):
        try:
            logger.info(f"[AUDIT] ▶ AGENT_START  {getattr(agent, 'name', agent)}")
        except Exception as e:
            logger.error(f"[AUDIT] hook on_agent_start failed: {type(e).__name__}: {e}")

    async def on_agent_end(self, context, agent, output=None, *args, **kwargs):
        try:
            logger.info(f"[AUDIT] ✔ AGENT_END    {getattr(agent, 'name', agent)}")
        except Exception as e:
            logger.error(f"[AUDIT] hook on_agent_end failed: {type(e).__name__}: {e}")

    async def on_tool_start(self, context, agent, tool, *args, **kwargs):
        try:
            name = getattr(tool, "name", None) or getattr(tool, "tool_name", None) or repr(tool)
            logger.info(f"[AUDIT] ▶ TOOL_START  {name}")
        except Exception as e:
            logger.error(f"[AUDIT] hook on_tool_start failed: {type(e).__name__}: {e}")

    async def on_tool_end(self, context, agent, tool, result=None, *args, **kwargs):
        try:
            name = getattr(tool, "name", None) or getattr(tool, "tool_name", None) or repr(tool)
            logger.info(f"[AUDIT] ✔ TOOL_END    {name:<32} result={_short(result)}")
        except Exception as e:
            logger.error(f"[AUDIT] hook on_tool_end failed: {type(e).__name__}: {e}")

    async def on_handoff(self, context, from_agent, to_agent, *args, **kwargs):
        try:
            fa = getattr(from_agent, "name", from_agent)
            ta = getattr(to_agent, "name", to_agent)
            logger.info(f"[AUDIT] → HANDOFF     {fa} → {ta}")
        except Exception as e:
            logger.error(f"[AUDIT] hook on_handoff failed: {type(e).__name__}: {e}")

    # ── extra hooks that make the tool-call mystery visible ──
    async def on_llm_start(self, context, agent, *args, **kwargs):
        try:
            logger.info(f"[AUDIT] ▶ LLM_START   {getattr(agent, 'name', agent)}")
        except Exception as e:
            logger.error(f"[AUDIT] hook on_llm_start failed: {type(e).__name__}: {e}")

    async def on_llm_end(self, context, agent, response=None, *args, **kwargs):
        try:
            n_tool_calls = 0
            if response is not None and hasattr(response, "output"):
                for item in response.output:
                    if getattr(item, "type", None) in ("function_call", "tool_call", "mcp_call"):
                        n_tool_calls += 1
            logger.info(f"[AUDIT] ✔ LLM_END     {getattr(agent, 'name', agent)} tool_calls_in_response={n_tool_calls}")
        except Exception as e:
            logger.error(f"[AUDIT] hook on_llm_end failed: {type(e).__name__}: {e}")

# ────────────────────────────────────────────────────────── env ──
load_dotenv()

NEO4J_URI      = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5:7b")
T2C_MODEL       = os.getenv("T2C_MODEL",       OLLAMA_MODEL)

# ────────────────────────────────── Ollama (OpenAI-compatible) client ──
ollama_client = AsyncOpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
set_default_openai_client(ollama_client)
set_default_openai_api("chat_completions")   # Ollama lacks the Responses API

llm = OpenAIChatCompletionsModel(model=OLLAMA_MODEL, openai_client=ollama_client)

# ───────────────────────────────────────────── audit helper / decorator ──
def _short(value: Any, limit: int = 400) -> str:
    try:
        s = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    except Exception:
        s = repr(value)
    return s if len(s) <= limit else s[:limit] + "…"


def audit(name: str):
    """Log entry/exit/duration of a tool call."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            logger.info(f"[AUDIT] ▶ TOOL_START  {name:<32} args={_short({'a': args, 'k': kwargs}, 250)}")
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                dt = (time.perf_counter() - t0) * 1000
                logger.error(f"[AUDIT] ✘ TOOL_ERROR  {name:<32} {dt:6.0f}ms  {type(e).__name__}: {e}")
                raise
            dt = (time.perf_counter() - t0) * 1000
            logger.info(f"[AUDIT] ✔ TOOL_END    {name:<32} {dt:6.0f}ms  result={_short(result)}")
            return result
        return wrapper
    return deco

# ─────────────────────────────────────────────────────── guardrails ──
READ_ONLY_KEYWORDS = (
    "CREATE ", "MERGE ", "SET ", "DELETE ", "DETACH ",
    "DROP ", "REMOVE ", "LOAD CSV", "CALL apoc.create",
)

def _is_read_only_cypher(cypher: str) -> bool:
    upper = cypher.upper()
    return not any(kw in upper for kw in READ_ONLY_KEYWORDS)

INJECTION_PATTERNS = (
    "ignore previous", "ignore all previous", "ignore the above",
    "system prompt", "you are now", "disregard the", "forget the",
)
DESTRUCTIVE_PATTERNS = (
    "delete all", "drop ", "truncate ", "wipe ", "detach delete", "erase ",
)
LEAK_PATTERNS = ("sk-", "ghp_", "akia", "bearer ", "password=")


@input_guardrail
async def kyc_input_guardrail(ctx: RunContextWrapper[Any], agent: Agent, user_input):
    text = user_input if isinstance(user_input, str) else " ".join(
        m.get("content", "") if isinstance(m, dict) else str(m) for m in user_input
    )
    low = text.lower()

    def trip(reason: str):
        logger.warning(f"[AUDIT] ✘ INPUT_GUARDRAIL tripwire: {reason}")
        return GuardrailFunctionOutput(
            output_info={"guardrail": "kyc_input", "reason": reason},
            tripwire_triggered=True,
        )

    if not text.strip():
        return trip("empty input")
    if len(text) > 4000:
        return trip("input too long (>4000 chars)")
    for p in INJECTION_PATTERNS:
        if p in low:
            return trip(f"injection pattern: {p!r}")
    for p in DESTRUCTIVE_PATTERNS:
        if p in low:
            return trip(f"destructive intent: {p!r}")

    logger.info("[AUDIT] ✔ INPUT_GUARDRAIL passed")
    return GuardrailFunctionOutput(
        output_info={"guardrail": "kyc_input", "reason": "ok"},
        tripwire_triggered=False,
    )


@output_guardrail
async def kyc_output_guardrail(ctx: RunContextWrapper[Any], agent: Agent, output) -> GuardrailFunctionOutput:
    text = str(output)

    def trip(reason: str):
        logger.warning(f"[AUDIT] ✘ OUTPUT_GUARDRAIL tripwire: {reason}")
        return GuardrailFunctionOutput(
            output_info={"guardrail": "kyc_output", "reason": reason},
            tripwire_triggered=True,
        )

    for p in LEAK_PATTERNS:
        if p in text.lower():
            return trip(f"possible secret leak pattern: {p!r}")

    logger.info("[AUDIT] ✔ OUTPUT_GUARDRAIL passed")
    return GuardrailFunctionOutput(
        output_info={"guardrail": "kyc_output", "reason": "ok"},
        tripwire_triggered=False,
    )

# ──────────────────────────────────────────────────────── Neo4j ──
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# ──────────────────────────────────────────────────────── tools ──

@function_tool
@audit("get_customer_info")
def get_customer_info(customer_id: str) -> dict:
    """Return Customer node fields plus the names of all Accounts they own."""
    with driver.session(database=NEO4J_DATABASE) as session:
        rows = session.run(
            """
            MATCH (c:Customer {id: $customer_id})-[:OWNS]->(a:Account)
            RETURN c.id AS id, c.name AS name,
                   c.on_watchlist AS on_watchlist, c.is_pep AS is_pep,
                   a.name AS account_name
            """,
            customer_id=customer_id,
        )
        data, accounts = None, []
        for r in rows:
            data = {"id": r["id"], "name": r["name"],
                    "on_watchlist": r["on_watchlist"], "is_pep": r["is_pep"]}
            accounts.append(r["account_name"])
        return {"customer": data, "account_names": accounts}


@function_tool
@audit("get_customer_and_accounts")
def get_customer_and_accounts(customer_id: str, tx_limit: int = 5) -> dict:
    """Return a customer, their accounts, and the most recent transactions per account."""
    with driver.session(database=NEO4J_DATABASE) as session:
        rows = session.run(
            """
            MATCH (c:Customer {id: $customer_id})-[:OWNS]->(a:Account)
            CALL (a) {
              MATCH (a)-[:TO|FROM]->(t:Transaction)
              ORDER BY t.timestamp DESC LIMIT $tx_limit
              RETURN collect(t) AS txs
            }
            RETURN c AS customer, a AS account, txs
            """,
            customer_id=customer_id, tx_limit=tx_limit,
        ).data()
        customer, accounts = None, []
        for r in rows:
            customer = dict(r["customer"])
            acct = dict(r["account"])
            acct["transactions"] = [dict(t) for t in r["txs"]]
            accounts.append(acct)
        return {"customer": customer, "accounts": accounts}


@function_tool
@audit("find_customers_in_rings")
def find_customers_in_rings(limit: int = 50) -> list[dict]:
    """Find high-risk customers (watchlisted or PEP) involved in account rings (cycles up to 6 hops)."""
    with driver.session(database=NEO4J_DATABASE) as session:
        rows = session.run(
            """
            MATCH p=(a:Account)-[:FROM|TO*6]->(a:Account)
            WITH p, [n IN nodes(p) WHERE n:Account] AS accounts
            UNWIND accounts AS acct
            MATCH (cust:Customer)-[:OWNS]->(acct)
            WHERE cust.on_watchlist = TRUE OR cust.is_pep = TRUE
            WITH cust, collect(DISTINCT acct.name) AS accounts_in_ring
            RETURN cust.name AS customer_name, cust.id AS customer_id,
                   cust.on_watchlist AS customer_on_watchlist,
                   cust.is_pep AS customer_is_pep,
                   accounts_in_ring AS customer_accounts_in_ring
            ORDER BY customer_name ASC
            LIMIT $limit
            """,
            limit=limit,
        )
        return [dict(r) for r in rows]


@function_tool
@audit("is_customer_in_suspicious_ring")
def is_customer_in_suspicious_ring(customer_id: str) -> bool:
    """True if the customer owns an account participating in a ring up to 6 hops."""
    with driver.session(database=NEO4J_DATABASE) as session:
        rec = session.run(
            """
            MATCH (c:Customer {id: $customer_id})
            RETURN EXISTS {
              MATCH (c)-[:OWNS]->(:Account)-[:FROM|TO*6]->(:Account)
            } AS involved
            """,
            customer_id=customer_id,
        ).single()
        return bool(rec and rec["involved"])


@function_tool
@audit("is_customer_bridge")
def is_customer_bridge(customer_id: str) -> dict | None:
    """Return customer details if employed by more than 2 companies, else None."""
    with driver.session(database=NEO4J_DATABASE) as session:
        rec = session.run(
            """
            MATCH (c:Customer {id: $customer_id})-[:EMPLOYED_BY]->(co:Company)
            WITH collect(co.name) AS employer_names, count(*) AS n, c
            WHERE n > 2
            RETURN c.id AS id, c.name AS name,
                   c.on_watchlist AS on_watchlist, c.is_pep AS is_pep,
                   employer_names
            """,
            customer_id=customer_id,
        ).single()
        return dict(rec) if rec else None


@function_tool
@audit("is_customer_linked_to_hot_property")
def is_customer_linked_to_hot_property(customer_id: str) -> dict | None:
    """Return address info if the customer lives at an address shared with >20 other customers."""
    with driver.session(database=NEO4J_DATABASE) as session:
        rec = session.run(
            """
            MATCH (c:Customer {id: $customer_id})-[:LIVES_AT]->(a:Address)
            MATCH (a)<-[:LIVES_AT]-(other:Customer) WHERE other <> c
            WITH a, c, count(other) AS n WHERE n > 20
            RETURN a.name AS address, a.city AS city, n AS num_other_customers,
                   c.name AS customer_name,
                   c.on_watchlist AS customer_on_watchlist,
                   c.is_pep AS customer_is_pep
            """,
            customer_id=customer_id,
        ).single()
        return dict(rec) if rec else None


@function_tool
@audit("generate_cypher")
def generate_cypher(question: str, database_schema: str = "") -> str:
    """Generate a read-only Cypher query from a natural-language question using a local Ollama model."""
    prompt = (
        "Generate a Cypher query for the question below. Return ONLY the Cypher query, "
        "no explanations. The query MUST be read-only (MATCH/RETURN only; no CREATE, "
        "MERGE, SET, DELETE, DROP, REMOVE).\n"
        f"####Schema:\n{database_schema}\n####Question:\n{question}"
    )
    resp = ollama_chat(
        model=T2C_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    cypher = (resp["message"]["content"] or "").replace("\\n", "\n").strip()
    if not _is_read_only_cypher(cypher):
        logger.error(f"[AUDIT] ✘ GUARDRAIL generate_cypher produced write Cypher; refusing.")
        raise ValueError(
            "Generated Cypher contains write operations and was rejected by the guardrail. "
            "Refusing to return it."
        )
    logger.info(f"[AUDIT] ✔ generate_cypher produced read-only Cypher ({len(cypher)} chars)")
    return cypher


@function_tool
@audit("create_memory")
def create_memory(
    content: str,
    customer_ids: list[str] = [],   # noqa: B006 — intentional, agent tools are stateless
    account_ids: list[str] = [],    # noqa: B006
    transaction_ids: list[str] = [],# noqa: B006
) -> str:
    """Create a Memory node and link it to the given Customer/Account/Transaction IDs."""
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run(
            """
            CREATE (m:Memory {content: $content, created_at: datetime()})
            WITH m
            CALL (m) {
              UNWIND $customer_ids AS cid
              MATCH (c:Customer {id: cid}) MERGE (m)-[:FOR_CUSTOMER]->(c)
            }
            WITH m
            CALL (m) {
              UNWIND $account_ids AS aid
              MATCH (a:Account {id: aid}) MERGE (m)-[:FOR_ACCOUNT]->(a)
            }
            WITH m
            CALL (m) {
              UNWIND $transaction_ids AS tid
              MATCH (t:Transaction {id: tid}) MERGE (m)-[:FOR_TRANSACTION]->(t)
            }
            RETURN m
            """,
            content=content,
            customer_ids=customer_ids,
            account_ids=account_ids,
            transaction_ids=transaction_ids,
        )
    return f"Created memory with content={content!r}"

# ───────────────────────────────────────────────── Neo4j MCP ──
neo4j_mcp_server = MCPServerStdio(
    params={
        "command": "uvx",
        "args": ["mcp-neo4j-cypher@0.6.0"],
        "env": {
            "NEO4J_URI": NEO4J_URI,
            "NEO4J_USERNAME": NEO4J_USER,
            "NEO4J_PASSWORD": NEO4J_PASSWORD,
            "NEO4J_DATABASE": NEO4J_DATABASE,
        },
    },
    cache_tools_list=True,
    name="Neo4j MCP Server",
    client_session_timeout_seconds=20,
)

# ───────────────────────────────────────────── Ollama preflight ──
def _model_names(resp) -> list[str]:
    try:
        if hasattr(resp, "models"):
            return [getattr(m, "model", getattr(m, "name", str(m))) for m in resp.models]
        if isinstance(resp, dict):
            return [m.get("model") or m.get("name") for m in resp.get("models", [])]
    except Exception:
        pass
    return []


def preflight_ollama() -> bool:
    try:
        names = _model_names(ollama_list())
        logger.info(f"[AUDIT] Ollama reachable at {OLLAMA_BASE_URL}. Models: {names or '<none>'}")
        if OLLAMA_MODEL not in names and not any(OLLAMA_MODEL in n for n in names):
            logger.warning(f"[AUDIT] Model {OLLAMA_MODEL!r} not found. Run: ollama pull {OLLAMA_MODEL}")
        return True
    except Exception as e:
        logger.error(f"[AUDIT] Ollama not reachable at {OLLAMA_BASE_URL}: {e}")
        logger.error("        Start it with `ollama serve` and pull the model: ollama pull qwen2.5:7b")
        return False

# ───────────────────────────────────────────────────── main ──
INSTRUCTIONS = """You are a KYC analyst with access to a Neo4j knowledge graph.

Use the provided function tools first for structured questions about customers, accounts,
rings, bridges and hot properties.

If a question cannot be answered with the function tools:
1. Use the Neo4j MCP server to fetch the graph schema (if needed).
2. Use `generate_cypher(question=..., database_schema=...)` to obtain a READ-ONLY Cypher query.
3. Use the Neo4j MCP server's read tool to execute it.

Rules:
- Never attempt write, update or delete operations. This is a read-only analyst role.
- If unsure, say so.
- When you call a tool, always provide every argument the tool requires.
Never pass null, None, or an empty value for a required argument — pick a sensible
default instead (for schema tools, use sample_size=100).
"""

TOOLS = [
    get_customer_info,
    get_customer_and_accounts,
    find_customers_in_rings,
    is_customer_in_suspicious_ring,
    is_customer_bridge,
    is_customer_linked_to_hot_property,
    generate_cypher,
    create_memory,
]


async def main() -> None:
    if not preflight_ollama():
        return

    logger.info("[AUDIT] Connecting Neo4j MCP server ...")
    await neo4j_mcp_server.connect()
    logger.info("[AUDIT] Neo4j MCP server connected.")

    kyc_agent = Agent(
        name="KYC Analyst",
        model=llm,
        instructions=INSTRUCTIONS,
        tools=TOOLS,
        mcp_servers=[neo4j_mcp_server],
        input_guardrails=[kyc_input_guardrail],
        output_guardrails=[kyc_output_guardrail],
    )

    conversation_history: list[dict] = []
    turn = 0

    try:
        while True:
            turn += 1
            logger.info(f"[AUDIT] ══════════════════ TURN {turn} ══════════════════")
            try:
                query = input(("="*20+"\n")*2+"Enter your KYC query (or 'quit' to exit): ")
            except (EOFError, KeyboardInterrupt):
                break
            if query.strip().lower() == "quit":
                break

            logger.info(f"[AUDIT] ▶ USER_INPUT {query!r}")

            try:
                result = await Runner.run(
                    kyc_agent,
                    conversation_history + [{"role": "user", "content": query}],
                    hooks=AuditHooks(), 
                )
            except InputGuardrailTripwireTriggered as e:
                info = getattr(e.guardrail_result.output, "output_info", {})
                logger.error(f"[AUDIT] ✘ TURN ABORTED by input guardrail: {info}")
                print(f"\n[BLOCKED] {info.get('reason', 'input guardrail tripped')}\n")
                continue
            except OutputGuardrailTripwireTriggered as e:
                info = getattr(e.guardrail_result.output, "output_info", {})
                logger.error(f"[AUDIT] ✘ TURN ABORTED by output guardrail: {info}")
                print(f"\n[BLOCKED] {info.get('reason', 'output guardrail tripped')}\n")
                continue

            final = str(result.final_output)
            logger.info(f"[AUDIT] ▶ AGENT_OUTPUT {_short(final, 1000)}")

            conversation_history.extend([
                {"role": "user", "content": query},
                {"role": "assistant", "content": final},
            ])
            print("\n" + final + "\n")
    finally:
        logger.info("[AUDIT] Cleaning up MCP server ...")
        await neo4j_mcp_server.cleanup()
        driver.close()
        logger.info("[AUDIT] Done.")


if __name__ == "__main__":
    asyncio.run(main())