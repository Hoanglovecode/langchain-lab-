import ast
from datetime import datetime
import math
import operator
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.utils.uuid import uuid7
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

NOTES_FILE = Path(__file__).resolve().parents[2] / "notes.txt"

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast(node: ast.AST) -> float:
    """Safely evaluate a mathematical AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return float(val)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        return _BINARY_OPS[type(node.op)](_eval_ast(node.left), _eval_ast(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _SAFE_FUNCS.get(node.func.id)
        if callable(func) and not node.keywords:
            args = [_eval_ast(arg) for arg in node.args]
            return float(func(*args))
    raise ValueError("Unsupported mathematical expression")


@tool
def get_current_time() -> str:
    """Return the current local date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely, e.g. '(12 + 8) * 3 / 2' or 'sqrt(144)'."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_ast(tree)
        if result.is_integer():
            return str(int(result))
        return str(result)
    except Exception as exc:
        return f"Calculation error: {exc}"


@tool
def save_note(content: str) -> str:
    """Save a note to the local notes.txt file with a timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with NOTES_FILE.open("a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] {content.strip()}\n")
    return f"Saved note to {NOTES_FILE.name}."


@tool
def read_notes() -> str:
    """Read all saved notes from the local notes.txt file."""
    if not NOTES_FILE.exists():
        return "No notes saved yet."
    content = NOTES_FILE.read_text(encoding="utf-8").strip()
    return content or "No notes saved yet."


def build_agent():
    """Create a conversational LangChain agent with Gemini and short-term memory."""
    if not os.getenv("GOOGLE_API_KEY"):
        raise RuntimeError(
            "Missing GOOGLE_API_KEY. Please paste your Gemini API key into .env"
        )
    # "gemini-helium" is the fastest Flash-tier model; use "gemini-4-hydrogen" for deeper reasoning.
    model = ChatGoogleGenerativeAI(model="gemini-helium")
    return create_agent(
        model=model,
        tools=[get_current_time, calculate, save_note, read_notes],
        system_prompt=(
            "You are a helpful Vietnamese & English personal assistant. "
            "Use the provided tools whenever the user asks for the current time, "
            "math calculations, or saving/reading local notes. "
            "Always reply concisely in the same language as the user."
        ),
        checkpointer=InMemorySaver(),
    )


def run_chat() -> None:
    """Run an interactive multi-turn CLI chat loop showing agent tool calls."""
    agent = build_agent()
    config = {"configurable": {"thread_id": str(uuid7())}}

    print("Trợ lý AI (Gemini + Memory + Tools) đã sẵn sàng!")
    print("Gõ 'exit' hoặc 'quit' để thoát.\n")

    while True:
        try:
            user_input = input("Bạn: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nTạm biệt!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Tạm biệt!")
            break

        streaming_text = False
        for chunk in agent.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
            stream_mode=["messages", "updates"],
            version="v2",
        ):
            if chunk.get("type") == "messages":
                token, _metadata = chunk["data"]
                if isinstance(token, AIMessageChunk) and token.text:
                    if not streaming_text:
                        print("\nAgent: ", end="", flush=True)
                        streaming_text = True
                    print(token.text, end="", flush=True)
            elif chunk.get("type") == "updates":
                for source, data in chunk["data"].items():
                    if source not in ("model", "tools") or not data or "messages" not in data:
                        continue
                    msg = data["messages"][-1]
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for call in msg.tool_calls:
                            print(f"  [Tool Call] {call['name']}({call['args']})")
                    elif isinstance(msg, ToolMessage):
                        print(f"  [Tool Result] {msg.name} -> {msg.content}")

        if streaming_text:
            print("\n")


if __name__ == "__main__":
    run_chat()
