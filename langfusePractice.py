"""Run two independent questions in one Langfuse session."""
import os
from uuid import uuid4

from src.agents import ask_with_tools, client
from src.pipeline import run_ingestion

QUESTIONS = [
    "Which accounts are active in North America?",
    "What is the weather in Paris?",
]


def main():
    if "\u2022" in os.getenv("LANGFUSE_SECRET_KEY", ""):
        raise SystemExit("Masked Langfuse secret in .env. Save the full key pair shown at creation.")
    if not client.auth_check():
        raise SystemExit("Langfuse authentication failed. Check the project API keys and base URL in .env.")
    run_ingestion()
    session_id = f"chatbot-demo-{uuid4()}"
    print(f"Langfuse session: {session_id}")
    try:
        for question in QUESTIONS:
            answer, tools = ask_with_tools(
                question, session_id=session_id, online_eval=False, source="rag-chatbot-demo"
            )
            print(question, answer, f"Tools: {tools}", sep="\n")
    finally:
        client.flush()


if __name__ == "__main__":
    main()
