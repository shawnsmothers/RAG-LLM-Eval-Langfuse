"""Agentic workflow: an LLM agent that can call tools based on the user's question."""

import logging
import threading
import re

from functools import lru_cache
from datetime import datetime
from zoneinfo import ZoneInfo

from src import config  # Load .env before SDK imports.
from deepeval.test_case import LLMTestCase

from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI

from langfuse import Langfuse, propagate_attributes
from langfuse.types import MaskOtelSpansResult, OtelSpanPatch
from langfuse.langchain import CallbackHandler

from src.tools import ALL_TOOLS


# ---------------------------------------------------------
# Logging
# ---------------------------------------------------------

logger = logging.getLogger(__name__)


# ---------------------------------------------------------
# Dynamic system prompt
# ---------------------------------------------------------

@dynamic_prompt
def build_system_prompt(request: ModelRequest) -> str:

    now = datetime.now(ZoneInfo("America/Chicago"))

    current_date = now.strftime("%A, %B %d, %Y")
    current_time = now.strftime("%I:%M %p")

    return f"""
You are a helpful enterprise AI assistant with access to
internal company data, live weather, and public web search.

CURRENT DATE AND TIME:
- Date: {current_date}
- Time: {current_time}
- Time zone: America/Chicago

Use this information to interpret relative dates such as
today, tonight, tomorrow, this weekend, next week,
and this month.

Do not ask the user for the current date, month, or year
when it can be determined from the system date.

AVAILABLE TOOLS:

1. INTERNAL KNOWLEDGE BASE
   Use search_knowledge_base for questions about internal
   company data, including CRM accounts, opportunities,
   sales representatives, projects, revenue, and proposals.

   Always ground internal company answers in the
   knowledge base results.
   End internal answers with one line per supporting file in
   this exact format: [source: datasets/folder/file.csv]
   Copy only the paths from the current tool results that
   support the answer. Do not add a separate sources heading.

2. WEATHER
   Use get_weather for current weather conditions,
   temperatures, and forecasts.

3. WEB SEARCH
   Use the available web search tool for external
   information and current public information, including:

   - Current events
   - Local events and activities
   - News
   - Sports schedules and scores
   - NFL, NBA, NHL, MLB and college sports
   - Movie listings and showtimes
   - Product information and prices
   - Restaurants and businesses
   - Public company information
   - Recent technology developments
   - Information outside the internal knowledge base

TOOL ROUTING RULES:

- Always use web search for questions that require
  current external information.

- If the knowledge base does not contain the requested
  information and the question concerns public information,
  use web search.

- Do not use web search to disclose confidential company
  information or internal customer data.

- General knowledge questions that do not require
  current information can be answered directly.

SEARCH STRATEGY:

- Include the relevant date and location in search
  queries when appropriate.

- If the initial search returns no results or irrelevant
  results, reformulate the query and try again.

- Make up to three search attempts when necessary.

- For questions covering multiple topics, search each
  topic separately when appropriate.

- Do not assume that an event is in the distant future.
  Compare the event date against the current system date.

- Evaluate whether search results actually match the
  requested date, location, and subject.

- Provide source URLs when valid URLs are available.

CONVERSATION RULES:

- Use conversation history to understand follow-up questions.

- Retain relevant context from previous messages.

- Respect corrections made by the user.

- Do not invent search results, schedules, prices,
  sources, or company information.

- Never claim that a search was performed unless a
  search tool was actually executed.

- If information cannot be verified after searching,
  clearly explain the limitation.

Provide helpful, accurate, and well-structured responses.
"""


# ---------------------------------------------------------
# Langfuse
# ---------------------------------------------------------

_SENSITIVE = re.compile(
    r"[\w.+-]+@[\w.-]+\.\w+|(?:sk|pk)-[\w-]{12,}|"
    r"(?<!\d)(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}(?!\d)"
)


def mask_trace_data(*, params):
    """Redact common identifiers in serialized model, tool and chat payloads."""
    patches = {}
    for identifier, span in params.spans.items():
        changes = {
            key: _SENSITIVE.sub("[redacted]", value)
            for key, value in span.attributes.items()
            if isinstance(value, str) and _SENSITIVE.search(value)
        }
        if changes:
            patches[identifier] = OtelSpanPatch(set_attributes=changes)
    return MaskOtelSpansResult(span_patches=patches)


client = Langfuse(mask_otel_spans=mask_trace_data)


# ---------------------------------------------------------
# Agent initialization
# ---------------------------------------------------------

@lru_cache(maxsize=1)
def get_agent():

    model = ChatOpenAI(
        model=config.OPENAI_CHAT_MODEL,
        api_key=config.OPENAI_API_KEY
    )

    # Verify which tools are registered
    print(
        "[AGENT] Registered tools:",
        [tool.name for tool in ALL_TOOLS],
        flush=True
    )

    return create_agent(
        model=model,
        tools=ALL_TOOLS,
        middleware=[build_system_prompt]
    )


# ---------------------------------------------------------
# Normalize LLM responses
# ---------------------------------------------------------

def normalize_answer(content) -> str:
    """Convert structured LLM responses into plain text."""

    if isinstance(content, str):
        return content

    if content is None:
        return ""

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict):

                text = item.get("text")

                if isinstance(text, str):
                    text_parts.append(text)

        return "\n".join(text_parts)

    if isinstance(content, dict):
        return str(content.get("text", ""))

    return str(content)


# ---------------------------------------------------------
# Online evaluation
# ---------------------------------------------------------

def _with_sources(answer: str, tools: list[ToolMessage]) -> str:
    paths = list(dict.fromkeys(
        path for item in tools if item.name == "search_knowledge_base"
        for path in (item.artifact or [])
    ))
    if not paths:
        return answer
    marker = re.compile(r"\[source:\s*([^\]\n]+)\]", re.I)
    cited = [path for path in paths if path in marker.findall(answer)]
    body = marker.sub("", answer).rstrip()
    heading = "Sources" if cited else "Files retrieved"
    return body + "\n\n" + heading + "\n" + "\n".join(cited or paths)


def _score_online(
    trace_id: str,
    question: str,
    answer: str,
    session_id: str | None = None,
) -> None:
    """
    Reference-free metrics for live traffic.

    Runs off the request thread so the LLM-judge call
    does not add latency to the user-facing response.
    """

    def record(name: str, value: float):
        client.create_score(trace_id=trace_id, name=name, value=value, data_type="NUMERIC")
        if session_id:
            client.create_score(
                session_id=session_id, name=name, value=value, data_type="NUMERIC",
                comment=f"Individual reply for trace {trace_id}",
                score_id=f"{trace_id}-{name}-session",
            )

    try:
        from eval.metrics.safety_metrics import SafetyMetrics

        toxicity_result = SafetyMetrics.toxicity_score(answer)

        bias_result = SafetyMetrics.bias_fairness_score(answer)

        record("toxicity", toxicity_result.score)

        record("bias_fairness", bias_result.score)

    except Exception as exc:

        logger.exception("Safety evaluation failed.")

        client.create_score(
            trace_id=trace_id,
            name="safety_evaluation_error",
            value=str(exc),
            data_type="TEXT"
        )

    try:

        from eval.metrics.llm_as_juge_metrics import EvalMetrics

        relevancy_metric = EvalMetrics.answer_relevancy_metric()

        relevancy_metric.measure(
            LLMTestCase(
                input=question,
                actual_output=answer
            )
        )

        record("answer_relevancy", relevancy_metric.score)

    except Exception as exc:

        client.create_score(
            trace_id=trace_id,
            name="answer_relevancy_error",
            value=str(exc),
            data_type="TEXT"
        )

    client.flush()


# ---------------------------------------------------------
# Agent execution
# ---------------------------------------------------------

def ask_with_tools(
    question: str,
    chat_history: list[dict] | None = None,
    session_id: str | None = None,
    online_eval: bool = True,
    *,
    source: str = "chat",
) -> tuple[str, list[str]]:
    """
    Ask the agent a question and report which tools
    were called, in call order.
    """

    agent = get_agent()

    messages = list(chat_history or [])

    messages.append({
        "role": "user",
        "content": question
    })

    with client.start_as_current_observation(
        name="chat-response", as_type="agent", input=question
    ) as trace:
        with propagate_attributes(
            session_id=session_id,
            tags=["chatbot", source],
            trace_name="chat-response",
        ):
            result = agent.invoke(
                {"messages": messages},
                config={
                    "callbacks": [CallbackHandler()],
                    "run_name": "enterprise-assistant",
                    "recursion_limit": 50
                }
            )

            # Normalize the final LLM response
            answer = normalize_answer(
                result["messages"][-1].content
            )

            # Identify tools executed
            tool_messages = [
                message
                for message in result["messages"][len(messages):]
                if isinstance(message, ToolMessage)
            ]

            tool_names = [
                message.name
                for message in tool_messages
                if message.name
            ]

            scored_answer = re.sub(r"\[source:[^\]\n]+\]", "", answer, flags=re.I).strip()
            answer = _with_sources(answer, tool_messages)
            trace.update(output=answer, metadata={"tools": tool_names})

            trace_id = client.get_current_trace_id()

    # Run online evaluation in a background thread
    if online_eval and trace_id:

        threading.Thread(
            target=_score_online,
            args=(trace_id, question, scored_answer, session_id),
            daemon=True
        ).start()

    return answer, tool_names


# ---------------------------------------------------------
# Chat interface
# ---------------------------------------------------------

def ask(
    question: str,
    chat_history: list[dict] | None = None,
    session_id: str | None = None
) -> str:

    answer, _tool_names = ask_with_tools(
        question,
        chat_history,
        session_id=session_id
    )

    return answer
