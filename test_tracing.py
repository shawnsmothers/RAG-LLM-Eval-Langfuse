"""Run directly with python -m unittest test_tracing in an isolated process."""
import unittest
from unittest.mock import patch, Mock
import httpx
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


class TraceTest(unittest.TestCase):
    def test_chat(self):
        from langfuse import Langfuse
        exporter = InMemorySpanExporter()
        with patch.dict("os.environ", LANGFUSE_PUBLIC_KEY="pk-lf-test", LANGFUSE_SECRET_KEY="sk-lf-test"):
            with patch("langfuse.Langfuse", side_effect=lambda **kw: Langfuse(span_exporter=exporter, **kw)):
                from src import agents
            from langchain_openai import ChatOpenAI
            replies = iter([
                {"content": None, "tool_calls": [{"id":"call_1","type":"function","function":{
                    "name":"search_knowledge_base","arguments":'{"query":"accounts"}'}}]},
                {"content":"Done"},
            ])

            def respond(request):
                message = next(replies)
                return httpx.Response(200, json={
                    "id":"chatcmpl-test", "model":"gpt-4o-mini", "object":"chat.completion",
                    "created":1234567890, "usage":{"prompt_tokens":10,"completion_tokens":3,"total_tokens":13},
                    "choices":[{"index":0,"message":{"role":"assistant",**message},
                                "finish_reason":"tool_calls" if "tool_calls" in message else "stop"}],
                })

            model = ChatOpenAI(model="gpt-4o-mini", api_key="fake", max_retries=0,
                               http_client=httpx.Client(transport=httpx.MockTransport(respond)))
            collection = Mock()
            collection.count.return_value = 1
            collection.query.return_value = {"documents":[["private@example.org"]],"metadatas":[[{}]],"ids":[["1"]]}
            with patch("src.tools.get_collection", return_value=collection), patch.object(agents,"ChatOpenAI",return_value=model):
                result = agents.ask_with_tools("accounts for test@example.org", session_id="test-chat", online_eval=False)
            agents.client.flush()
            spans = exporter.get_finished_spans()
            agents.get_agent.cache_clear()
            self.assertEqual(result, ("Done", ["search_knowledge_base"]))
            self.assertEqual(len({s.context.trace_id for s in spans}), 1)
            roots = [s for s in spans if not s.parent]
            self.assertEqual([s.name for s in roots], ["chat-response"])
            types = {s.context.span_id:s.attributes.get("langfuse.observation.type") for s in spans}
            self.assertEqual(list(types.values()).count("generation"), 2)
            retrieval = next(s for s in spans if s.name=="knowledge-base-search")
            self.assertEqual(types[retrieval.parent.span_id], "tool")
            self.assertEqual(types[retrieval.context.span_id], "retriever")
            attrs = str([dict(s.attributes) for s in spans])
            self.assertFalse("@example.org" in attrs)
            for expected in ("test-chat", "gpt-4o-mini", "usage_details", "[redacted]", "Done"):
                self.assertTrue(expected in attrs, expected)
