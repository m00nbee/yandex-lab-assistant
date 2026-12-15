import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from app.agents.tutor import make_agent
from app.cv.config import CvConfig
from app.cv.vlm import synthesize_netlist_vlm
from app.demo import fixture_docs, fixture_vision
from app.orchestrator import Orchestrator
from app.schemas import Event, Netlist
from app.storage import write_model


class DiagnosisLimitsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = CvConfig(vlm_api_key="test")
        self.app = Orchestrator(self.root, fixture_vision, fixture_docs, max_clarifications=1)
        self.sid = self.app.new_session().id

    async def test_last_answer_may_resolve(self):
        await self.app.handle(self.sid, Event(kind="message", text="D1"))
        result = await self.app.handle(self.sid, Event(kind="clarify", text="нет", target="Q1"))
        self.assertEqual(result.status, "done")
        self.assertEqual(result.clarification_count, 1)

    async def test_limit_survives_restart_and_new_diagnosis_resets(self):
        await self.app.handle(self.sid, Event(kind="message", text="D1 греется", kit_item="LED"))
        app = Orchestrator(self.root, fixture_vision, fixture_docs, max_clarifications=1)
        event = Event(kind="clarify", text="не вижу", target="Q1")
        result = await app.handle(self.sid, event)
        self.assertEqual(result.status, "limit_reached")
        self.assertIsNone(result.question)
        self.assertIsNone(result.kit_item_candidate)
        self.assertTrue(result.reply.startswith("Отключите питание"))
        self.assertEqual(result, await app.handle(self.sid, event))
        self.assertEqual((app.files.turn(self.sid, event.id) / "04_final_reply.md").read_text("utf8").strip(),
                         result.reply)
        result = await app.handle(self.sid, Event(kind="message", text="D2"))
        self.assertEqual(result.status, "waiting_clarification")
        self.assertEqual(result.clarification_count, 1)

    async def test_combined_usage_clamps_completion_and_stops_follow_up(self):
        net = Netlist(board_type="breadboard", components=[], nets=[])

        async def vision(turn):
            found = await synthesize_netlist_vlm(self.cfg, b"a", b"b", {}, "test", "")
            write_model(turn / "02_netlist.json", found)

        def response(text, count):
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}],
                                             "usage": {"total_tokens": count}})

        app = Orchestrator(self.root, vision, fixture_docs, text_agent=make_agent(self.cfg),
                           diagnosis_max_tokens=12000)
        post = AsyncMock(side_effect=[response(net.model_dump_json(), 7000), response("Ответ", 5000)])
        with patch("httpx.AsyncClient.post", post):
            first = await app.handle(self.sid, Event(kind="message", text="test"))
            self.assertEqual(first.diagnosis_tokens, 12000)
            self.assertLess(post.await_args_list[0].kwargs["json"]["max_completion_tokens"], 8192)
            follow = await app.handle(self.sid, Event(kind="message", text="Объясни подробнее"))
            self.assertEqual(follow.pending, first.pending)
            self.assertIn("Бюджет", follow.reply)
            self.assertEqual(post.await_count, 2)
            approval = Event(kind="reject", target=str(first.pending[0].id))
            confirmed = await app.handle(self.sid, approval)
            self.assertEqual(confirmed.diagnosis_tokens, 12000)
            app.vision, app.text_agent = fixture_vision, None
            new = await app.handle(self.sid, Event(kind="message", text="Другая схема"))
            self.assertEqual(new.diagnosis_tokens, 0)

    async def test_missing_usage_reserves_budget_across_clarifications(self):
        app = Orchestrator(self.root, fixture_vision, fixture_docs, text_agent=make_agent(self.cfg))
        post = AsyncMock(return_value=httpx.Response(200, json={"choices": [{"message": {"content": "Текст"}}]}))
        with patch("httpx.AsyncClient.post", post):
            first = await app.handle(self.sid, Event(kind="message", text="D1"))
            self.assertGreater(first.diagnosis_tokens, 0)
            self.assertNotIn("total_tokens", first.metrics)
            resumed = Orchestrator(self.root, fixture_vision, fixture_docs, text_agent=make_agent(self.cfg),
                                   diagnosis_max_tokens=first.diagnosis_tokens + 1)
            last = await resumed.handle(self.sid, Event(kind="clarify", text="нет", target="Q1"))
            self.assertEqual(last.status, "done")
            self.assertEqual(last.diagnosis_tokens, first.diagnosis_tokens)
            self.assertEqual(post.await_count, 1)
        rows = [json.loads(line) for line in app.files.trace_path.read_text("utf8").splitlines()]
        self.assertTrue(any(row.get("estimated_usage") for row in rows))

    async def test_no_http_when_prompt_exceeds_budget(self):
        async def vision(turn):
            await synthesize_netlist_vlm(self.cfg, b"a", b"b", {}, "test", "")

        app = Orchestrator(self.root, vision, fixture_docs, diagnosis_max_tokens=1)
        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as post:
            result = await app.handle(self.sid, Event(kind="message", text="D1"))
            post.assert_not_awaited()
        self.assertEqual(result.status, "limit_reached")
        self.assertIn("токенов", result.reply)
