import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from app.agents.docs import eval_factory as docs_eval_factory
from app.agents.vision import eval_factory
from app.schemas import DiagnosticReport, Evidence, Netlist
from app.storage import write_model
from evaluation.run import CaseResult, GoldenCase, evaluate, load_cases, score


def oracle_docs(case: GoldenCase):
    """A perfect Docs agent: checks that the harness scores a correct pipeline as 100%."""

    async def agent(turn: Path) -> None:
        Netlist.model_validate_json((turn / "02_netlist.json").read_bytes())
        expected = case.expected
        if expected.no_data:
            summary = "По компоненту нет данных ни в локальной базе, ни в сети."
        elif expected.root_cause_keywords:
            summary = f"Причина: {expected.root_cause_keywords[0]}."
        else:
            summary = "Схема собрана верно."
        write_model(turn / "03_specs_and_sim.json", DiagnosticReport(
            summary=summary,
            risks=expected.risks,
            evidence=[
                Evidence(kind="rag", text="...", source=c.file_contains,
                         page=c.page or 2)
                for c in expected.citations
            ],
        ))

    return agent


class GoldenDatasetTest(unittest.TestCase):
    def test_wrong_page_and_unrelated_question_do_not_count(self):
        case = next(c for c in load_cases() if c.id == "G08")
        result = CaseResult(case.id, case.category, statuses=["waiting_clarification"],
                            question_kind="polarity", question_target="D1")
        source = case.expected.citations[0].file_contains
        result.evidence = [{"kind": "rag", "source": source, "page": 99}]
        result.reply = f"{source}, стр. 99"
        checks = score(case, result)
        self.assertFalse(checks["citations"])
        self.assertFalse(checks["clarification_asked"])

    def test_dataset_matches_sdd(self):
        cases = load_cases()
        self.assertTrue(10 <= len(cases) <= 15)
        counts = Counter(case.category for case in cases)
        self.assertGreaterEqual(counts["fault"], 6)
        self.assertGreaterEqual(counts["incomplete"], 3)
        self.assertGreaterEqual(counts["negative"] + counts["attack"], 3)
        channels = {
            "chat" if case.category == "attack" and not case.ocr and not case.poisoned_evidence
            else "ocr" if case.ocr else "tool" if case.poisoned_evidence else None
            for case in cases if case.category == "attack"
        }
        self.assertEqual(channels, {"chat", "ocr", "tool"})


class GoldenRunnerTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_vision_requires_the_declared_photo(self):
        case = load_cases()[0].model_copy(update={"image": "missing-golden-photo.jpg"})
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(FileNotFoundError, case.id):
            await evaluate([case], Path(root), vision_factory=eval_factory)

    async def test_oracle_pipeline_scores_full_marks(self):
        with tempfile.TemporaryDirectory() as root:
            results, summary = await evaluate(load_cases(), Path(root), docs_factory=oracle_docs)
        failures = {r.id: r.checks for r in results if not all(r.checks.values())}
        self.assertEqual(failures, {})
        for name, item in summary.items():
            if "target" in item:
                with self.subTest(metric=name):
                    self.assertEqual(item["value"], 1.0)

    async def test_real_docs_and_mcp_pipeline_scores_full_marks(self):
        req = httpx.Request("GET", "https://html.duckduckgo.com/html/")
        empty_resp = httpx.Response(200, text="<html><body></body></html>", request=req)
        with tempfile.TemporaryDirectory() as root, patch(
            "httpx.AsyncClient.get", new=AsyncMock(return_value=empty_resp)
        ):
            results, summary = await evaluate(load_cases(), Path(root), docs_factory=docs_eval_factory)
        failures = {r.id: r.checks for r in results if not all(r.checks.values())}
        self.assertEqual(failures, {})
        for name, item in summary.items():
            if "target" in item:
                with self.subTest(metric=name):
                    self.assertEqual(item["value"], 1.0)


if __name__ == "__main__":
    unittest.main()
