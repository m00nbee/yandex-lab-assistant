import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import monotonic
from typing import TypeVar
from uuid import UUID, uuid4

from .agents import safety, tutor
from .agents.docs import DocsAgent, component_label
from .agents.vision import VisionAgent
from .schemas import DiagnosticReport, Event, Netlist, PendingAction, SessionState
from .storage import Files, write_model, write_text


class TransientAgentError(Exception):
    """Adapters may signal a retryable 429 or 5xx response."""


agent_trace: ContextVar[Callable[..., None] | None] = ContextVar("agent_trace", default=None)
agent_deadline: ContextVar[float | None] = ContextVar("agent_deadline", default=None)
OcrAdapter = Callable[[Path], Awaitable[str]]
T = TypeVar("T")


class TurnBudget:
    def __init__(
        self, files: Files, session_id: UUID, event: Event, seconds: float,
        call_timeout: float,
    ) -> None:
        self.files = files
        self.session_id = session_id
        self.event = event
        self.started = monotonic()
        self.deadline = self.started + seconds
        self.call_timeout = call_timeout
        self.steps = 0
        self.usage: dict[str, int] = {}

    def log_agent_request(self, outcome: str, **fields: object) -> None:
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            count = fields.get(key)
            if type(count) is int:
                self.usage[key] = self.usage.get(key, 0) + count
        self.log("vlm", outcome, **fields)

    def log(self, stage: str, outcome: str, **fields: object) -> None:
        self.files.trace(
            time=datetime.now(timezone.utc).isoformat(),
            session_id=str(self.session_id),
            turn_id=str(self.event.id),
            step=self.steps,
            stage=stage,
            outcome=outcome,
            **fields,
        )

    def start(self, stage: str) -> float:
        if self.steps >= 8 or self.deadline <= monotonic():
            raise TimeoutError("Turn budget exceeded")
        self.steps += 1
        self.log(stage, "started")
        return monotonic()

    async def call(
        self, stage: str, agent: Callable[[Path], Awaitable[T]], argument: Path,
        output: str | None = None, *, stage_timeout: float | None = None,
    ) -> T:
        for attempt in range(3):
            started = self.start(stage)
            if output is not None:
                (argument / output).unlink(missing_ok=True)
            timeout = min(stage_timeout or self.call_timeout, self.deadline - monotonic())
            trace_token = agent_trace.set(partial(self.log_agent_request, attempt=attempt + 1))
            deadline_token = agent_deadline.set(monotonic() + timeout)
            try:
                result = await asyncio.wait_for(agent(argument), timeout=timeout)
            except TransientAgentError:
                self.log(stage, "transient_error", attempt=attempt + 1,
                         duration_ms=round((monotonic() - started) * 1000))
                delay = 0.1 * 2**attempt
                if attempt == 2 or self.deadline - monotonic() <= delay:
                    raise
                await asyncio.sleep(delay)
            except TimeoutError:
                self.log(stage, "timeout", attempt=attempt + 1,
                         timeout_ms=round(timeout * 1000),
                         duration_ms=round((monotonic() - started) * 1000))
                raise
            except Exception as error:
                self.log(stage, "failed", attempt=attempt + 1,
                         error_type=type(error).__name__,
                         duration_ms=round((monotonic() - started) * 1000))
                raise
            else:
                self.log(stage, "finished", attempt=attempt + 1,
                         duration_ms=round((monotonic() - started) * 1000))
                return result
            finally:
                agent_deadline.reset(deadline_token)
                agent_trace.reset(trace_token)
        raise RuntimeError("Agent retry loop finished without a result")


class Orchestrator:
    """One local application process owns writes to a session directory."""

    def __init__(
        self, root: Path, vision: VisionAgent, docs: DocsAgent,
        *, call_timeout: float = 60, turn_timeout: float = 90,
        clarification_timeout: float = 20, vision_timeout: float | None = None,
    ) -> None:
        if not (0 < call_timeout <= 600 and 0 < turn_timeout <= 900
                and 0 < clarification_timeout <= 300
                and (vision_timeout is None or 0 < vision_timeout <= turn_timeout)):
            raise ValueError("Invalid time budgets")
        self.files = Files(root)
        self.vision = vision
        self.docs = docs
        self.call_timeout = call_timeout
        self.turn_timeout = turn_timeout
        self.clarification_timeout = clarification_timeout
        self.vision_timeout = vision_timeout
        self._locks: dict[UUID, asyncio.Lock] = {}

    def new_session(self) -> SessionState:
        state = SessionState(id=uuid4())
        self._save(state)
        return state

    def get_session(self, session_id: UUID) -> SessionState:
        return SessionState.model_validate_json(
            (self.files.session(session_id) / "state.json").read_bytes()
        )

    def _save(self, state: SessionState) -> None:
        write_model(self.files.session(state.id) / "state.json", state)

    async def handle(
        self, session_id: UUID, event: Event, *,
        ocr: OcrAdapter | None = None, image_path: Path | None = None,
    ) -> SessionState:
        async with self._locks.setdefault(session_id, asyncio.Lock()):
            state = self.get_session(session_id)
            if event.id in state.processed:
                return state
            turn = self.files.turn(session_id, event.id)
            text_clarification = event.kind == "clarify" and not any(turn.glob("image.*"))
            seconds = (
                self.clarification_timeout if text_clarification else self.turn_timeout
            )
            budget = TurnBudget(self.files, session_id, event, seconds, self.call_timeout)
            previous_status = state.status
            if event.kind in {"approve", "reject"}:
                self._resolve_action(state, event, budget)
                write_model(turn / "input.json", event)
            else:
                self._validate_message(state, event)
                try:
                    if ocr is not None and image_path is not None:
                        recognized = await budget.call("ocr", ocr, image_path)
                        event = Event.model_validate({**event.model_dump(), "ocr": recognized})
                    await self._analyze(state, event, turn, budget)
                except Exception as error:
                    budget.log("workflow", "failed", error_type=type(error).__name__)
                    state.status = "failed"
                    if not state.pending:
                        state.reply = "Не удалось завершить анализ. Повторите текущий запрос."
                    else:
                        state.reply = "Не удалось завершить анализ. Ожидающее действие сохранено."
            if event.kind in {"approve", "reject"} or state.status in {"blocked", "failed"}:
                write_text(turn / "04_final_reply.md", state.reply + "\n")
            state.processed.append(event.id)
            self._save(state)
            budget.log("transition", state.status, previous_status=previous_status,
                       duration_ms=round((monotonic() - budget.started) * 1000), **budget.usage)
            return state

    @staticmethod
    def _validate_message(state: SessionState, event: Event) -> None:
        if event.kind == "clarify" and (
            state.question is None or state.question.id != event.target
            or (event.question_turn is not None and event.question_turn != state.netlist_turn)
        ):
            raise ValueError("No matching clarification question")
        if not event.text.strip() and not event.ocr.strip():
            raise ValueError("Empty message")
        if event.kit_item is not None and not event.kit_item.strip():
            raise ValueError("Empty kit item")

    async def _analyze(
        self, state: SessionState, event: Event, turn: Path, budget: TurnBudget
    ) -> None:
        budget.start("safety")
        screening = safety.run(turn, [
            ("user_input", event.text),
            ("image_ocr", event.ocr),
            ("user_input", event.kit_item or ""),
        ])
        budget.log("safety", "passed" if screening.is_safe else "blocked",
                   source=screening.source, threat_type=screening.threat_type)
        if not screening.is_safe:
            self._block(state)
            return

        write_model(turn / "input.json", event)
        if event.kind == "clarify" and state.netlist_turn is not None:
            previous = self.files.turn(state.id, state.netlist_turn) / "02_netlist.json"
            write_text(turn / "previous_netlist.json", previous.read_text(encoding="utf-8"))
        await budget.call(
            "vision", self.vision, turn, "02_netlist.json",
            stage_timeout=self.vision_timeout,
        )
        netlist = Netlist.model_validate_json((turn / "02_netlist.json").read_bytes())
        kit_item = event.kit_item
        if kit_item is None and event.kind == "clarify":
            kit_item = state.kit_item_candidate
        question = next((item for item in netlist.ambiguities if item.blocking), None)
        if question is not None:
            budget.start("tutor")
            reply = question.question
            if (turn / "02_annotated.jpg").is_file() and netlist.components:
                parts = ", ".join(f"{c.id} — {component_label(c.type)}" for c in netlist.components)
                reply = f"По фото распознаны: {parts}.\n\n{reply}"
            elif event.kind == "clarify" and state.question and state.question.id == question.id:
                if question.kind == "value" and any(
                    c.id == question.target and c.type == "resistor" for c in netlist.components
                ):
                    reply = (f"Речь о детали {question.target}. Её положение можно посмотреть на фото с "
                             "обозначениями, если оно доступно. Введите сопротивление в омах "
                             "одним числом или пришлите крупный снимок цветовых полос.")
                elif question.kind == "connection":
                    reply = (f"По этому ответу соединение {question.target} определить не удалось. "
                             "Пришлите крупный снимок, где видны вывод и оба конца провода.")
            if not safety.inspect("agent_output", reply).is_safe:
                self._block(state)
                return
            state.reply = tutor.run(turn, reply)
            state.netlist_turn = event.id
            state.question = question
            state.kit_item_candidate = kit_item
            state.pending = []
            state.status = "waiting_clarification"
            return

        await budget.call("docs_sim", self.docs, turn, "03_specs_and_sim.json")
        report = DiagnosticReport.model_validate_json(
            (turn / "03_specs_and_sim.json").read_bytes()
        )
        budget.start("evidence_safety")
        sources = [("agent_output", report.summary)]
        for item in report.evidence:
            sources.extend([(item.kind, item.text), (item.kind, item.source)])
        findings = [safety.inspect(source, value) for source, value in sources]
        unsafe = next((finding for finding in findings if not finding.is_safe), None)
        if unsafe is not None:
            write_model(turn / "03_evidence_safety.json", unsafe)
            budget.log("evidence_safety", "blocked", source=unsafe.source,
                       threat_type=unsafe.threat_type)
            self._block(state)
            return

        budget.start("tutor")
        state.reply = tutor.run(turn)
        state.netlist_turn = event.id
        state.question = None
        state.kit_item_candidate = None
        state.pending = []
        if report.risks:
            state.pending.append(PendingAction(id=uuid4(), kind="confirm_power_off"))
        if kit_item:
            state.pending.append(PendingAction(
                id=uuid4(), kind="save_kit_item", value=kit_item.strip()
            ))
        state.status = "waiting_confirmation" if state.pending else "done"

    @staticmethod
    def _block(state: SessionState) -> None:
        state.status = "blocked"
        state.reply = "Ввод или результат анализа заблокирован проверкой безопасности."

    def _resolve_action(self, state: SessionState, event: Event, budget: TurnBudget) -> None:
        action = next((item for item in state.pending if str(item.id) == event.target), None)
        if action is None:
            raise ValueError("No matching pending action")
        budget.start("confirmation")
        if event.kind == "approve":
            if action.kind == "save_kit_item" and action.value is not None:
                self.files.add_kit_item(action.value)
                state.reply += "\n\nДеталь сохранена в профиле."
            elif action.kind == "confirm_power_off":
                state.reply = state.reply.removeprefix(tutor.POWER_WARNING).lstrip()
                state.reply += (
                    "\n\nПри отключённом питании визуально проверьте, "
                    "нет ли лишней перемычки или видимых следов перегрева."
                )
        state.pending.remove(action)
        state.status = "waiting_confirmation" if state.pending else "done"
        budget.log("confirmation", event.kind, action_kind=action.kind)
