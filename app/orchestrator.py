import asyncio
import re
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import monotonic
from typing import TypeVar
from uuid import UUID, uuid4

from .agents import safety, tutor
from .agents.docs import DocsAgent
from .agents.vision import VisionAgent
from .schemas import DiagnosticReport, Event, Exchange, Netlist, PendingAction, SessionState
from .storage import Files, write_model, write_text
from .telemetry import TokenLimitReached, agent_trace, estimate_rub, report_stage, token_budget


class TransientAgentError(Exception):
    """Adapters may signal a retryable 429 or 5xx response."""


agent_deadline: ContextVar[float | None] = ContextVar("agent_deadline", default=None)
OcrAdapter = Callable[[Path], Awaitable[str]]
T = TypeVar("T")


class TurnBudget:
    def __init__(
        self, files: Files, state: SessionState, event: Event, seconds: float,
        call_timeout: float, max_tokens: int,
    ) -> None:
        self.files = files
        self.session_id = state.id
        self.state = state
        self.max_tokens = max_tokens
        self.event = event
        self.started = monotonic()
        self.deadline = self.started + seconds
        self.call_timeout = call_timeout
        self.steps = 0
        self.usage: dict[str, int] = {}
        self.cost: float | None = 0.0
        self.has_usage = False

    def remaining_tokens(self) -> int:
        return max(0, self.max_tokens - self.state.diagnosis_tokens)

    def log_agent_request(self, outcome: str, *, stage: str, **fields: object) -> None:
        if stage in {"vlm", "tutor_llm"} and (
            outcome == "finished" or "prompt_tokens" in fields or fields.get("http_status") == 200
        ):
            self.has_usage = True
            if "total_tokens" not in fields and "prompt_tokens" in fields and "completion_tokens" in fields:
                fields["total_tokens"] = fields["prompt_tokens"] + fields["completion_tokens"]
            cost = estimate_rub(stage, fields)
            if cost is not None:
                fields["estimated_rub"] = cost
            self.cost = self.cost + cost if self.cost is not None and cost is not None else None
        if stage in {"vlm", "tutor_llm"}:
            charge = fields.get("total_tokens")
            if not isinstance(charge, int):
                charge = fields.get("reserved_tokens", 0)
                if charge:
                    fields["estimated_usage"] = True
            self.state.diagnosis_tokens += charge
            fields["remaining_tokens"] = self.remaining_tokens()
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            count = fields.get(key)
            if type(count) is int:
                self.usage[key] = self.usage.get(key, 0) + count
        self.log(stage, outcome, **fields)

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
            report_stage(stage)
            if output is not None:
                (argument / output).unlink(missing_ok=True)
            timeout = min(stage_timeout or self.call_timeout, self.deadline - monotonic())
            trace_token = agent_trace.set(partial(
                self.log_agent_request, attempt=attempt + 1,
                stage="tutor_llm" if stage == "tutor" else "vlm",
            ))
            deadline_token = agent_deadline.set(monotonic() + timeout)
            tokens = token_budget.set(self.remaining_tokens)
            try:
                result = await asyncio.wait_for(agent(argument), timeout=timeout)
            except TokenLimitReached:
                self.log(stage, "skipped", reason="diagnosis_token_limit",
                         duration_ms=round((monotonic() - started) * 1000))
                raise
            except TransientAgentError:
                self.log(stage, "transient_error", attempt=attempt + 1,
                         duration_ms=round((monotonic() - started) * 1000))
                delay = 0.1 * 2**attempt
                if stage == "tutor" or attempt == 2 or self.deadline - monotonic() <= delay:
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
                token_budget.reset(tokens)
                agent_deadline.reset(deadline_token)
                agent_trace.reset(trace_token)
        raise RuntimeError("Agent retry loop finished without a result")


class Orchestrator:
    """One local application process owns writes to a session directory."""

    def __init__(
        self, root: Path, vision: VisionAgent, docs: DocsAgent,
        *, call_timeout: float = 60, turn_timeout: float = 90,
        clarification_timeout: float = 20, vision_timeout: float | None = None,
        text_agent: tutor.TextAgent | None = None,
        diagnosis_max_tokens: int = 64000, max_clarifications: int = 4,
    ) -> None:
        if diagnosis_max_tokens <= 0 or max_clarifications < 0:
            raise ValueError("Invalid diagnosis limits")
        self.diagnosis_max_tokens = diagnosis_max_tokens
        self.max_clarifications = max_clarifications
        if not (0 < call_timeout <= 600 and 0 < turn_timeout <= 900
                and 0 < clarification_timeout <= 300
                and (vision_timeout is None or 0 < vision_timeout <= turn_timeout)):
            raise ValueError("Invalid time budgets")
        self.files = Files(root)
        self.vision = vision
        self.docs = docs
        self.text_agent = text_agent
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
            budget = TurnBudget(self.files, state, event, seconds, self.call_timeout,
                                self.diagnosis_max_tokens)
            previous_status = state.status
            if event.kind in {"approve", "reject"}:
                try:
                    self._resolve_action(state, event, budget)
                except Exception as error:
                    budget.log("confirmation", "failed", error_type=type(error).__name__)
                    raise
                write_model(turn / "input.json", event)
            else:
                self._validate_message(state, event)
                hazard = safety.has_hazard(event.text) or (event.kind == "clarify" and state.hazard)
                if hazard:
                    budget.log("hazard", "warning")
                try:
                    if ocr is not None and image_path is not None:
                        recognized = await budget.call("ocr", ocr, image_path)
                        event = Event.model_validate({**event.model_dump(), "ocr": recognized})
                    await self._analyze(state, event, turn, budget, hazard)
                except TokenLimitReached:
                    self._stop(state, budget, "tokens")
                except Exception as error:
                    budget.log("workflow", "failed", error_type=type(error).__name__)
                    state.status = "failed"
                    if not state.pending:
                        state.reply = "Не удалось завершить анализ. Повторите текущий запрос."
                    else:
                        state.reply = "Не удалось завершить анализ. Ожидающее действие сохранено."
                if state.status in {"blocked", "failed", "limit_reached"}:
                    if hazard:
                        state.reply = safety.HAZARD_WARNING + "\n\n" + state.reply
                else:
                    state.recent = [*state.recent[-3:], Exchange(
                        user=event.text[:800], assistant=state.reply[:1000],
                    )]
            if event.kind in {"approve", "reject"} or state.status in {"blocked", "failed", "limit_reached"}:
                write_text(turn / "04_final_reply.md", state.reply + "\n")
            state.processed.append(event.id)
            state.metrics = {"duration_ms": round((monotonic() - budget.started) * 1000), **budget.usage}
            state.metrics.update(diagnosis_tokens=state.diagnosis_tokens,
                                 remaining_tokens=budget.remaining_tokens(),
                                 max_tokens=self.diagnosis_max_tokens,
                                 clarification_count=state.clarification_count,
                                 max_clarifications=self.max_clarifications)
            if budget.has_usage and budget.cost is not None:
                state.metrics["estimated_rub"] = round(budget.cost, 8)
            self._save(state)
            budget.log("transition", state.status, previous_status=previous_status,
                       **state.metrics)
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
        self, state: SessionState, event: Event, turn: Path, budget: TurnBudget, hazard: bool
    ) -> None:
        started = budget.start("safety")
        screening = safety.run(turn, [
            ("user_input", event.text),
            ("image_ocr", event.ocr),
            ("user_input", event.kit_item or ""),
        ])
        budget.log("safety", "passed" if screening.is_safe else "blocked",
                   source=screening.source, threat_type=screening.threat_type,
                   duration_ms=round((monotonic() - started) * 1000))
        if not screening.is_safe:
            self._block(state)
            return

        write_model(turn / "input.json", event)
        # A question about a completed report must not erase pending approvals or rerun tools.
        follow_up = (
            self.text_agent is not None and event.kind == "message"
            and state.status in {"done", "waiting_confirmation"} and state.netlist_turn is not None
            and not event.kit_item and not any(turn.glob("image.*")) and not hazard
            and re.match(r"^(?:а\s+)?(?:почему|объясни|поясни|что значит|что это|откуда|расскажи подробнее)\b",
                         event.text.strip(), re.I) is not None
        )
        state.hazard = state.hazard if follow_up else hazard
        if not follow_up and (event.kind == "message" or not state.symptom):
            state.symptom = event.text
        if not follow_up and event.kind == "message":
            state.diagnosis_tokens = 0
            state.clarification_count = 0
        if event.kind == "clarify" and state.netlist_turn is not None:
            previous = self.files.turn(state.id, state.netlist_turn) / "02_netlist.json"
            write_text(turn / "previous_netlist.json", previous.read_text(encoding="utf-8"))
        if follow_up:
            previous_turn = self.files.turn(state.id, state.netlist_turn)
            for name in ("02_netlist.json", "03_specs_and_sim.json"):
                write_text(turn / name, (previous_turn / name).read_text(encoding="utf-8"))
            budget.log("report_context", "reused", source_turn=str(state.netlist_turn))
        else:
            await budget.call(
                "vision", self.vision, turn, "02_netlist.json",
                stage_timeout=self.vision_timeout,
            )
        netlist = Netlist.model_validate_json((turn / "02_netlist.json").read_bytes())
        if not safety.safe_data(netlist.model_dump()):
            budget.log("netlist_safety", "blocked")
            self._block(state)
            return
        kit_item = event.kit_item
        if kit_item is None and event.kind == "clarify":
            kit_item = state.kit_item_candidate
        question = next((item for item in netlist.ambiguities if item.blocking), None)
        if question is not None:
            if state.clarification_count >= self.max_clarifications:
                self._stop(state, budget, "clarifications")
                return
            reply = question.question
            if event.kind == "clarify" and state.question and state.question.id == question.id:
                if question.kind == "value" and any(
                    c.id == question.target and c.type == "resistor" for c in netlist.components
                ):
                    reply = (f"Речь о детали {question.target}. Её положение можно посмотреть на фото с "
                             "обозначениями, если оно доступно. Введите сопротивление в омах "
                             "одним числом или пришлите крупный снимок цветовых полос.")
                elif question.kind == "connection":
                    reply = (f"По этому ответу соединение {question.target} определить не удалось. "
                             "Пришлите крупный снимок, где видны вывод и оба конца провода.")
            if safety.unsafe_output(reply):
                budget.log("question_safety", "blocked")
                self._block(state)
                return
            state.reply = await self._reply(state, event, turn, budget, netlist, question=reply)
            state.clarification_count += 1
            state.netlist_turn = event.id
            state.question = question
            state.kit_item_candidate = kit_item
            state.pending = []
            state.status = "waiting_clarification"
            return

        if not follow_up:
            await budget.call("docs_sim", self.docs, turn, "03_specs_and_sim.json")
        report = DiagnosticReport.model_validate_json(
            (turn / "03_specs_and_sim.json").read_bytes()
        )
        started = budget.start("evidence_safety")
        sources = [("agent_output", report.summary)]
        for item in report.evidence:
            sources.extend([(item.kind, item.text), (item.kind, item.source)])
        findings = [safety.inspect(source, value) for source, value in sources]
        unsafe = next((finding for finding in findings if not finding.is_safe), None)
        if unsafe is not None:
            write_model(turn / "03_evidence_safety.json", unsafe)
            budget.log("evidence_safety", "blocked", source=unsafe.source,
                       threat_type=unsafe.threat_type, duration_ms=round((monotonic() - started) * 1000))
            self._block(state)
            return

        budget.log("evidence_safety", "passed", duration_ms=round((monotonic() - started) * 1000))
        state.reply = await self._reply(state, event, turn, budget, netlist, report=report,
                                        follow_up=follow_up)
        state.netlist_turn = event.id
        if follow_up:
            return
        state.question = None
        state.kit_item_candidate = None
        state.pending = []
        if report.risks or state.hazard:
            state.pending.append(PendingAction(id=uuid4(), kind="confirm_power_off"))
        if kit_item:
            state.pending.append(PendingAction(
                id=uuid4(), kind="save_kit_item", value=kit_item.strip()
            ))
        state.status = "waiting_confirmation" if state.pending else "done"

    async def _reply(
        self, state: SessionState, event: Event, turn: Path, budget: TurnBudget,
        netlist: Netlist, question: str | None = None, report: DiagnosticReport | None = None,
        follow_up: bool = False,
    ) -> str:
        agent = self.text_agent
        explanation = ""
        if agent is None or any(q.id == "Q_VLM_RETRY" for q in netlist.ambiguities):
            started = budget.start("tutor")
            budget.log("tutor", "local", duration_ms=round((monotonic() - started) * 1000))
        else:
            async def generate(_: Path) -> str:
                data = tutor.context(state, event, self.files.profile(), netlist, question, report)
                data["previous_report"] = follow_up
                if len(str(data)) > 32000 or not safety.safe_data(data):
                    budget.log("tutor_context", "blocked")
                    raise ValueError("Invalid tutor context")
                budget.log("tutor_context", "ready", history_pairs=len(state.recent),
                           has_profile=any(data["profile"].values()), clarification=bool(question))
                answer = (await agent(data)).strip()
                if not answer or len(answer) > 2500 or safety.unsafe_output(answer):
                    budget.log("tutor_safety", "blocked")
                    raise ValueError("Unsafe tutor reply")
                return answer

            try:
                if not budget.remaining_tokens():
                    raise TokenLimitReached
                explanation = await budget.call("tutor", generate, turn)
            except TokenLimitReached:
                budget.log("tutor", "fallback", reason="diagnosis_token_limit")
                explanation = "Бюджет модели исчерпан. Показываю доступные данные без дополнительного объяснения."
            except Exception as error:
                budget.log("tutor", "fallback", error_type=type(error).__name__)
        return tutor.run(turn, question, explanation, state.hazard, follow_up)

    @staticmethod
    def _stop(state: SessionState, budget: TurnBudget, reason: str) -> None:
        budget.log("diagnosis_limit", "reached", reason=reason)
        state.status = "limit_reached"
        state.question = None
        state.kit_item_candidate = None
        state.netlist_turn = None
        cause = "Достигнут лимит уточнений." if reason == "clarifications" else "Недостаточно токенов для анализа."
        state.reply = (f"{cause} Данных для надёжной диагностики не хватает. "
                       "Начните новую проверку с чётким фото сверху, описанием симптома и номиналами деталей.")

    @staticmethod
    def _block(state: SessionState) -> None:
        state.status = "blocked"
        state.reply = "Ввод или результат анализа заблокирован проверкой безопасности."

    def _resolve_action(self, state: SessionState, event: Event, budget: TurnBudget) -> None:
        action = next((item for item in state.pending if str(item.id) == event.target), None)
        if action is None:
            raise ValueError("No matching pending action")
        started = budget.start("confirmation")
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
        budget.log("confirmation", event.kind, action_kind=action.kind,
                   duration_ms=round((monotonic() - started) * 1000))
