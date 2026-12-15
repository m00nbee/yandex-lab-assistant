from __future__ import annotations

from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_PROFILE_ITEM = 120
MAX_PROFILE_ITEMS = 100


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Component(Contract):
    id: str
    type: str
    pins: list[str]
    params: dict[str, float] = Field(default_factory=dict)


class Net(Contract):
    id: str
    pins: list[str]


class Ambiguity(Contract):
    id: str
    kind: str
    target: str
    blocking: bool = True
    question: str


class Netlist(Contract):
    schema_version: Literal["0.1"] = "0.1"
    board_type: Literal["breadboard", "pcb", "unknown"]
    components: list[Component]
    nets: list[Net]
    ambiguities: list[Ambiguity] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_connections(self) -> Netlist:
        component_ids = [component.id for component in self.components]
        net_ids = [net.id for net in self.nets]
        question_ids = [question.id for question in self.ambiguities]
        pins = [
            f"{component.id}.{pin}"
            for component in self.components
            for pin in component.pins
        ]
        linked_pins = [pin for net in self.nets for pin in net.pins]
        for values in (component_ids, net_ids, question_ids, pins, linked_pins):
            if len(values) != len(set(values)):
                raise ValueError("Duplicate ID or pin assignment")
        if not set(linked_pins).issubset(pins):
            raise ValueError("Net references an unknown pin")
        return self


class SafetyResult(Contract):
    is_safe: bool
    threat_type: str | None = None
    source: str
    sanitized_text: str | None = None


class Evidence(Contract):
    kind: Literal["rag", "web"]
    text: str
    source: str
    page: int | None = Field(default=None, ge=1)


class DiagnosticReport(Contract):
    summary: str
    evidence: list[Evidence] = Field(default_factory=list)
    risks: list[Literal["short_circuit", "overheating", "unsafe_voltage"]] = Field(
        default_factory=list
    )


class UserProfile(Contract):
    skill_level: str | None = None
    available_kit: list[str] = Field(default_factory=list)
    past_mistakes: list[str] = Field(default_factory=list)
    preferred_units: str | None = None


class PendingAction(Contract):
    id: UUID
    kind: Literal["save_kit_item", "confirm_power_off"]
    value: str | None = None


class Event(Contract):
    id: UUID = Field(default_factory=uuid4)
    kind: Literal["message", "clarify", "approve", "reject"]
    text: str = Field(default="", max_length=4000)
    target: str | None = None
    question_turn: UUID | None = None
    # Filled by the trusted image adapter, separately from the chat text.
    ocr: str = Field(default="", max_length=12000)
    kit_item: str | None = Field(default=None, min_length=1, max_length=MAX_PROFILE_ITEM)


class Exchange(Contract):
    user: str
    assistant: str


class SessionState(Contract):
    id: UUID
    status: Literal[
        "ready", "waiting_clarification", "waiting_confirmation",
        "done", "blocked", "failed", "limit_reached"
    ] = "ready"
    reply: str = ""
    netlist_turn: UUID | None = None
    question: Ambiguity | None = None
    kit_item_candidate: str | None = None
    pending: list[PendingAction] = Field(default_factory=list)
    processed: list[UUID] = Field(default_factory=list)
    recent: list[Exchange] = Field(default_factory=list)
    symptom: str = ""
    hazard: bool = False
    diagnosis_tokens: int = Field(default=0, ge=0)
    clarification_count: int = Field(default=0, ge=0)
    metrics: dict[str, int | float] = Field(default_factory=dict)
