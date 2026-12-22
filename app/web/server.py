"""FastAPI web chat over the orchestrator contract.

The page talks only to this JSON API. Images are stored in the turn directory as
image.<ext> before Orchestrator.handle runs, so Vision finds them next to input.json.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlsplit
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ValidationError

from ..agents import safety
from ..telemetry import progress_listener
from ..orchestrator import OcrAdapter, Orchestrator
from ..rag.index import IndexNotBuilt, load_index
from ..schemas import (
    MAX_PROFILE_ITEM, MAX_PROFILE_ITEMS, DiagnosticReport, Event, PendingAction,
    SessionState, UserProfile,
)

STATIC_DIR = Path(__file__).parent / "static"
MAX_IMAGE_BYTES = 10 * 1024 * 1024
CLIENT_COOKIE = "lab_client_id"
CLIENT_COOKIE_MAX_AGE = 365 * 24 * 3600
ACTION_LABELS = {
    "confirm_power_off": "Питание отключено, продолжить",
    "save_kit_item": "Сохранить в профиль",
}


def image_extension(data: bytes) -> str | None:
    """Trust file signatures, not the browser's content type."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


class Decision(BaseModel):
    decision: Literal["approve", "reject"]


class ChatLog:
    """Complete visible dialog history in data/sessions/{id}/chat.jsonl."""

    def __init__(self, orchestrator: Orchestrator) -> None:
        self.files = orchestrator.files

    def path(self, session_id: UUID) -> Path:
        return self.files.session(session_id) / "chat.jsonl"

    def read(self, session_id: UUID) -> list[dict]:
        path = self.path(session_id)
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

    def append(self, session_id: UUID, entry: dict) -> dict:
        entry = {"time": datetime.now(timezone.utc).isoformat(), **entry}
        with self.path(session_id).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry


def create_app(
    orchestrator: Orchestrator,
    *,
    docs_dir: Path,
    index_dir: Path | None = None,
    ocr: OcrAdapter | None = None,
    notice: str = "",
) -> FastAPI:
    app = FastAPI(title="AI-Лаборант", docs_url=None, redoc_url=None, openapi_url=None)
    files = orchestrator.files
    chat = ChatLog(orchestrator)
    docs_root = docs_dir.resolve()

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def get_client_id(request: Request) -> str | None:
        raw = request.cookies.get(CLIENT_COOKIE)
        if not raw:
            return None
        try:
            return str(UUID(raw))
        except ValueError:
            return None

    def set_client_cookie(response, request: Request, client_id: str) -> None:
        is_https = request.headers.get("x-forwarded-proto") == "https" or request.url.scheme == "https"
        response.set_cookie(
            CLIENT_COOKIE,
            client_id,
            max_age=CLIENT_COOKIE_MAX_AGE,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )

    def session_owner(session_id: UUID) -> str | None:
        path = files.session(session_id) / "owner.txt"
        if not path.is_file():
            return None
        owner = path.read_text(encoding="utf-8").strip()
        return owner or None

    def can_access_session(session_id: UUID, request: Request) -> bool:
        owner = session_owner(session_id)
        if owner is None:
            return True
        return owner == get_client_id(request)

    def load_state(session_id: UUID, request: Request | None = None) -> SessionState:
        if request is not None and not can_access_session(session_id, request):
            raise HTTPException(404, "Диалог не найден")
        try:
            return orchestrator.get_session(session_id)
        except FileNotFoundError:
            raise HTTPException(404, "Диалог не найден") from None

    def action_view(action: PendingAction) -> dict:
        label = ACTION_LABELS[action.kind]
        if action.kind == "save_kit_item" and action.value:
            label = f"{label}: {action.value}"
        return {"id": str(action.id), "kind": action.kind, "label": label}

    def state_view(state: SessionState) -> dict:
        return {
            "id": str(state.id),
            "status": state.status,
            "question": state.question.question if state.question else None,
            "question_turn": str(state.netlist_turn) if state.question and state.netlist_turn else None,
            "pending": [action_view(action) for action in state.pending],
            "readonly": session_owner(state.id) is None,
        }

    def source_url(kind: str, source: str, page: int | None) -> str | None:
        if kind == "rag":
            candidate = docs_root / source
            if Path(source).name == source and candidate.is_file():
                return f"/files/docs/{quote(source)}" + (f"#page={page}" if page else "")
            return None
        parts = urlsplit(source)
        # Only plain web links: a javascript: or data: source must never become a link.
        return source if parts.scheme in {"http", "https"} and parts.netloc else None

    def sources_for(state: SessionState, turn_id: UUID) -> list[dict]:
        """Sources of a reply only when that turn produced a diagnosis that passed safety."""
        if state.status in {"blocked", "failed"} or state.netlist_turn != turn_id:
            return []
        path = files.turn(state.id, turn_id) / "03_specs_and_sim.json"
        if not path.exists():
            return []
        report = DiagnosticReport.model_validate_json(path.read_bytes())
        return [
            {
                "kind": item.kind, "source": item.source, "page": item.page,
                "text": item.text, "url": source_url(item.kind, item.source, item.page),
            }
            for item in report.evidence
        ]

    @app.get("/")
    async def index(request: Request) -> FileResponse:
        response = FileResponse(STATIC_DIR / "index.html")
        if get_client_id(request) is None:
            set_client_cookie(response, request, str(uuid4()))
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/api/config")
    async def config() -> dict:
        return {"notice": notice, "max_image_bytes": MAX_IMAGE_BYTES,
                "hazard_pattern": safety.HAZARD_PATTERN, "hazard_warning": safety.HAZARD_WARNING}

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/sessions")
    async def list_sessions(request: Request) -> list[dict]:
        sessions = []
        for state_path in (files.root / "data/sessions").glob("*/state.json"):
            try:
                session_id = UUID(state_path.parent.name)
                if not can_access_session(session_id, request):
                    continue
                state = orchestrator.get_session(session_id)
            except (ValueError, ValidationError):
                continue
            first = next((m for m in chat.read(session_id) if m["role"] == "user"), None)
            title = (first["text"] if first else "Новый диалог")[:60]
            sessions.append({
                "id": str(session_id), "title": title, "status": state.status,
                "updated": state_path.stat().st_mtime,
            })
        return sorted(sessions, key=lambda item: item["updated"], reverse=True)

    @app.post("/api/sessions", status_code=201)
    async def new_session(request: Request) -> JSONResponse:
        client_id = get_client_id(request) or str(uuid4())
        state = orchestrator.new_session()
        (files.session(state.id) / "owner.txt").write_text(client_id, encoding="utf-8")
        response = JSONResponse(state_view(state), status_code=201)
        set_client_cookie(response, request, client_id)
        return response

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: UUID, request: Request) -> dict:
        state = load_state(session_id, request)
        messages = chat.read(session_id)
        for item in messages:
            if item.get("image") and item.get("turn"):
                item["annotated"] = (files.turn(session_id, UUID(item["turn"])) / "02_annotated.jpg").is_file()
        return {"state": state_view(state), "messages": messages}

    @app.get("/api/sessions/{session_id}/turns/{turn_id}/image")
    async def turn_image(session_id: UUID, turn_id: UUID, request: Request, annotated: bool = False) -> FileResponse:
        if not can_access_session(session_id, request):
            raise HTTPException(404, "Диалог не найден")
        turn = files.turn(session_id, turn_id)
        if annotated:
            path = turn / "02_annotated.jpg"
            if path.is_file():
                return FileResponse(path)
            raise HTTPException(404, "Разметка недоступна")
        for extension in ("jpg", "png", "webp"):
            if (turn / f"image.{extension}").is_file():
                return FileResponse(turn / f"image.{extension}")
        raise HTTPException(404, "Изображение не найдено")

    active: dict[tuple[UUID, UUID], str] = {}

    @app.get("/api/sessions/{session_id}/progress/{request_id}")
    async def progress(session_id: UUID, request_id: UUID, request: Request) -> dict:
        if not can_access_session(session_id, request):
            raise HTTPException(404, "Диалог не найден")
        return {"stage": active.get((session_id, request_id))}

    @app.post("/api/sessions/{session_id}/messages")
    async def send_message(
        session_id: UUID,
        request: Request,
        text: str = Form(""),
        kit_item: str = Form(""),
        question_turn: UUID | None = Form(None),
        image: UploadFile | None = File(None),
        request_id: UUID | None = Form(None),
    ) -> dict:
        state = load_state(session_id, request)
        if session_owner(session_id) is None:
            raise HTTPException(
                403,
                "Это общий демо-диалог — только для просмотра. Создайте новый диалог, чтобы написать сообщение.",
            )
        text = text.strip()
        if not text:
            raise HTTPException(400, "Опишите симптом или ответьте на вопрос текстом")
        if question_turn is not None and (
            state.question is None or state.netlist_turn != question_turn
        ):
            raise HTTPException(409, "Вопрос уже изменился. Откройте диалог заново.")
        data = b""
        extension = None
        if image is not None and image.filename:
            data = await image.read(MAX_IMAGE_BYTES + 1)
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "Фото больше 10 МБ")
            extension = image_extension(data)
            if extension is None:
                files.trace(
                    time=datetime.now(timezone.utc).isoformat(), session_id=str(session_id),
                    stage="web_upload", outcome="rejected", error_type="unsupported_image",
                )
                raise HTTPException(415, "Поддерживаются только JPEG, PNG и WebP")

        event_id = uuid4()
        turn = files.turn(session_id, event_id)
        image_path = None
        if extension is not None:
            image_path = turn / f"image.{extension}"
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(data)
        clarify = state.question is not None
        try:
            event = Event(
                id=event_id, kind="clarify" if clarify else "message", text=text,
                target=state.question.id if clarify else None,
                question_turn=state.netlist_turn if clarify else None,
                kit_item=kit_item.strip() or None,
            )
        except ValidationError as error:
            raise HTTPException(422, error.errors(include_url=False, include_context=False)) from None

        key = (session_id, request_id or event_id)
        if key in active:
            raise HTTPException(409, "Запрос уже обрабатывается")
        active[key] = "processing"

        def update_stage(stage: str) -> None:
            if key in active:
                active[key] = stage

        token = progress_listener.set(update_stage)
        try:
            state = await orchestrator.handle(session_id, event, ocr=ocr, image_path=image_path)
        except ValueError as error:
            raise HTTPException(409, str(error)) from None
        finally:
            progress_listener.reset(token)
            active.pop(key, None)
        user_entry = chat.append(session_id, {
            "role": "user", "text": text, "turn": str(event_id),
            "image": image_path is not None, "kit_item": event.kit_item,
            "annotated": (turn / "02_annotated.jpg").is_file(),
            "clarification": clarify,
        })
        reply = chat.append(session_id, {
            "role": "assistant", "text": state.reply, "turn": str(event_id),
            "status": state.status, "question": state.status == "waiting_clarification",
            "sources": sources_for(state, event_id),
            "metrics": state.metrics,
        })
        return {"state": state_view(state), "messages": [user_entry, reply]}

    @app.post("/api/sessions/{session_id}/actions/{action_id}")
    async def resolve_action(session_id: UUID, action_id: UUID, body: Decision, request: Request) -> dict:
        state = load_state(session_id, request)
        if session_owner(session_id) is None:
            raise HTTPException(
                403,
                "Это общий демо-диалог — только для просмотра. Создайте новый диалог.",
            )
        action = next((item for item in state.pending if item.id == action_id), None)
        if action is None:
            raise HTTPException(409, "Действие уже обработано или не найдено")
        before = state.reply
        event = Event(kind=body.decision, target=str(action_id))
        try:
            state = await orchestrator.handle(session_id, event)
        except ValueError as error:
            raise HTTPException(409, str(error)) from None
        mark = "✓" if body.decision == "approve" else "✗ Отклонено:"
        user_entry = chat.append(session_id, {
            "role": "user", "text": f"{mark} {action_view(action)['label']}", "action": True,
            "turn": str(event.id),
        })
        if state.reply.startswith(before):
            delta = state.reply[len(before):].strip()
        else:
            delta = state.reply.strip()
        reply = chat.append(session_id, {
            "role": "assistant", "status": state.status,
            "turn": str(event.id),
            "text": delta or ("Действие отклонено." if body.decision == "reject" else "Принято."),
        })
        return {"state": state_view(state), "messages": [user_entry, reply]}

    @app.get("/api/profile")
    async def get_profile() -> UserProfile:
        return files.profile()

    def trace_profile(outcome: str) -> None:
        files.trace(time=datetime.now(timezone.utc).isoformat(), stage="profile", outcome=outcome)

    @app.put("/api/profile")
    async def put_profile(profile: UserProfile) -> UserProfile:
        def clean(values: list[str]) -> list[str]:
            items = list(dict.fromkeys(value.strip() for value in values if value.strip()))
            if len(items) > MAX_PROFILE_ITEMS:
                raise HTTPException(400, f"Не больше {MAX_PROFILE_ITEMS} записей в списке")
            return items

        profile = UserProfile(
            skill_level=(profile.skill_level or "").strip() or None,
            available_kit=clean(profile.available_kit),
            past_mistakes=clean(profile.past_mistakes),
            preferred_units=(profile.preferred_units or "").strip() or None,
        )
        values = [profile.skill_level or "", profile.preferred_units or ""]
        values += profile.available_kit + profile.past_mistakes
        if any(len(value) > MAX_PROFILE_ITEM for value in values):
            raise HTTPException(400, f"Запись длиннее {MAX_PROFILE_ITEM} символов")
        # The profile is later read by the Tutor model: refuse to store an injection.
        if any(not safety.inspect("user_input", value).is_safe for value in values):
            trace_profile("blocked")
            raise HTTPException(400, "Запись заблокирована проверкой безопасности")
        files.update_profile(profile)
        trace_profile("updated")
        return profile

    @app.delete("/api/profile")
    async def clear_profile() -> UserProfile:
        files.clear_profile()
        trace_profile("cleared")
        return files.profile()

    @app.get("/api/rag/stats")
    async def rag_stats() -> dict:
        try:
            meta = load_index(index_dir).meta
        except IndexNotBuilt:
            return {"built": False}
        return {
            "built": True,
            **{key: meta[key] for key in (
                "total_documents", "total_pages", "total_chunks", "flagged_chunks",
                "embedding_model", "built_at",
            )},
        }

    @app.get("/api/rag/search")
    async def rag_search(q: str, top_k: int = 5) -> list[dict]:
        q = q.strip()
        if not q or len(q) > 300 or not 1 <= top_k <= 20:
            raise HTTPException(400, "Запрос от 1 до 300 символов, top_k от 1 до 20")
        try:
            hits = load_index(index_dir).search(q, top_k)
        except IndexNotBuilt:
            raise HTTPException(503, "Индекс не построен: python -m app.rag build") from None
        for hit in hits:
            hit["url"] = source_url("rag", hit["file"], hit["page_number"])
        return hits

    @app.get("/files/docs/{name}")
    async def document(name: str) -> FileResponse:
        path = (docs_root / name).resolve()
        if Path(name).name != name or path.parent != docs_root or path.suffix.lower() != ".pdf":
            raise HTTPException(404, "Документ не найден")
        if not path.is_file():
            raise HTTPException(404, "Документ не найден")
        return FileResponse(path, media_type="application/pdf", content_disposition_type="inline")

    return app
