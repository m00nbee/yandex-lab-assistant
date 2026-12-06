import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from uuid import UUID

from pydantic import BaseModel

from .schemas import MAX_PROFILE_ITEMS, UserProfile


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(content)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_model(path: Path, value: BaseModel) -> None:
    write_text(path, value.model_dump_json(indent=2) + "\n")


class Files:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.profile_path = root / "data/memory/user_profile.json"
        self.trace_path = root / "logs/trace.jsonl"
        self._profile_lock = RLock()

    def session(self, session_id: UUID) -> Path:
        return self.root / "data/sessions" / str(session_id)

    def turn(self, session_id: UUID, turn_id: UUID) -> Path:
        return self.session(session_id) / "turns" / str(turn_id)

    def profile(self) -> UserProfile:
        with self._profile_lock:
            if self.profile_path.exists():
                return UserProfile.model_validate_json(self.profile_path.read_bytes())
            return UserProfile()

    def update_profile(self, profile: UserProfile) -> None:
        with self._profile_lock:
            write_model(self.profile_path, profile)

    def clear_profile(self) -> None:
        with self._profile_lock:
            self.profile_path.unlink(missing_ok=True)

    def add_kit_item(self, item: str) -> None:
        with self._profile_lock:
            profile = self.profile()
            if item not in profile.available_kit:
                if len(profile.available_kit) >= MAX_PROFILE_ITEMS:
                    raise ValueError(f"В профиле уже {MAX_PROFILE_ITEMS} деталей. Освободите место и повторите.")
                profile.available_kit.append(item)
                self.update_profile(profile)

    def trace(self, **fields: object) -> None:
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(fields, ensure_ascii=False) + "\n")
