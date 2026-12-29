"""Saved LLM answers, so refining a flow doesn't spend a call on a prompt already answered.

``get_llm`` gives the chat model a :class:`SavedAnswers` cache when ``run_mode`` is ``saved`` or ``offline``.
An answer is found only for exactly the same prompt, model and temperature, so a changed prompt is never
answered with an old text. Each answer is one JSON file named after a hash of its prompt:

* ``src/data/saved_responses/`` is committed. ``src/data/build_saved_answers.py`` fills it, using a made-up profile.
* ``logs/saved-answers/`` is gitignored. Everything the running app saves goes here, because an answer can
  mention the user's name or figures.

Files hold the answer, the model and the date, never the prompt. A saved answer reports no tokens: it cost none.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.caches import BaseCache
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, Generation
from pydantic import BaseModel

from src.core.base_agent import LLMUnavailable
from src.core.config import REPO_ROOT
from src.core.logger import log_event

COMMITTED_DIR = REPO_ROOT / "src" / "data" / "saved_responses"
LOCAL_DIR = REPO_ROOT / "logs" / "saved-answers"


class SavedAnswers(BaseCache):
    """A LangChain cache over the two folders. With ``may_call`` false, a prompt with no saved answer
    raises ``LLMUnavailable``, which every agent already handles with its no-LLM answer."""

    def __init__(self, model: str, temperature: float, *, may_call: bool,
                 read_from: Sequence[Path] | None = None, save_to: Path | None = None):
        self.model, self.temperature, self.may_call = model, temperature, may_call
        self.read_from = tuple(read_from or (COMMITTED_DIR, LOCAL_DIR))
        self.save_to = save_to or LOCAL_DIR

    def _file_name(self, prompt: str, llm_string: str) -> str:
        # Of LangChain's description of the model, only the call's own options matter (such as the structured
        # output asked for); the rest changes with timeouts and library versions.
        options = llm_string.rpartition("---")[2]
        key = json.dumps([self.model, float(self.temperature), options, prompt])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32] + ".json"

    def lookup(self, prompt: str, llm_string: str) -> list[Generation] | None:
        name = self._file_name(prompt, llm_string)
        for folder in self.read_from:
            try:
                saved = json.loads((folder / name).read_text(encoding="utf-8"))
                answer = AIMessage(content=saved["content"],
                                   additional_kwargs={"parsed": saved["parsed"]} if saved.get("parsed") else {})
            except FileNotFoundError:
                continue
            except (OSError, ValueError, KeyError, TypeError) as exc:
                log_event("saved_answer_unreadable", level="WARNING", file=name, exception=type(exc).__name__)
                continue
            log_event("saved_answer", found=True)
            return [ChatGeneration(message=answer)]
        log_event("saved_answer", found=False)
        if not self.may_call:
            raise LLMUnavailable("no saved answer for this prompt")
        return None

    def update(self, prompt: str, llm_string: str, return_val: Sequence[Generation]) -> None:
        message = getattr(return_val[0], "message", None) if return_val else None
        if not isinstance(message, AIMessage) or not isinstance(message.content, str) or not message.content.strip():
            return
        parsed: Any = message.additional_kwargs.get("parsed")
        record = {
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": self.model,
            "content": message.content,
            "parsed": parsed.model_dump(mode="json") if isinstance(parsed, BaseModel) else parsed,
        }
        path = self.save_to / self._file_name(prompt, llm_string)
        part = path.with_suffix(f".{os.getpid()}.part")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            part.replace(path)
        except (OSError, TypeError, ValueError) as exc:   # the answer itself is fine, so the user still gets it
            log_event("saved_answer_not_written", level="WARNING", exception=type(exc).__name__)

    def clear(self, **kwargs: Any) -> None:
        raise NotImplementedError("delete the files in logs/saved-answers/ instead")
