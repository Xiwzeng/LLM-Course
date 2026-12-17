"""Bounded in-memory conversations and session document sources."""

from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, field
import re
from threading import Lock
from time import monotonic
from uuid import uuid4

from .retrieval import Passage


HISTORY_TURNS = 6
SESSION_IDLE_SECONDS = 7200
MAX_SESSIONS = 48
MAX_DOCUMENT_CHARS = 200_000
MAX_SESSION_DOCUMENT_CHARS = 600_000
MAX_SESSION_DOCUMENTS = 8
SECTION_LENGTH = 1600


class SessionMissing(LookupError):
    pass


class SessionCapacity(ValueError):
    pass


@dataclass
class Document:
    title: str
    size: int
    passages: dict[str, Passage]


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid4().hex)
    lock: Lock = field(default_factory=Lock)
    touched: float = field(default_factory=monotonic)
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_TURNS))
    topic: str = ''
    documents: list[Document] = field(default_factory=list)

    def check_document_capacity(self, document):
        if (len(self.documents) >= MAX_SESSION_DOCUMENTS
                or sum(item.size for item in self.documents) + document.size > MAX_SESSION_DOCUMENT_CHARS):
            raise SessionCapacity('The conversation is at its document storage limit.')

    def source(self, chunk_id):
        for document in self.documents:
            if chunk_id in document.passages:
                return document.passages[chunk_id]
        return None


class SessionStore:
    def __init__(self):
        self._sessions = {}
        self._lock = Lock()

    def _expire(self, now):
        for key, session in list(self._sessions.items()):
            if now - session.touched > SESSION_IDLE_SECONDS and not session.lock.locked():
                del self._sessions[key]

    def create(self):
        with self._lock:
            now = monotonic()
            self._expire(now)
            if len(self._sessions) >= MAX_SESSIONS:
                raise SessionCapacity('The local Demo has reached its session limit.')
            session = Session(touched=now)
            self._sessions[session.id] = session
            return session

    def get(self, session_id):
        with self._lock:
            now = monotonic()
            self._expire(now)
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionMissing()
            session.touched = now
            return session

    def remove(self, session_id):
        with self._lock:
            self._sessions.pop(session_id, None)


def make_document(session_id, title, text):
    doc_id = 'sessiondoc-' + uuid4().hex
    breaks = [match.start() for match in re.finditer('\n', text)]
    passages = {}
    start = 0
    while start < len(text):
        end = min(start + SECTION_LENGTH, len(text))
        if end < len(text):
            boundary = text.rfind('\n', start + SECTION_LENGTH // 2, end)
            if boundary >= 0:
                end = boundary + 1
        section = text[start:end]
        if section.strip():
            chunk_number = len(passages) + 1
            chunk_id = f'{doc_id}:p{chunk_number:03}'
            first_line = bisect_right(breaks, start - 1) + 1
            last_line = bisect_right(breaks, end - 2) + 1
            meta = {
                'doc_id': doc_id, 'title': title, 'session_id': session_id, 'source_url': '', 'source_type': 'session',
                'source_revision': doc_id, 'source_split': 'session', 'source_file': title,
                'source_line': first_line, 'source_answer_index': 1, 'source_license': '会话文档',
                'char_start': start, 'char_end': end,
                'paragraph_start': first_line, 'paragraph_end': max(first_line, last_line),
            }
            passages[chunk_id] = Passage(chunk_id, section, meta)
        start = end
    return Document(title, len(text), passages)
