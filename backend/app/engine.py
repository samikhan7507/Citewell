"""
Everything heavy the API needs, loaded once and shared: the embedding model, the sample-document
index, the answer generator, and the in-memory upload sessions.

The model loads on a background thread so the server answers /health immediately (hosts such as
Render require the port to open quickly). Until it finishes, questions get a clear "warming up"
response instead of a hang.
"""

import logging
import threading
from typing import Callable, Optional

from citewell import config
from app.sessions import AnswerLog, UploadSessions
from app.settings import Settings

logger = logging.getLogger(__name__)


class Engine:
    def __init__(self, settings: Settings, embedder_factory: Optional[Callable] = None, demo_factory: Optional[Callable] = None):
        self.settings = settings
        self._embedder_factory = embedder_factory
        self._demo_factory = demo_factory
        self.embedder = None
        self.demo_retriever = None
        self.state = "starting"  # starting -> ready | error
        self.error = ""
        self.jobs = threading.BoundedSemaphore(settings.max_concurrent_jobs)
        self.uploads = UploadSessions(ttl_seconds=settings.upload_session_ttl_minutes * 60)
        self.answers = AnswerLog()
        self._shared_generator = None
        self._generator_lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def warm_up(self) -> None:
        """Load the embedding model and the sample index. Safe to call once, in a thread."""
        try:
            embedder_factory = self._embedder_factory
            demo_factory = self._demo_factory
            if embedder_factory is None:
                from citewell.embeddings.embedder import Embedder as embedder_factory
            if demo_factory is None:
                from citewell.services.demo_index import get_demo_retriever as demo_factory
            self.embedder = embedder_factory()
            self.demo_retriever = demo_factory(self.embedder)
            self.state = "ready"
            logger.info("Engine ready (embedding model: %s)", getattr(self.embedder, "model_name", "?"))
        except Exception as exc:  # reported via /health; the server itself keeps running
            logger.exception("Engine failed to start")
            self.error = type(exc).__name__
            self.state = "error"

    def start_warmup_thread(self) -> threading.Thread:
        thread = threading.Thread(target=self.warm_up, name="engine-warmup", daemon=True)
        thread.start()
        return thread

    def generator(self, user_key: Optional[str] = None):
        """A generator using the visitor's own key if given, else the server's shared key."""
        from citewell.generation.generator import GenerationError, Generator

        if user_key:
            return Generator(api_key=user_key)
        if not config.GROQ_API_KEY:
            raise GenerationError("This server has no language-model key configured. Ask the admin to set GROQ_API_KEY.")
        with self._generator_lock:
            if self._shared_generator is None:
                self._shared_generator = Generator()
            return self._shared_generator
