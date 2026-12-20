"""Non-blocking background task manager & Qt job queue with cancellation tokens."""

from __future__ import annotations

import threading
import uuid
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_cancelled(self) -> bool:
        return self._event.is_set()


class JobSignals(QObject):
    started = Signal(str, str)        # job_id, label
    progress = Signal(str, str)       # job_id, message
    finished = Signal(str, object)    # job_id, result
    failed = Signal(str, str)         # job_id, error
    queue_changed = Signal(int)       # active_count


class _JobRunnable(QRunnable):
    def __init__(
        self,
        job_id: str,
        label: str,
        fn: Callable[[CancellationToken, Callable[[str], None]], Any],
        signals: JobSignals,
        token: CancellationToken,
        on_cleanup: Callable[[str], None],
    ) -> None:
        super().__init__()
        self.job_id = job_id
        self.label = label
        self.fn = fn
        self.signals = signals
        self.token = token
        self.on_cleanup = on_cleanup
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            self.signals.started.emit(self.job_id, self.label)
        except RuntimeError:
            return
        try:
            res = self.fn(self.token, lambda msg: self._safe_progress(str(msg)))
            try:
                self.signals.finished.emit(self.job_id, res)
            except RuntimeError:
                pass
        except Exception as exc:
            try:
                self.signals.failed.emit(self.job_id, str(exc))
            except RuntimeError:
                pass
        finally:
            try:
                self.on_cleanup(self.job_id)
            except RuntimeError:
                pass

    def _safe_progress(self, msg: str) -> None:
        try:
            self.signals.progress.emit(self.job_id, msg)
        except RuntimeError:
            pass


class TaskManager(QObject):
    """Thread-pool background queue so the PySide6 UI thread never blocks."""

    def __init__(self, max_workers: int = 3, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(max(2, min(6, max_workers)))
        self.signals = JobSignals()
        self._lock = threading.Lock()
        self._active: Dict[str, tuple[str, CancellationToken]] = {}

    def submit(
        self,
        label: str,
        fn: Callable[[CancellationToken, Callable[[str], None]], Any],
        on_done: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> str:
        job_id = uuid.uuid4().hex[:10]
        token = CancellationToken()

        def cleanup(jid: str) -> None:
            with self._lock:
                self._active.pop(jid, None)
                cnt = len(self._active)
            self.signals.queue_changed.emit(cnt)

        with self._lock:
            self._active[job_id] = (label, token)
            cnt = len(self._active)
        self.signals.queue_changed.emit(cnt)

        if on_done:
            def _handle_done(jid: str, res: Any) -> None:
                if jid == job_id:
                    on_done(res)
            self.signals.finished.connect(_handle_done)
        if on_error:
            def _handle_err(jid: str, err: str) -> None:
                if jid == job_id:
                    on_error(err)
            self.signals.failed.connect(_handle_err)
        if on_progress:
            def _handle_prog(jid: str, msg: str) -> None:
                if jid == job_id:
                    on_progress(msg)
            self.signals.progress.connect(_handle_prog)

        runnable = _JobRunnable(job_id, label, fn, self.signals, token, cleanup)
        self.pool.start(runnable)
        return job_id

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            entry = self._active.get(job_id)
        if entry:
            entry[1].cancel()
            return True
        return False

    def cancel_all(self) -> None:
        with self._lock:
            tokens = [t for _lbl, t in self._active.values()]
        for t in tokens:
            t.cancel()

    def active_jobs(self) -> List[Dict[str, str]]:
        with self._lock:
            return [{"job_id": jid, "label": lbl} for jid, (lbl, _t) in self._active.items()]

    def wait_for_idle(self, timeout_ms: int = 3000) -> bool:
        return self.pool.waitForDone(timeout_ms)
