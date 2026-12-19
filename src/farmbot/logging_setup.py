from __future__ import annotations

import logging
import sys
import threading
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_LOG_LOCK = threading.Lock()
_LOG_FORMAT = "%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s"
_HOOKS_INSTALLED = False
_HOOK_LOGGER_NAME = "farmbot"
_ORIG_SYS_EXCEPTHOOK: Any = None
_ORIG_THREADING_EXCEPTHOOK: Any = None


def configure_logging(data_dir: Path | str, level: int = logging.INFO) -> Path:
    """Idempotently configure rotating file logging for the 'farmbot' logger."""
    log_path = Path(data_dir) / "farmbot.log"
    resolved_target = log_path.resolve()

    with _LOG_LOCK:
        logger = logging.getLogger("farmbot")
        logger.setLevel(level)

        matching: RotatingFileHandler | None = None
        stale: list[logging.Handler] = []
        for handler in list(logger.handlers):
            if not getattr(handler, "_farmbot_managed", False):
                continue
            if isinstance(handler, RotatingFileHandler):
                try:
                    existing_path = Path(handler.baseFilename).resolve()
                except OSError:
                    existing_path = None
                if existing_path == resolved_target and matching is None:
                    matching = handler
                    continue
            stale.append(handler)

        for handler in stale:
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

        if matching is not None:
            matching.setLevel(level)
            return log_path

        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handler = RotatingFileHandler(
                str(log_path),
                maxBytes=2_000_000,
                backupCount=3,
                encoding="utf-8",
            )
            handler.setLevel(level)
            handler.setFormatter(logging.Formatter(_LOG_FORMAT))
            setattr(handler, "_farmbot_managed", True)
            logger.addHandler(handler)
        except OSError as exc:
            try:
                sys.stderr.write(f"farmbot: failed to open log file {log_path}: {exc}\n")
            except Exception:
                pass
            if not any(isinstance(h, logging.NullHandler) for h in logger.handlers):
                null_handler = logging.NullHandler()
                setattr(null_handler, "_farmbot_managed", True)
                logger.addHandler(null_handler)

        return log_path


def _sys_excepthook(exc_type: type[BaseException], exc_value: BaseException, exc_tb: Any) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        if _ORIG_SYS_EXCEPTHOOK is not None:
            _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)
        return
    try:
        logging.getLogger(_HOOK_LOGGER_NAME).critical(
            "Uncaught main-thread exception",
            exc_info=(exc_type, exc_value, exc_tb),
        )
    except Exception:
        pass
    if _ORIG_SYS_EXCEPTHOOK is not None:
        _ORIG_SYS_EXCEPTHOOK(exc_type, exc_value, exc_tb)


def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
    if args.exc_type is not None and issubclass(args.exc_type, KeyboardInterrupt):
        if _ORIG_THREADING_EXCEPTHOOK is not None:
            _ORIG_THREADING_EXCEPTHOOK(args)
        return
    try:
        thread_name = args.thread.name if args.thread is not None else "unknown"
        logging.getLogger(_HOOK_LOGGER_NAME).critical(
            "Uncaught exception in thread %s",
            thread_name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
    except Exception:
        pass
    if _ORIG_THREADING_EXCEPTHOOK is not None:
        _ORIG_THREADING_EXCEPTHOOK(args)


def install_exception_hooks(logger_name: str = "farmbot") -> None:
    """Install idempotent main-thread and worker-thread exception logging hooks."""
    global _HOOKS_INSTALLED, _HOOK_LOGGER_NAME, _ORIG_SYS_EXCEPTHOOK, _ORIG_THREADING_EXCEPTHOOK
    with _LOG_LOCK:
        _HOOK_LOGGER_NAME = logger_name
        if _HOOKS_INSTALLED:
            return
        _ORIG_SYS_EXCEPTHOOK = sys.excepthook
        _ORIG_THREADING_EXCEPTHOOK = getattr(threading, "excepthook", None)
        sys.excepthook = _sys_excepthook
        if hasattr(threading, "excepthook"):
            threading.excepthook = _threading_excepthook
        _HOOKS_INSTALLED = True
