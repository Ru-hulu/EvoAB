"""Transport-neutral call identity propagated into execution workers."""
from contextlib import contextmanager
from contextvars import ContextVar

_call = ContextVar("tool_call_identity", default=None)


current_role: ContextVar[str] = ContextVar("execution_role", default="")


current_role_run: ContextVar[str] = ContextVar("execution_role_run", default="")


@contextmanager
def execution_role(role: str, role_run: str | None = None):
    token = current_role.set(role or current_role.get())
    invocation = current_role_run.set(current_role_run.get() if role_run is None else role_run)
    try:
        yield
    finally:
        current_role_run.reset(invocation)
        current_role.reset(token)


def current_call():
    return dict(_call.get() or {})


@contextmanager
def call_context(call_id, batch_id=""):
    token = _call.set({"call_id": call_id, "batch_id": batch_id})
    try:
        yield
    finally:
        _call.reset(token)
