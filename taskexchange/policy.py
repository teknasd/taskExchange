"""Runtime policy checks for tool-backed task execution."""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import urlparse

from taskexchange.models import PermissionEnvelope


class PolicyViolation(Exception):
    """Raised when an executor attempts an action outside its policy envelope."""


def can_access_url(url: str, permissions: PermissionEnvelope) -> bool:
    if not permissions.network:
        return False
    host = urlparse(url).netloc.lower()
    allowed = [domain.lower() for domain in permissions.allowed_domains if domain]
    if not allowed:
        return True
    return any(host == domain or host.endswith(f".{domain}") for domain in allowed)


def require_url_access(url: str, permissions: PermissionEnvelope) -> None:
    if not can_access_url(url, permissions):
        raise PolicyViolation(f"URL is outside allowed domains or network is disabled: {url}")


def can_write_path(path: Path, permissions: PermissionEnvelope) -> bool:
    target = path.resolve()
    roots = permissions.write_roots or ["downloads"]
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
        try:
            target.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def require_write_path(path: Path, permissions: PermissionEnvelope) -> None:
    if not can_write_path(path, permissions):
        raise PolicyViolation(f"Write path is outside allowed roots: {path}")


def require_page_limit(count: int, permissions: PermissionEnvelope) -> None:
    if count > permissions.max_pages:
        raise PolicyViolation(f"Page limit exceeded: {count} > {permissions.max_pages}")


def require_runtime(start_time: float, permissions: PermissionEnvelope) -> None:
    if permissions.max_runtime_s and time.perf_counter() - start_time > permissions.max_runtime_s:
        raise PolicyViolation(f"Runtime limit exceeded: {permissions.max_runtime_s}s")
