"""API-key authentication with roles.

Keys come from AGENTOPS_KEYS="key1:alice:operator,key2:bob:admin". When no keys are configured the
service runs in open demo mode (user and role are taken from the request body, as before).
When keys ARE configured, identity and role come from the key only: the request body can never
grant itself a role, which is what makes the separation-of-duties rule enforceable.
"""
from __future__ import annotations

import hmac
import os
from dataclasses import dataclass

from fastapi import Header, HTTPException

from .tools import ROLE_ORDER


@dataclass(frozen=True)
class Principal:
    user: str
    role: str


def parse_keys(raw: str) -> dict[str, Principal]:
    keys: dict[str, Principal] = {}
    for part in filter(None, (p.strip() for p in raw.split(","))):
        try:
            key, user, role = part.split(":")
        except ValueError:
            raise ValueError(f"bad AGENTOPS_KEYS entry (want key:user:role): {part!r}") from None
        if role not in ROLE_ORDER:
            raise ValueError(f"unknown role {role!r}")
        keys[key] = Principal(user, role)
    return keys


def keys_from_env() -> dict[str, Principal]:
    return parse_keys(os.getenv("AGENTOPS_KEYS", ""))


def lookup(keys: dict[str, Principal], presented: str | None) -> Principal | None:
    if not presented:
        return None
    found = None
    for key, principal in keys.items():          # constant-time compare, no early exit
        if hmac.compare_digest(key.encode(), presented.encode()):
            found = principal
    return found


def make_dependency(keys: dict[str, Principal], min_role: str = "viewer"):
    """FastAPI dependency. Returns None in open demo mode, otherwise the authenticated Principal."""
    def dep(x_api_key: str | None = Header(None)) -> Principal | None:
        if not keys:
            return None
        principal = lookup(keys, x_api_key)
        if principal is None:
            raise HTTPException(401, "missing or invalid X-API-Key")
        if ROLE_ORDER[principal.role] < ROLE_ORDER[min_role]:
            raise HTTPException(403, f"role '{principal.role}' is not allowed here (needs {min_role})")
        return principal
    return dep
