"""Credential-derived authentication and role/tenant authorization helpers.

Supports:
1. Scoped credentials via API_KEY_SCOPES env var (comma-separated entries):
   `key_id:tenant_id:role:secret`  where role is `admin`, `user`, or `reader`.
2. Legacy shared keys via API_KEY / API_KEYS (mapped to DEFAULT_TENANT_ID, role=`admin`).
3. Explicit unauthenticated local-dev mode when no keys are configured.

Identity (tenant_id, role, key_id) is derived strictly from the verified credential —
never trusted from client-supplied headers.
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import List, Literal, Optional, Tuple

from app.utils.config import settings

Role = Literal["admin", "user", "reader"]
_VALID_ROLES = {"admin", "user", "reader"}


@dataclass(frozen=True)
class Principal:
    """Verified caller identity bound to every authenticated request."""

    key_id: str
    tenant_id: str
    role: Role
    authenticated: bool = True

    def can_write(self) -> bool:
        return self.role in ("admin", "user")

    def is_admin(self) -> bool:
        return self.role == "admin"

    def can_access_tenant(self, target_tenant_id: str) -> bool:
        return self.is_admin() or self.tenant_id == target_tenant_id


def load_scoped_credentials() -> List[Tuple[Principal, str]]:
    """Loads active (Principal, secret) entries from settings."""
    entries: List[Tuple[Principal, str]] = []

    raw_scopes = getattr(settings, "API_KEY_SCOPES", None)
    scopes_str = raw_scopes.get_secret_value().strip() if raw_scopes else ""
    if scopes_str:
        for item in scopes_str.split(","):
            parts = [p.strip() for p in item.split(":")]
            if len(parts) == 4:
                key_id, tenant_id, role, secret = parts
                if key_id and tenant_id and role in _VALID_ROLES and secret:
                    entries.append(
                        (
                            Principal(
                                key_id=key_id,
                                tenant_id=tenant_id,
                                role=role,  # type: ignore[arg-type]
                                authenticated=True,
                            ),
                            secret,
                        )
                    )

    for idx, secret in enumerate(settings.api_keys_list, start=1):
        entries.append(
            (
                Principal(
                    key_id=f"shared-{idx}",
                    tenant_id=settings.DEFAULT_TENANT_ID,
                    role="admin",
                    authenticated=True,
                ),
                secret,
            )
        )

    return entries


def is_auth_configured() -> bool:
    return len(load_scoped_credentials()) > 0


def authenticate_secret(provided_secret: str) -> Optional[Principal]:
    """Verifies candidate secret against all active credentials in constant time."""
    creds = load_scoped_credentials()
    if not creds:
        return Principal(
            key_id="local-dev",
            tenant_id=settings.DEFAULT_TENANT_ID,
            role="admin",
            authenticated=False,
        )
    if not provided_secret:
        return None

    matched: Optional[Principal] = None
    for principal, secret in creds:
        if hmac.compare_digest(provided_secret, secret):
            matched = principal
    return matched
