"""API-key auth. Every key maps to one tenant (law firm / builder / user).

Shared law corpus has tenant_id = NULL and is visible to everyone; a tenant's
uploaded documents are only ever visible to that tenant.

Replace with proper JWT/OAuth before going to production.
"""
import hmac
from dataclasses import dataclass

from fastapi import Header, HTTPException

from app.core.config import get_settings


@dataclass(frozen=True)
class Principal:
    tenant_id: str


def get_principal(x_api_key: str = Header(default="")) -> Principal:
    for key, tenant in get_settings().api_key_map().items():
        if x_api_key and hmac.compare_digest(x_api_key, key):
            return Principal(tenant_id=tenant)
    raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
