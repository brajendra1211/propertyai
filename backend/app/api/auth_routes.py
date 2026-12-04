"""Website sign-in by mobile number + OTP: /api/auth/otp/request, /otp/verify, /register, /me, /logout."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.admin.auth import client_ip
from app.core import accounts
from app.core.config import get_settings
from app.core.security import require_same_origin, session_user, used_today

router = APIRouter(prefix="/api/auth")


def _secure(request: Request) -> bool:
    return request.headers.get("x-forwarded-proto", request.url.scheme) == "https"


def _me(user: accounts.User) -> dict:
    return {"name": user.name, "phone": accounts.mask_phone(user.phone) if user.phone else None,
            "daily_limit": user.daily_limit,
            "used_today": used_today(user.tenant_id) if user.daily_limit is not None else None}


def _set_session(request: Request, response: Response, token: str, expires: datetime) -> None:
    response.set_cookie(accounts.SESSION_COOKIE, token, httponly=True, secure=_secure(request),
                        samesite="strict", path="/", expires=expires)


def _fail(e: accounts.LoginError):
    raise HTTPException(e.status, str(e))


@router.get("/config")
def auth_config():
    s = get_settings()
    return {"test_mode": accounts.otp_test_mode(), "signup_enabled": s.signup_enabled}


class OtpRequest(BaseModel):
    phone: str = Field(min_length=1, max_length=20)


@router.post("/otp/request")
def otp_request(req: OtpRequest, request: Request):
    require_same_origin(request)
    try:
        return accounts.request_otp(req.phone, client_ip(request))
    except accounts.LoginError as e:
        _fail(e)


class OtpVerify(BaseModel):
    phone: str = Field(min_length=1, max_length=20)
    code: str = Field(min_length=1, max_length=10)


@router.post("/otp/verify")
def otp_verify(req: OtpVerify, request: Request, response: Response):
    require_same_origin(request)
    try:
        out = accounts.verify_otp(req.phone, req.code, client_ip(request))
    except accounts.LoginError as e:
        _fail(e)
    if "registration_token" in out:
        return {"status": "register", "registration_token": out["registration_token"]}
    _set_session(request, response, out["token"], out["expires"])
    return {"status": "signed_in", "user": _me(out["user"])}


class Register(BaseModel):
    registration_token: str = Field(min_length=20, max_length=100)
    name: str = Field(min_length=1, max_length=120)


@router.post("/register")
def register(req: Register, request: Request, response: Response):
    require_same_origin(request)
    try:
        user, token, expires = accounts.register(req.registration_token, req.name, client_ip(request))
    except accounts.LoginError as e:
        _fail(e)
    _set_session(request, response, token, expires)
    return {"status": "signed_in", "user": _me(user)}


@router.post("/logout")
def logout(request: Request, response: Response):
    accounts.end_session(request.cookies.get(accounts.SESSION_COOKIE))
    response.delete_cookie(accounts.SESSION_COOKIE, path="/")
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    return _me(session_user(request))
