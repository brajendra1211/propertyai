"""Website sign-in: /api/auth/login, /logout, /me, /change-password."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.admin.auth import client_ip
from app.core import accounts
from app.core.security import session_user, used_today

router = APIRouter(prefix="/api/auth")


def _secure(request: Request) -> bool:
    return request.headers.get("x-forwarded-proto", request.url.scheme) == "https"


class LoginRequest(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=200)


def _me(user: accounts.User) -> dict:
    return {"email": user.email, "name": user.name, "must_change_password": user.must_change_password,
            "daily_limit": user.daily_limit,
            "used_today": used_today(user.tenant_id) if user.daily_limit is not None else None}


@router.post("/login")
def login(req: LoginRequest, request: Request, response: Response):
    try:
        user, token, expires = accounts.authenticate(req.email, req.password, client_ip(request))
    except accounts.LoginError as e:
        raise HTTPException(401, str(e))
    response.set_cookie(accounts.SESSION_COOKIE, token, httponly=True, secure=_secure(request),
                        samesite="strict", path="/", expires=expires)
    return _me(user)


@router.post("/logout")
def logout(request: Request, response: Response):
    accounts.end_session(request.cookies.get(accounts.SESSION_COOKIE))
    response.delete_cookie(accounts.SESSION_COOKIE, path="/")
    return {"ok": True}


@router.get("/me")
def me(request: Request):
    return _me(session_user(request, allow_password_change=True))


class ChangePassword(BaseModel):
    current_password: str = Field(min_length=1, max_length=200)
    new_password: str = Field(min_length=1, max_length=200)


@router.post("/change-password")
def change_password(req: ChangePassword, request: Request):
    user = session_user(request, allow_password_change=True)
    try:
        accounts.change_password(user, req.current_password, req.new_password,
                                 keep_token=request.cookies.get(accounts.SESSION_COOKIE))
    except accounts.LoginError as e:
        raise HTTPException(422, str(e))
    return {"ok": True}
