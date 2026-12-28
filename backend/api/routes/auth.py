"""Authentication routes — OIDC Authorization Code Flow with Microsoft Entra.

Routes mount under /api/v1/auth/* (prefix stacks with the /api/v1 mount in main.py).
"""

from __future__ import annotations

import logging
import time
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Request
from fastapi.responses import RedirectResponse, Response

from api.auth import (
    AuthError,
    build_auth_url,
    exchange_code_for_token,
    get_session_serializer,
    read_session,
)
from api.config import Settings, get_settings
from api.database import get_db, revoke_user_sessions, upsert_user

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


# ---------------------------------------------------------------------------
# GET /auth/login
# ---------------------------------------------------------------------------


@router.get("/login")
async def login(settings: Settings = Depends(get_settings)) -> Response:
    auth_uri, signed_flow = build_auth_url(settings)
    response = RedirectResponse(url=auth_uri, status_code=302)
    response.set_cookie(
        key="oauth_flow",
        value=signed_flow,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",  # "strict" would drop the cookie on the Entra callback redirect
        max_age=600,
        path="/api/v1/auth",  # scoped to /auth only — not sent on API calls
    )
    return response


# ---------------------------------------------------------------------------
# GET /auth/callback
# ---------------------------------------------------------------------------


@router.get("/callback")
async def callback(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> Response:
    signed_flow = request.cookies.get("oauth_flow")
    if not signed_flow:
        return _auth_error_redirect(settings, "Login state missing. Please try again.")

    try:
        user_id = exchange_code_for_token(
            settings=settings,
            signed_flow_cookie=signed_flow,
            auth_response=dict(request.query_params),
        )
    except AuthError as exc:
        logger.warning("Auth callback failed [%s]: %s", exc.code, exc.message)
        return _auth_error_redirect(settings, exc.message)

    async with get_db(settings.DB_PATH) as db:
        await upsert_user(db, user_id)

    session_value = get_session_serializer(settings).dumps({"user_id": user_id})

    response = RedirectResponse(url=settings.FRONTEND_URL, status_code=302)
    response.set_cookie(
        key="session",
        value=session_value,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="lax",
        max_age=settings.session_max_age_seconds,
        path="/",
    )
    # Clean up the transient flow cookie
    response.delete_cookie(key="oauth_flow", path="/api/v1/auth")
    return response


# ---------------------------------------------------------------------------
# POST /auth/logout
# ---------------------------------------------------------------------------


@router.post("/logout")
async def logout(request: Request, settings: Settings = Depends(get_settings)) -> Response:
    """Revoke every session for the caller, clear the cookie, redirect to the frontend.

    Always succeeds from the browser's point of view: a missing, expired or forged
    cookie just means there is nothing to revoke, and a revocation failure is logged
    rather than raised so the cookie is always cleared. 303 makes the browser follow the
    redirect with GET.
    """
    cookie = request.cookies.get("session")
    if cookie:
        try:
            session = read_session(settings, cookie)
        except AuthError:
            pass
        else:
            try:
                async with get_db(settings.DB_PATH) as db:
                    await revoke_user_sessions(db, session.user_id, int(time.time()))
            except Exception:
                # Still clear the cookie below; a DB hiccup must not leave the user signed in
                # to a browser that believes it logged out.
                logger.exception("Failed to revoke sessions for user %s on logout", session.user_id)

    response = RedirectResponse(url=settings.FRONTEND_URL, status_code=303)
    response.delete_cookie(key="session", path="/")
    return response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _auth_error_redirect(settings: Settings, message: str) -> RedirectResponse:
    """Redirect to the frontend with an auth_error query param.

    Used instead of a JSON 401 because the browser is mid-redirect during the
    OAuth dance — a JSON response would produce a blank page, not an error UI.
    The redirect destination is always FRONTEND_URL (server config), never a
    user-supplied URL, preventing open redirect attacks.
    """
    params = urlencode({"auth_error": message})
    return RedirectResponse(url=f"{settings.FRONTEND_URL}?{params}", status_code=302)
