"""Job submission, status, result, list, and delete endpoints.

All routes require authentication — request.state.user_id is set by AuthMiddleware.
Ownership is enforced at the database query layer (get_job includes a user_id filter),
so URL manipulation cannot expose another user's jobs.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import AsyncIterator
from uuid import uuid4

import aiosqlite
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api.config import Settings, get_settings
from api.database import (
    create_job_within_limit,
    get_db,
    get_job,
    get_queue_position,
    list_user_jobs,
)
from api.middleware.rate_limit import RATE_LIMIT_WINDOW_HOURS, rate_limit_exceeded
from api.worker import ORPHANED_JOB_MESSAGE, TIMEOUT_MESSAGE_PREFIX
from focus_group.models.config import SessionConfig

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/jobs", tags=["jobs"])

_JOB_RETENTION_DAYS = 30
_TIMEOUT_MESSAGE = (
    "The simulation took too long and was stopped. Try fewer participants or questions."
)
_GENERIC_FAILURE_MESSAGE = "The simulation failed because of a server error. Please try again."


# ---------------------------------------------------------------------------
# Shared dependency
# ---------------------------------------------------------------------------


async def _get_db(settings: Settings = Depends(get_settings)) -> AsyncIterator[aiosqlite.Connection]:
    async with get_db(settings.DB_PATH) as db:
        yield db


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class JobSubmitRequest(BaseModel):
    config: SessionConfig


class JobSubmitResponse(BaseModel):
    job_id: str
    status: str
    estimated_position: int | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    created_at: str
    started_at: str | None
    completed_at: str | None
    expires_at: str
    queue_position: int | None
    error_message: str | None = None


class JobSummary(BaseModel):
    job_id: str
    status: str
    created_at: str
    expires_at: str
    participant_count: int | None
    total_turns: int | None
    consensus_level: str | None
    session_name: str | None = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


def _serialize_config(config: SessionConfig) -> str:
    """Serialize a submitted config for storage.

    `model` keeps only the fields the submitter actually set, so the worker can tell
    submitted sampling values from defaults (see api.config.resolve_sampling).
    """
    data = config.model_dump(mode="json")
    data["model"] = config.model.model_dump(mode="json", exclude_unset=True)
    return json.dumps(data)


def _public_error_message(row: aiosqlite.Row) -> str | None:
    """Explain a failure without returning the stored text.

    The jobs.error_message column holds raw exception text, which can include internal
    addresses or provider output, so only known causes are named.
    """
    if row["status"] != "failed":
        return None
    stored = row["error_message"] or ""
    if stored.startswith(TIMEOUT_MESSAGE_PREFIX):
        return _TIMEOUT_MESSAGE
    if stored == ORPHANED_JOB_MESSAGE:
        return ORPHANED_JOB_MESSAGE
    return _GENERIC_FAILURE_MESSAGE


@router.post("", status_code=202, response_model=JobSubmitResponse)
async def submit_job(
    body: JobSubmitRequest,
    request: Request,
    db: aiosqlite.Connection = Depends(_get_db),
    settings: Settings = Depends(get_settings),
) -> JobSubmitResponse:
    user_id: str = request.state.user_id
    config_json = _serialize_config(body.config)
    idempotency_key = hashlib.sha256(f"{user_id}:{config_json}".encode()).hexdigest()

    expires_at = (datetime.now(timezone.utc) + timedelta(days=_JOB_RETENTION_DAYS)).isoformat()
    job = await create_job_within_limit(
        db,
        job_id=str(uuid4()),
        user_id=user_id,
        config_json=config_json,
        idempotency_key=idempotency_key,
        expires_at=expires_at,
        limit=settings.MAX_JOBS_PER_HOUR,
        window_hours=RATE_LIMIT_WINDOW_HOURS,
    )
    if job is None:
        raise rate_limit_exceeded(settings)
    # May be an existing job: the same config within 10 minutes is a duplicate, not a new run.
    position = await get_queue_position(db, job["job_id"]) if job["status"] == "queued" else None
    return JobSubmitResponse(
        job_id=job["job_id"], status=job["status"], estimated_position=position
    )


@router.get("/{job_id}/status", response_model=JobStatusResponse)
async def get_job_status(
    job_id: str,
    request: Request,
    db: aiosqlite.Connection = Depends(_get_db),
) -> JobStatusResponse:
    user_id: str = request.state.user_id
    row = await get_job(db, job_id, user_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": "Job not found.", "details": {}},
        )
    position = (
        await get_queue_position(db, job_id) if row["status"] == "queued" else None
    )
    return JobStatusResponse(
        job_id=row["job_id"],
        status=row["status"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        completed_at=row["completed_at"],
        expires_at=row["expires_at"],
        queue_position=position,
        error_message=_public_error_message(row),
    )


@router.get("/{job_id}/result")
async def get_job_result(
    job_id: str,
    request: Request,
    db: aiosqlite.Connection = Depends(_get_db),
) -> JSONResponse:
    user_id: str = request.state.user_id
    row = await get_job(db, job_id, user_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": "Job not found.", "details": {}},
        )
    if row["status"] != "completed":
        raise HTTPException(
            status_code=409,
            detail={
                "code": "JOB_NOT_COMPLETE",
                "message": "Job has not completed yet.",
                "details": {"status": row["status"]},
            },
        )
    return JSONResponse(
        content={
            "job_id": row["job_id"],
            "status": row["status"],
            "config": json.loads(row["config_json"]),
            "result": json.loads(row["result_json"]),
            "metadata": {
                "participant_count": row["participant_count"],
                "total_turns": row["total_turns"],
                "consensus_level": row["consensus_level"],
                "created_at": row["created_at"],
                "started_at": row["started_at"],
                "completed_at": row["completed_at"],
                "expires_at": row["expires_at"],
                "run": json.loads(row["run_metadata_json"]) if row["run_metadata_json"] else None,
            },
        }
    )


@router.get("", response_model=list[JobSummary])
async def list_jobs(
    request: Request,
    db: aiosqlite.Connection = Depends(_get_db),
) -> list[JobSummary]:
    user_id: str = request.state.user_id
    rows = await list_user_jobs(db, user_id)
    return [
        JobSummary(
            job_id=row["job_id"],
            status=row["status"],
            created_at=row["created_at"],
            expires_at=row["expires_at"],
            participant_count=row["participant_count"],
            total_turns=row["total_turns"],
            consensus_level=row["consensus_level"],
            session_name=json.loads(row["config_json"]).get("session_name"),
        )
        for row in rows
    ]


@router.delete("/{job_id}", status_code=204)
async def delete_job(
    job_id: str,
    request: Request,
    db: aiosqlite.Connection = Depends(_get_db),
) -> None:
    user_id: str = request.state.user_id
    row = await get_job(db, job_id, user_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "JOB_NOT_FOUND", "message": "Job not found.", "details": {}},
        )
    if row["status"] == "running":
        raise HTTPException(
            status_code=409,
            detail={
                "code": "JOB_RUNNING",
                "message": "Cannot delete a job that is currently running.",
                "details": {},
            },
        )
    await db.execute("DELETE FROM jobs WHERE job_id = ? AND user_id = ?", (job_id, user_id))
    await db.commit()
