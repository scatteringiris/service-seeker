"""Event-driven persistent scheduler for future Unhold sessions.

Uses a single sleep-until-next-job `asyncio` task (zero polling) backed by a
`0600` JSON file so pending jobs survive daemon restarts.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
import secrets
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

from loguru import logger
from pydantic import BaseModel, Field

from unhold.config import Settings
from unhold.core.models import (
    TERMINAL_STATES,
    CaseBrief,
    ChannelType,
    SessionState,
    utc_now,
)
from unhold.core.notifier import UserNotifier
from unhold.core.safety import validate_email_target, validate_voice_target
from unhold.core.session_manager import ManagedSession, SessionManager

ScheduledJobStatus = Literal[
    "pending", "running", "completed", "failed", "cancelled", "missed", "skipped"
]


class ScheduledJob(BaseModel):
    """A persisted future customer service session waiting to fire at `scheduled_for`."""

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    scheduled_for: datetime
    brief: CaseBrief
    status: ScheduledJobStatus = "pending"
    session_id: str | None = None
    outcome_summary: str | None = None
    error_message: str | None = None
    only_if_no_reply_since: datetime | None = None
    skip_if_case_resolved: bool = True
    created_at: datetime = Field(default_factory=utc_now)


def parse_scheduled_time(raw: str) -> datetime:
    """Parse an ISO 8601 timestamp string into a timezone-aware UTC datetime."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("scheduled_for must be a non-empty ISO 8601 timestamp.")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        raise ValueError(
            "scheduled_for must include a timezone offset (e.g. '2026-11-24T09:05:00+11:00' or 'Z')."
        )
    return dt.astimezone(UTC)


def _resource_bucket(channel: ChannelType) -> str | None:
    """Return the mutually-exclusive resource bucket for `channel`, or None if fully parallel."""
    if channel == ChannelType.VOICE:
        return "voice"
    if channel in (ChannelType.PORTAL, ChannelType.WEBCHAT):
        return "persistent_browser"
    return None


class SessionScheduler:
    """Persistent, event-driven scheduler that sleeps until the exact next due job.

    Enforces per-resource concurrency limits:
    - `voice`: max 1 concurrent outbound call (queued jobs wait and fire after a brief cooldown
      without being falsely marked `missed`).
    - `portal` / `webchat`: max 1 concurrent persistent-profile browser session.
    - `email`, `webform`, `sms`: run fully in parallel alongside voice and browser sessions.
    """

    def __init__(
        self,
        *,
        session_manager: SessionManager,
        settings: Settings,
        notifier: UserNotifier | None = None,
        overdue_grace_secs: float = 15.0 * 60.0,
        voice_cooldown_secs: float = 5.0,
    ) -> None:
        self._session_manager = session_manager
        self._settings = settings
        self._notifier = notifier
        self._overdue_grace_secs = overdue_grace_secs
        self._voice_cooldown_secs = voice_cooldown_secs
        self._jobs: dict[str, ScheduledJob] = {}
        self._interrupted_jobs: list[ScheduledJob] = []
        self._deferred_job_ids: set[str] = set()
        self._wake_event = asyncio.Event()
        self._runner_task: asyncio.Task[None] | None = None
        self._watch_tasks: set[asyncio.Task[None]] = set()
        self._session_manager.add_state_observer(self._on_session_state_change)
        self._load_persisted()

    def _on_session_state_change(
        self,
        session: ManagedSession,
        _old_state: SessionState,
        new_state: SessionState,
    ) -> None:
        if new_state not in TERMINAL_STATES:
            return
        bucket = _resource_bucket(session.brief.channel)
        if bucket is None:
            return
        if bucket == "voice" and self._voice_cooldown_secs > 0:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._wake_event.set()
                return

            async def _delayed_wake() -> None:
                await asyncio.sleep(self._voice_cooldown_secs)
                self._wake_event.set()

            t = loop.create_task(_delayed_wake())
            self._watch_tasks.add(t)
            t.add_done_callback(self._watch_tasks.discard)
        else:
            self._wake_event.set()

    def _is_bucket_busy(self, bucket: str | None) -> bool:
        """Return True if an active session or running job already holds `bucket`."""
        if bucket is None:
            return False
        for sess in list(self._session_manager._sessions.values()):
            if sess.status.state in TERMINAL_STATES:
                continue
            if bucket == "voice":
                is_inbound = bool(
                    sess.driver_context.get("inbound") or sess.driver_context.get("inbound_voice")
                )
                if sess.brief.channel == ChannelType.VOICE and not is_inbound:
                    return True
            elif bucket == "persistent_browser":
                if sess.brief.channel in (ChannelType.PORTAL, ChannelType.WEBCHAT):
                    return True
        for job in self._jobs.values():
            if job.status == "running" and _resource_bucket(job.brief.channel) == bucket:
                return True
        return False

    def _state_path(self) -> Path | None:
        raw = (self._settings.scheduler_state_file or "").strip()
        return Path(raw).expanduser() if raw else None

    def _load_persisted(self) -> None:
        path = self._state_path()
        if path is None or not path.is_file():
            return
        try:
            raw_list = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw_list, list):
                return
            changed = False
            for item in raw_list:
                job = ScheduledJob.model_validate(item)
                if job.status == "running":
                    job.status = "failed"
                    job.error_message = job.error_message or (
                        "Interrupted before completion (service restarted)."
                    )
                    self._interrupted_jobs.append(job)
                    changed = True
                self._jobs[job.job_id] = job
            if changed:
                self._persist()
            pending = sum(1 for j in self._jobs.values() if j.status == "pending")
            if pending:
                logger.info(f"[Scheduler] Restored {pending} pending scheduled job(s) from {path}")
        except Exception as exc:
            logger.warning(f"[Scheduler] Failed to load persisted jobs from {path}: {exc}")

    def _persist(self) -> None:
        path = self._state_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = path.with_suffix(".lock")
            lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                payload = [
                    job.model_dump(mode="json")
                    for job in sorted(self._jobs.values(), key=lambda j: j.scheduled_for)
                ]
                encoded = json.dumps(payload, indent=2).encode("utf-8")
                tmp_path = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
                fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                try:
                    os.write(fd, encoded)
                    os.fsync(fd)
                finally:
                    os.close(fd)
                os.replace(tmp_path, path)
                with contextlib.suppress(OSError):
                    os.chmod(path, 0o600)
            finally:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)
        except Exception as exc:
            logger.warning(f"[Scheduler] Failed to persist scheduled jobs to {path}: {exc}")

    def ensure_started(self) -> None:
        """Start the single event-driven timer task if an event loop is running."""
        if self._runner_task is not None and not self._runner_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._runner_task = loop.create_task(self._run_loop())
        if self._interrupted_jobs and self._notifier is not None:
            interrupted = list(self._interrupted_jobs)
            self._interrupted_jobs.clear()
            for job in interrupted:
                task = loop.create_task(
                    self._notifier.notify_missed_schedule(
                        job_id=job.job_id,
                        company_name=job.brief.company_name,
                        scheduled_for_iso=job.scheduled_for.isoformat(),
                        reason=job.error_message
                        or "Interrupted before completion (service restarted).",
                    )
                )
                self._watch_tasks.add(task)
                task.add_done_callback(self._watch_tasks.discard)

    async def stop(self) -> None:
        """Stop the scheduler timer task and any active completion watchers cleanly."""
        if self._runner_task is not None and not self._runner_task.done():
            self._runner_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._runner_task
        self._runner_task = None
        for wt in list(self._watch_tasks):
            if not wt.done():
                wt.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await wt
        self._watch_tasks.clear()

    def schedule(
        self,
        *,
        brief: CaseBrief,
        scheduled_for: datetime,
        only_if_no_reply_since: datetime | None = None,
        skip_if_case_resolved: bool = True,
    ) -> ScheduledJob:
        """Validate, persist, and arm a future scheduled session."""
        if brief.channel == ChannelType.VOICE:
            brief = brief.model_copy(
                update={
                    "target": validate_voice_target(
                        brief.target,
                        safe_mode=self._settings.safe_mode,
                        allowed_numbers=self._settings.safe_mode_allowed_numbers,
                        default_region=self._settings.default_region,
                    )
                }
            )
        elif brief.channel == ChannelType.EMAIL:
            brief = brief.model_copy(
                update={
                    "target": validate_email_target(
                        brief.target,
                        safe_mode=self._settings.safe_mode,
                        allowed_emails=self._settings.safe_mode_allowed_emails,
                    )
                }
            )

        when_utc = scheduled_for.astimezone(UTC)
        since_utc = only_if_no_reply_since.astimezone(UTC) if only_if_no_reply_since else None

        # Prevent accidental duplicate pending jobs for the same company/channel/time window
        norm_company = brief.company_name.strip().lower()
        norm_target = brief.target.strip().lower()
        for existing in self._jobs.values():
            if existing.status != "pending":
                continue
            if existing.brief.channel != brief.channel:
                continue
            same_entity = (
                existing.brief.company_name.strip().lower() == norm_company
                and existing.brief.target.strip().lower() == norm_target
            ) or (brief.case_id and existing.brief.case_id == brief.case_id)
            if same_entity and abs((existing.scheduled_for - when_utc).total_seconds()) <= 300.0:
                raise ValueError(
                    f"Duplicate pending scheduled job {existing.job_id} already exists for "
                    f"{brief.company_name} ({brief.channel.value}) at "
                    f"{existing.scheduled_for.isoformat()}. Cancel it first if rescheduling."
                )

        job = ScheduledJob(
            scheduled_for=when_utc,
            brief=brief,
            only_if_no_reply_since=since_utc,
            skip_if_case_resolved=skip_if_case_resolved,
        )
        self._jobs[job.job_id] = job
        self._persist()
        self.ensure_started()
        self._wake_event.set()
        logger.info(
            f"[Scheduler] Scheduled job {job.job_id} for {brief.company_name} at "
            f"{when_utc.isoformat()}"
        )
        return job

    def list_jobs(self, *, include_completed: bool = True) -> list[ScheduledJob]:
        """Return scheduled jobs ordered by `scheduled_for`."""
        jobs = sorted(self._jobs.values(), key=lambda j: j.scheduled_for)
        if include_completed:
            return jobs
        return [j for j in jobs if j.status in ("pending", "running")]

    def get_job(self, job_id: str) -> ScheduledJob:
        """Return a scheduled job by ID or raise KeyError."""
        if job_id not in self._jobs:
            raise KeyError(f"Scheduled job {job_id!r} not found.")
        return self._jobs[job_id]

    def cancel(self, job_id: str) -> ScheduledJob:
        """Cancel a pending scheduled job."""
        job = self.get_job(job_id)
        if job.status != "pending":
            raise ValueError(f"Cannot cancel job {job_id!r} in status {job.status!r}.")
        job.status = "cancelled"
        self._persist()
        self._wake_event.set()
        logger.info(f"[Scheduler] Cancelled scheduled job {job_id}")
        return job

    def _next_pending_job(self) -> ScheduledJob | None:
        pending = [j for j in self._jobs.values() if j.status == "pending"]
        if not pending:
            return None
        return min(pending, key=lambda j: j.scheduled_for)

    async def _watch_session_completion(self, job: ScheduledJob, session: ManagedSession) -> None:
        """Mirror a launched session's terminal status and outcome back to the persisted job."""
        while session.status.state not in TERMINAL_STATES:
            ver = session.version
            await session.wait_for_update(since_version=ver, timeout=30.0)
        final_state = session.status.state
        if final_state == SessionState.RESOLVED:
            job.status = "completed"
        elif final_state == SessionState.CANCELLED:
            job.status = "cancelled"
        else:
            job.status = "failed"
        job.outcome_summary = session.status.outcome_summary
        job.error_message = session.status.error_message
        self._persist()
        if _resource_bucket(job.brief.channel) != "voice" or self._voice_cooldown_secs <= 0:
            self._wake_event.set()
        logger.info(
            f"[Scheduler] Scheduled job {job.job_id} (session {job.session_id}) finished -> {job.status}"
        )

    async def _check_case_skip_reason(self, job: ScheduledJob) -> str | None:
        """Return a skip reason if this job's linked Case is already resolved or received a reply."""
        case_id = (job.brief.case_id or "").strip()
        case_store = self._session_manager.case_store
        if not case_id or case_store is None:
            return None

        # Poll any active email sessions linked to this case right before deciding!
        email_driver = self._session_manager._drivers.get(ChannelType.EMAIL)
        if email_driver is not None and hasattr(email_driver, "poll_session"):
            for sess in list(self._session_manager._sessions.values()):
                if (
                    sess.brief.channel == ChannelType.EMAIL
                    and sess.brief.case_id == case_id
                    and sess.status.state not in TERMINAL_STATES
                ):
                    try:
                        await email_driver.poll_session(sess)
                    except Exception as exc:
                        logger.warning(
                            f"[Scheduler] Pre-dial email poll failed for session "
                            f"{sess.status.session_id} (case {case_id}): {exc}"
                        )

        from unhold.core.case_store import TERMINAL_CASE_STATUSES, CaseNotFoundError

        try:
            case = case_store.get_case(case_id)
        except CaseNotFoundError:
            return None

        if job.skip_if_case_resolved and case.status in TERMINAL_CASE_STATUSES:
            return f"Case {case_id} is already {case.status.value}."

        if job.only_if_no_reply_since is not None:
            since = job.only_if_no_reply_since
            if since.tzinfo is None:
                since = since.replace(tzinfo=UTC)
            for ev in case.timeline:
                ev_ts = (
                    ev.timestamp
                    if ev.timestamp.tzinfo is not None
                    else ev.timestamp.replace(tzinfo=UTC)
                )
                if ev_ts <= since:
                    continue
                # Only genuine/verified inbound provider replies suppress the follow-up.
                # Internal owner_notes (e.g. logging the scheduled job ID) and unverified
                # inbound spam must never cancel a scheduled follow-up!
                if ev.metadata.get("unverified"):
                    continue
                if ev.direction == "inbound" and ev.event_type in (
                    "inbound_email",
                    "inbound_call",
                    "inbound_sms",
                ):
                    return (
                        f"Case {case_id} already received a provider reply ({ev.event_type}) "
                        f"at {ev_ts.isoformat()}: {ev.summary[:160]}"
                    )
        return None

    async def _fire_job(self, job: ScheduledJob) -> None:
        was_deferred = job.job_id in self._deferred_job_ids
        self._deferred_job_ids.discard(job.job_id)
        now = utc_now()
        overdue_secs = (now - job.scheduled_for).total_seconds()
        if overdue_secs > self._overdue_grace_secs and not was_deferred:
            reason = (
                f"Missed scheduled window by {int(overdue_secs // 60)}m while daemon was offline."
            )
            job.status = "missed"
            job.error_message = reason
            self._persist()
            self._wake_event.set()
            logger.warning(f"[Scheduler] Job {job.job_id} missed: {reason}")
            if self._notifier is not None:
                await self._notifier.notify_missed_schedule(
                    job_id=job.job_id,
                    company_name=job.brief.company_name,
                    scheduled_for_iso=job.scheduled_for.isoformat(),
                    reason=reason,
                )
            return

        skip_reason = await self._check_case_skip_reason(job)
        if skip_reason is not None:
            job.status = "skipped"
            job.outcome_summary = f"Skipped conditional follow-up: {skip_reason}"
            self._persist()
            self._wake_event.set()
            logger.info(f"[Scheduler] Skipped job {job.job_id}: {skip_reason}")
            if self._notifier is not None and job.brief.notify_mode != "none":
                with contextlib.suppress(Exception):
                    await self._notifier.send_email(
                        subject=f"[Unhold] Follow-up Skipped: {job.brief.company_name}",
                        body=(
                            f"Your scheduled {job.brief.channel.value} follow-up to "
                            f"{job.brief.company_name} (job {job.job_id}) was automatically skipped.\n\n"
                            f"Reason: {skip_reason}\n"
                        ),
                    )
            return

        job.status = "running"
        self._persist()
        try:
            session = await self._session_manager.create_and_start_session(job.brief)
            job.session_id = session.status.session_id
            if session.status.state in TERMINAL_STATES:
                job.status = (
                    "completed" if session.status.state == SessionState.RESOLVED else "failed"
                )
                job.outcome_summary = session.status.outcome_summary
                job.error_message = session.status.error_message
                self._wake_event.set()
            else:
                watcher = asyncio.create_task(self._watch_session_completion(job, session))
                self._watch_tasks.add(watcher)
                watcher.add_done_callback(self._watch_tasks.discard)
            self._persist()
            logger.info(
                f"[Scheduler] Launched scheduled job {job.job_id} -> session {job.session_id}"
            )
        except Exception as exc:
            job.status = "failed"
            job.error_message = str(exc)
            self._persist()
            self._wake_event.set()
            logger.error(f"[Scheduler] Failed to launch scheduled job {job.job_id}: {exc}")
            if self._notifier is not None:
                await self._notifier.notify_missed_schedule(
                    job_id=job.job_id,
                    company_name=job.brief.company_name,
                    scheduled_for_iso=job.scheduled_for.isoformat(),
                    reason=f"Launch failed: {exc}",
                )

    async def _run_loop(self) -> None:
        """Sleep until the exact next runnable job is due (zero polling, resource-aware)."""
        while True:
            self._wake_event.clear()
            pending = sorted(
                (j for j in self._jobs.values() if j.status == "pending"),
                key=lambda j: j.scheduled_for,
            )
            if not pending:
                await self._wake_event.wait()
                continue

            now = utc_now()
            due_cutoff = now + timedelta(milliseconds=50)
            fired_any = False
            next_future_at: datetime | None = None

            for job in pending:
                if job.scheduled_for <= due_cutoff:
                    bucket = _resource_bucket(job.brief.channel)
                    if self._is_bucket_busy(bucket):
                        if job.job_id not in self._deferred_job_ids:
                            self._deferred_job_ids.add(job.job_id)
                            logger.info(
                                f"[Scheduler] Deferring job {job.job_id} ({job.brief.company_name}, "
                                f"{job.brief.channel.value}) — {bucket} channel is busy; will run once free."
                            )
                        continue
                    job.status = "running"
                    self._persist()
                    fire_task = asyncio.create_task(self._fire_job(job))
                    self._watch_tasks.add(fire_task)
                    fire_task.add_done_callback(self._watch_tasks.discard)
                    fired_any = True
                    # Loop immediately so other parallel due jobs fire right away
                    break
                if next_future_at is None or job.scheduled_for < next_future_at:
                    next_future_at = job.scheduled_for

            if fired_any:
                continue

            if next_future_at is not None:
                delay = max(0.05, (next_future_at - utc_now()).total_seconds())
                try:
                    await asyncio.wait_for(self._wake_event.wait(), timeout=delay)
                except TimeoutError:
                    pass
            else:
                # Only deferred due jobs remain; wake immediately when a busy session finishes
                await self._wake_event.wait()
