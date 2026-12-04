"""The agent LOOP checks observed jobs without making additional model requests."""

import asyncio
import time

from evoab.records.events import BackgroundJobProgress
from evoab.runtime.background import BackgroundJobs, JobUpdate


HEARTBEAT_SECONDS = 300


async def follow_jobs(run, jobs: BackgroundJobs, control, emit, *, interval: float = HEARTBEAT_SECONDS):
    """Run beside the agent and deliver pending jobs even after its last model turn."""
    updates = []
    next_heartbeat: dict[str, float] = {}

    async def tick(final=False):
        for name, job in jobs.pending():
            now = time.monotonic()
            if final or now >= next_heartbeat.get(job.job_id, 0) or job.done():
                try:
                    update = await asyncio.to_thread(job.read)
                except Exception as error:
                    await asyncio.to_thread(job.cancel)
                    update = JobUpdate("failed", {"error": f"Could not read job state: {error}"})
                emit(BackgroundJobProgress(tool_name=name, job_id=job.job_id, status=update.status, detail=update.detail))
                next_heartbeat[job.job_id] = now + interval
                if update.terminal:
                    updates.append({"job_id": job.job_id, "tool_name": name, "status": update.status, **update.detail})
                    jobs.complete(job.job_id)

    try:
        while not run.done() or jobs.pending():
            if (stop := control.stopped) and stop.reason in {"cancelled", "timeout"}:
                for _, job in jobs.pending():
                    await asyncio.to_thread(job.cancel)
                await tick(final=True)
                break
            if run.done() and (run.cancelled() or run.exception() is not None):
                break
            await tick()
            if not run.done():
                await asyncio.wait({run}, timeout=min(0.25, interval))
            elif jobs.pending():
                await asyncio.sleep(min(0.25, interval))
    finally:
        for _, job in jobs.pending():
            await asyncio.to_thread(job.cancel)
        await tick(final=True)
    return updates
