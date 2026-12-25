import asyncio
from datetime import timezone, timedelta
import signal

from .worker import worker
from .adapters import s3_adapter


from apscheduler.schedulers.asyncio import AsyncIOScheduler, BaseScheduler
from apscheduler.triggers.cron import CronTrigger



def assign_jobs(scheduler: BaseScheduler):
    scheduler.add_job(
        func=worker.update_index,
        trigger=CronTrigger.from_crontab(expr="0 * * * *"),
        name="Update FAISS index if new chunks appeared and save it to S3"
    )
    ... # more jobs


async def main():
    await s3_adapter.connect()

    scheduler = AsyncIOScheduler(
        timezone=timezone(offset=timedelta()),
        job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 60},
    )
    assign_jobs(scheduler=scheduler)
    scheduler.start()

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    try:
        print("Worker Updater initialized.")
        await stop.wait()
    finally:
        scheduler.shutdown(wait=False)
        await s3_adapter.close()


if __name__ == "__main__":
    asyncio.run(main())
