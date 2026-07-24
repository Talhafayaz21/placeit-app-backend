from celery import Celery

from app.core.config import get_settings

settings = get_settings()

celery_app = Celery(
    "placeit_ai",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    # AI jobs (room scan, segmentation, recommendation generation) can run
    # long; ack_late + prefetch=1 means a worker that dies mid-task
    # doesn't silently drop it, and doesn't hoard tasks it can't start yet.
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

# Task modules are auto-discovered from app.workers.*.tasks as those
# packages are added (e.g. app.workers.ai_tasks in the AI modules).
celery_app.autodiscover_tasks(["app.workers"])
