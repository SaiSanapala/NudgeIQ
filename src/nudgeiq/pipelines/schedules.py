"""Documented schedules, deliberately disabled by default."""

SCHEDULES = {
    "system-monitoring": {"cron": "0 * * * *", "enabled": False},
    "data-quality": {"cron": "15 * * * *", "enabled": False},
    "feature-drift": {"cron": "0 2 * * *", "enabled": False},
    "recommendation-quality": {"cron": "30 2 * * *", "enabled": False},
    "uplift-policy": {"cron": "0 3 * * 1", "enabled": False},
    "candidate-retraining": {"cron": "0 4 * * 0", "enabled": False},
    "active-experiment-analysis": {"cron": "0 5 * * *", "enabled": False},
}
