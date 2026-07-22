"""Controlled Milestone 8 load scenarios; no results are embedded or fabricated."""

import os
from datetime import UTC, datetime
from itertools import cycle
from uuid import uuid4

from locust import HttpUser, between, task


class NudgeIQUser(HttpUser):
    wait_time = between(0.2, 1.0)
    users = cycle(
        [
            os.environ.get("NUDGEIQ_LOAD_USER_ID", "1"),
            os.environ.get("NUDGEIQ_LOAD_SECOND_USER_ID", "2"),
            "unknown-load-user",
        ]
    )

    @task(8)
    def recommendations(self) -> None:
        user_id = next(self.users)
        parameters: dict[str, str | int] = {"limit": 10}
        if experiment_id := os.environ.get("NUDGEIQ_LOAD_EXPERIMENT_ID"):
            parameters["experiment_id"] = experiment_id
        with self.client.get(
            f"/recommendations/{user_id}",
            params=parameters,
            name="/recommendations/{user_id}",
            catch_response=True,
        ) as response:
            if user_id == "unknown-load-user" and response.status_code == 404:
                response.success()

    @task(5)
    def event_retry(self) -> None:
        event_id = f"load-{uuid4()}"
        payload = {
            "event_id": event_id,
            "user_id": os.environ.get("NUDGEIQ_LOAD_USER_ID", "1"),
            "item_id": os.environ.get("NUDGEIQ_LOAD_ITEM_ID", "1"),
            "event_type": "view",
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self.client.post("/events", json=payload)
        self.client.post("/events", json=payload)

    @task(1)
    def monitoring(self) -> None:
        self.client.get("/monitoring/system", params={"window": "1h"})

    @task(1)
    def experiment_results(self) -> None:
        experiment_id = os.environ.get("NUDGEIQ_LOAD_EXPERIMENT_ID")
        if experiment_id:
            self.client.get(f"/experiments/{experiment_id}/results")
