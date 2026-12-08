"""Locust concurrent load test simulating realistic user browsing & interactions."""

from __future__ import annotations

import random

from locust import HttpUser, between, task


class RecommenderUser(HttpUser):
    """Simulates a visitor initializing a session, clicking/liking/skipping, and sliding alpha."""

    wait_time = between(0.2, 0.8)

    def on_start(self) -> None:
        resp = self.client.get("/api/v1/domains")
        domains = resp.json().get("domains", []) if resp.status_code == 200 else []
        self.domain = domains[0]["domain_id"] if domains else "music_1m"

        init = self.client.post(
            "/api/v1/session/init",
            json={"domain": self.domain},
            name="/api/v1/session/init",
        )
        data = init.json()
        self.session_id = data["session_id"]
        self.recs = data.get("recommendations", [])

    @task(6)
    def interact_with_feed(self) -> None:
        if not self.recs:
            return
        pick = random.choice(self.recs[:10])
        action = random.choices(["click", "like", "skip"], weights=[0.5, 0.35, 0.15])[0]
        resp = self.client.post(
            "/api/v1/interact",
            json={
                "domain": self.domain,
                "session_id": self.session_id,
                "item_id": pick["item_id"],
                "action": action,
                "alpha": 0.6,
            },
            name="/api/v1/interact",
        )
        if resp.status_code == 200:
            self.recs = resp.json().get("recommendations", self.recs)

    @task(2)
    def adjust_exploration_alpha(self) -> None:
        resp = self.client.post(
            "/api/v1/rerank",
            json={
                "domain": self.domain,
                "session_id": self.session_id,
                "alpha": round(random.uniform(0.0, 1.8), 2),
                "bandit_mode": random.choice(["linucb", "thompson"]),
            },
            name="/api/v1/rerank",
        )
        if resp.status_code == 200:
            self.recs = resp.json().get("recommendations", self.recs)
