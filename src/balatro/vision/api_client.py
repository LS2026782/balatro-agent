"""Centralised Label Studio API client.

Consolidates duplicated authentication, CSRF handling, and paginated task
retrieval from ``scripts/preannotate.py``, ``scripts/export_yolo_dataset.py``,
``scripts/auto_submit_top500.py``, and ``scripts/_setup_label_studio.py``.

See AUDIT_REMEDIATION_GUIDE.md § "Consolidation of Operational Vision
Scripts".
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field

import requests

logger = logging.getLogger(__name__)


@dataclass
class LabelStudioConfig:
    """Connection parameters for a Label Studio instance."""

    url: str = "http://localhost:8080"
    project_id: int = 2
    email: str = "admin@balatro.local"
    password: str = "balatro2026"


class LabelStudioClient:
    """Authenticated client for the Label Studio REST API.

    Parameters
    ----------
    config:
        Connection parameters. Uses sensible defaults if not provided.
    session:
        Pre-built ``requests.Session`` (useful for testing).  When *None*
        a fresh session is created and authenticated on first use.
    """

    def __init__(
        self,
        config: LabelStudioConfig | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self._cfg = config or LabelStudioConfig()
        self._session: requests.Session | None = session
        self._authenticated = session is not None

    @property
    def session(self) -> requests.Session:
        """Return an authenticated session, logging in lazily if needed."""
        if self._session is None:
            self._session = requests.Session()
        if not self._authenticated:
            self._authenticate()
        return self._session

    def _authenticate(self) -> None:
        """Log in to Label Studio using session-cookie auth + CSRF."""
        assert self._session is not None
        s = self._session
        base = self._cfg.url

        s.get(f"{base}/user/login/")
        csrf = s.cookies.get("csrftoken", "")

        r = s.post(
            f"{base}/user/login/",
            data={
                "csrfmiddlewaretoken": csrf,
                "email": self._cfg.email,
                "password": self._cfg.password,
            },
            headers={
                "Referer": f"{base}/user/login/",
                "X-CSRFToken": csrf,
            },
            allow_redirects=False,
        )

        if r.status_code in (301, 302):
            loc = r.headers.get("Location", "")
            target = f"{base}{loc}" if loc.startswith("/") else loc
            s.get(target)

        csrf = s.cookies.get("csrftoken", "")
        r = s.get(
            f"{base}/api/current-user/whoami",
            headers={"X-CSRFToken": csrf},
        )
        if r.status_code != 200:
            logger.error("Label Studio authentication failed (%s)", r.status_code)
            raise RuntimeError(
                f"Label Studio authentication failed (HTTP {r.status_code})"
            )

        self._authenticated = True
        logger.info("Authenticated as %s", r.json().get("email", "?"))

    def api_headers(self) -> dict[str, str]:
        """Build request headers with the current CSRF token."""
        csrf = self.session.cookies.get("csrftoken", "")
        return {"X-CSRFToken": csrf, "Referer": f"{self._cfg.url}/"}

    def get_all_tasks(self, page_size: int = 100) -> list[dict]:
        """Retrieve all tasks from the configured project (paginated)."""
        s = self.session
        headers = self.api_headers()
        base = self._cfg.url
        pid = self._cfg.project_id
        tasks: list[dict] = []
        page = 1

        while True:
            r = s.get(
                f"{base}/api/projects/{pid}/tasks",
                params={"page": page, "page_size": page_size},
                headers=headers,
            )
            if r.status_code != 200:
                if r.status_code == 404 and tasks:
                    break
                logger.error("Error fetching tasks page %d: %d", page, r.status_code)
                break

            data = r.json()
            if isinstance(data, list):
                tasks.extend(data)
                if len(data) < page_size:
                    break
                page += 1
            elif isinstance(data, dict):
                batch = data.get("tasks", data.get("results", []))
                tasks.extend(batch)
                if not data.get("next") or len(batch) < page_size:
                    break
                page += 1
            else:
                break

        return tasks

    def get_annotated_tasks(self, page_size: int = 100) -> list[dict]:
        """Retrieve only tasks that have completed annotations."""
        return [t for t in self.get_all_tasks(page_size) if t.get("annotations")]

    def fetch_task_predictions(self, task_id: int) -> list[dict]:
        """Fetch full prediction details for a single task."""
        r = self.session.get(
            f"{self._cfg.url}/api/tasks/{task_id}/",
            headers=self.api_headers(),
        )
        if r.status_code == 200:
            return r.json().get("predictions", [])
        return []

    def push_predictions(
        self,
        predictions_by_task: dict[int, list[dict]],
        model_version: str = "preannotation_v1",
    ) -> tuple[int, int]:
        """Push pre-annotations for multiple tasks. Returns ``(ok, errors)``."""
        s = self.session
        headers = self.api_headers()
        ok = 0
        errors = 0

        for task_id, results in predictions_by_task.items():
            avg_score = (
                sum(r.get("score", 0) for r in results) / len(results)
                if results
                else 0
            )
            payload = {
                "task": task_id,
                "result": results,
                "model_version": model_version,
                "score": round(avg_score, 4),
            }
            r = s.post(
                f"{self._cfg.url}/api/predictions",
                json=payload,
                headers=headers,
            )
            if r.status_code in (200, 201):
                ok += 1
            else:
                errors += 1
                if errors <= 3:
                    logger.warning(
                        "Failed task %d: %d %s",
                        task_id, r.status_code, r.text[:200],
                    )

        return ok, errors

    def submit_annotation(self, task_id: int, result: list[dict]) -> bool:
        """Convert a prediction result list into a submitted annotation."""
        r = self.session.post(
            f"{self._cfg.url}/api/tasks/{task_id}/annotations/",
            json={
                "task": task_id,
                "result": result,
                "was_cancelled": False,
                "ground_truth": False,
            },
            headers=self.api_headers(),
        )
        return r.status_code in (200, 201)

    def enable_show_predictions(self) -> bool:
        """Enable *show predictions to annotators* on the project."""
        r = self.session.patch(
            f"{self._cfg.url}/api/projects/{self._cfg.project_id}",
            json={"show_collab_predictions": True},
            headers=self.api_headers(),
        )
        return r.status_code == 200

    def create_project(self, title: str, label_config: str) -> int:
        """Create a project or return the existing ID if it already exists."""
        headers = self.api_headers()
        base = self._cfg.url

        r = self.session.post(
            f"{base}/api/projects/",
            json={"title": title, "label_config": label_config},
            headers=headers,
        )
        if r.status_code == 201:
            return r.json()["id"]

        r2 = self.session.get(f"{base}/api/projects/", headers=headers)
        if r2.status_code == 200:
            data = r2.json()
            projects = data.get("results", data) if isinstance(data, dict) else data
            for p in projects:
                if p.get("title") == title:
                    return p["id"]

        raise RuntimeError(
            f"Could not create project '{title}': HTTP {r.status_code}"
        )

    def import_tasks(
        self,
        tasks: list[dict],
        batch_size: int = 100,
    ) -> int:
        """Import task dicts into the project. Returns count imported."""
        headers = self.api_headers()
        base = self._cfg.url
        pid = self._cfg.project_id
        imported = 0

        for i in range(0, len(tasks), batch_size):
            batch = tasks[i : i + batch_size]
            r = self.session.post(
                f"{base}/api/projects/{pid}/import",
                json=batch,
                headers=headers,
            )
            if r.status_code in (200, 201):
                imported += r.json().get("task_count", len(batch))
            else:
                logger.warning(
                    "Import batch %d failed: %d %s",
                    i // batch_size + 1, r.status_code, r.text[:300],
                )

        return imported

    def signup_and_login(self) -> None:
        """Attempt signup then login (used for first-time setup)."""
        assert self._session is not None
        s = self._session
        base = self._cfg.url

        r = s.get(f"{base}/user/signup/")
        csrf = s.cookies.get("csrftoken", "")
        s.post(
            f"{base}/user/signup/",
            data={
                "csrfmiddlewaretoken": csrf,
                "email": self._cfg.email,
                "password": self._cfg.password,
            },
            headers={
                "Referer": f"{base}/user/signup/",
                "X-CSRFToken": csrf,
            },
            allow_redirects=False,
        )
        self._authenticate()
