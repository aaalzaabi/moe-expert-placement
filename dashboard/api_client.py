"""Small HTTP client for the planner API (stdlib only, so the dashboard needs no extra dependency).

The dashboard's approval page uses this instead of calling `moeplace` directly, so every proposal, approval and
apply made from the dashboard goes through the same API, rules, database and audit log as any other client.

`TRANSPORT` performs one request and returns (status, json_body). Tests replace it with a FastAPI TestClient.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

DEFAULT_URL = os.environ.get("MOE_API_URL", "http://localhost:8000")
TIMEOUT_S = 10


class APIError(RuntimeError):
    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status, self.detail = status, detail


def _urllib_transport(method: str, url: str, headers: dict, body: dict | None) -> tuple[int, object]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read() or b"null")
        except ValueError:
            return e.code, {"detail": e.reason}


TRANSPORT = _urllib_transport


class PlannerAPI:
    def __init__(self, base_url: str = DEFAULT_URL, token: str = ""):
        self.base_url, self.token = base_url.rstrip("/"), token.strip()

    def _call(self, method: str, path: str, body: dict | None = None, ok=(200, 201)):
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        try:
            status, out = TRANSPORT(method, self.base_url + path, headers, body)
        except (urllib.error.URLError, OSError) as e:
            raise APIError(0, f"cannot reach the planner API at {self.base_url} ({e})") from None
        if status not in ok:
            detail = out.get("detail") if isinstance(out, dict) else out
            raise APIError(status, str(detail))
        return out

    # reads
    def health(self) -> dict:
        return self._call("GET", "/health", ok=(200, 503))

    def proposals(self, limit: int = 50) -> list[dict]:
        return self._call("GET", f"/proposals?limit={limit}")

    def active_plan(self) -> dict | None:
        try:
            return self._call("GET", "/plans/active")
        except APIError as e:
            if e.status == 404:
                return None
            raise

    def audit(self, limit: int = 200) -> list[dict]:
        return self._call("GET", f"/audit?limit={limit}")

    # writes
    def propose(self, scenario: dict) -> dict:
        return self._call("POST", "/proposals", scenario)

    def decide(self, proposal_id: int, approve: bool, comment: str = "", approver: str = "") -> dict:
        body = {"comment": comment}
        if approver:
            body["approver"] = approver
        return self._call("POST", f"/proposals/{proposal_id}/{'approve' if approve else 'deny'}", body)

    def apply(self, proposal_id: int) -> dict:
        return self._call("POST", f"/proposals/{proposal_id}/apply")
