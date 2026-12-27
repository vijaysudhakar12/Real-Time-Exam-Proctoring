"""Thin HTTP client for the FastAPI backend, shared by both Streamlit apps."""
from __future__ import annotations

import os
from typing import Any

import requests

DEFAULT_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")
API_PREFIX = "/api/v1"


class ApiError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def _detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text or response.reason
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, list):  # FastAPI validation errors
        parts = []
        for item in detail:
            message = str(item.get("msg", "Invalid value")).removeprefix("Value error, ")
            field = item.get("loc", [])[-1] if item.get("loc") else None
            parts.append(f"{field}: {message}" if field and field != "body" else message)
        return " ".join(parts)
    return str(detail)


class ApiClient:
    def __init__(self, base_url: str | None = None, token: str | None = None, timeout: float = 60):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.token = token
        self.timeout = timeout
        self._http = requests.Session()

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def request(self, method: str, path: str, raw: bool = False, **kwargs) -> Any:
        try:
            response = self._http.request(method, f"{self.base_url}{API_PREFIX}{path}", headers=self._headers(),
                                          timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise ApiError(0, f"Cannot reach the exam server at {self.base_url}. Check that it is running.") from exc
        if response.status_code >= 400:
            raise ApiError(response.status_code, _detail(response))
        if raw:
            return response.content
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    def get(self, path: str, **kwargs) -> Any:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs) -> Any:
        return self.request("POST", path, **kwargs)

    def put(self, path: str, **kwargs) -> Any:
        return self.request("PUT", path, **kwargs)

    def patch(self, path: str, **kwargs) -> Any:
        return self.request("PATCH", path, **kwargs)

    def delete(self, path: str, **kwargs) -> Any:
        return self.request("DELETE", path, **kwargs)

    def get_bytes(self, path: str, **kwargs) -> bytes:
        return self.request("GET", path, raw=True, **kwargs)

    def proctoring_ws_url(self, session_id: int) -> str:
        base = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        return f"{base}{API_PREFIX}/ws/proctoring/{session_id}?token={self.token}"
