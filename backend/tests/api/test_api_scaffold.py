from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.server import app
from api.schemas.common import PaginationParams


EXPECTED = {
    ("GET", "/api/v1/ready"),
    ("GET", "/api/v1/dev/profiles"), ("POST", "/api/v1/dev/sessions"),
    ("GET", "/api/v1/me"), ("PATCH", "/api/v1/me"),
    ("GET", "/api/v1/conversations"), ("POST", "/api/v1/conversations"),
    ("GET", "/api/v1/conversations/{conversation_id}"), ("PATCH", "/api/v1/conversations/{conversation_id}"),
    ("DELETE", "/api/v1/conversations/{conversation_id}"),
    ("GET", "/api/v1/conversations/{conversation_id}/messages"),
    ("POST", "/api/v1/conversations/{conversation_id}/turns"), ("GET", "/api/v1/conversations/{conversation_id}/turns"),
    ("GET", "/api/v1/turns/{turn_id}"), ("GET", "/api/v1/turns/{turn_id}/events"),
    ("GET", "/api/v1/turns/{turn_id}/sources"), ("GET", "/api/v1/turns/{turn_id}/questions"),
    ("POST", "/api/v1/questions/{question_id}/answer"), ("POST", "/api/v1/questions/{question_id}/cancel"),
    ("GET", "/api/v1/turns/{turn_id}/feedback"), ("PUT", "/api/v1/turns/{turn_id}/feedback"),
    ("GET", "/api/v1/conversations/{conversation_id}/model-config"),
    ("PUT", "/api/v1/conversations/{conversation_id}/model-config"),
    ("GET", "/api/v1/files"), ("POST", "/api/v1/files"),
    ("GET", "/api/v1/files/{asset_id}"), ("GET", "/api/v1/files/{asset_id}/content"),
    ("DELETE", "/api/v1/files/{asset_id}"), ("POST", "/api/v1/turns/{turn_id}/replay"),
    ("GET", "/api/v1/turns/{turn_id}/logs"), ("GET", "/api/v1/agents"),
    ("GET", "/api/v1/agents/{agent_id}"), ("POST", "/api/v1/agents"),
    ("PATCH", "/api/v1/agents/{agent_id}"), ("DELETE", "/api/v1/agents/{agent_id}"),
    ("GET", "/api/v1/memories"), ("GET", "/api/v1/memories/{memory_id}"),
    ("GET", "/api/v1/workspace/files"), ("GET", "/api/v1/workspace/files/{file_id}"),
    ("POST", "/api/v1/workspace/files"), ("PATCH", "/api/v1/workspace/files/{file_id}"),
    ("DELETE", "/api/v1/workspace/files/{file_id}"),
}


def jwt_for(user_id: str = "dev-user") -> str:
    def encode(value: bytes) -> str:
        return base64.urlsafe_b64encode(value).rstrip(b"=").decode()

    header = encode(b'{"alg":"HS256","typ":"JWT"}')
    payload = encode(json.dumps({"sub": user_id}).encode())
    signature = hmac.new(b"test-secret", f"{header}.{payload}".encode(), hashlib.sha256).digest()
    return f"{header}.{payload}.{encode(signature)}"


@pytest.fixture(autouse=True)
def auth_environment(monkeypatch):
    monkeypatch.setenv("API_JWT_SECRET", "test-secret")
    monkeypatch.setenv("DEV_AUTH_ENABLED", "true")


def test_every_proposed_endpoint_is_registered():
    registered = {
        (method, route.path)
        for route in app.routes
        if route.path.startswith("/api/v1")
        for method in (route.methods or set())
    }
    assert registered == EXPECTED


def test_openapi_metadata_and_schemas():
    schema = app.openapi()
    assert schema["info"]["version"] == "1.0.0"
    assert "Page_Conversation_" in " ".join(schema["components"]["schemas"])
    assert "/api/v1/conversations/{conversation_id}/messages" in schema["paths"]
    parameters = schema["paths"]["/api/v1/conversations/{conversation_id}/messages"]["get"]["parameters"]
    assert {parameter["name"] for parameter in parameters} >= {"limit", "before", "after"}


def test_implemented_routes_are_no_longer_scaffold_responses():
    client = TestClient(app)
    auth = {"Authorization": f"Bearer {jwt_for()}"}
    assert client.get("/api/v1/ready").status_code == 200
    assert client.get("/api/v1/dev/profiles").status_code == 200
    assert client.post("/api/v1/dev/sessions", json={"user_id": "dev-user"}).status_code == 200
    assert client.get("/api/v1/me", headers=auth).status_code != 501


def test_workspace_routes_remain_out_of_scope():
    client = TestClient(app)
    auth = {"Authorization": f"Bearer {jwt_for()}"}
    assert client.get("/api/v1/workspace/files", headers=auth).status_code == 501


def test_existing_routes_remain_available():
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/api/files/not-present.txt").status_code == 404


def test_pagination_contract():
    assert PaginationParams().limit == 10
    assert PaginationParams(limit=100, before="opaque", after="opaque").limit == 100
    with pytest.raises(ValueError):
        PaginationParams(limit=101)
    with pytest.raises(ValueError):
        PaginationParams(limit=0)


def test_jwt_dependency_rejects_missing_and_invalid_tokens(monkeypatch):
    client = TestClient(app)
    assert client.get("/api/v1/me").status_code == 401
    assert client.get("/api/v1/me", headers={"Authorization": "Bearer invalid"}).status_code == 401


def test_dev_auth_routes_are_unavailable_by_default(monkeypatch):
    monkeypatch.setenv("DEV_AUTH_ENABLED", "false")
    response = TestClient(app).get("/api/v1/dev/profiles")
    assert response.status_code == 404


def test_cors_metadata_is_present():
    response = TestClient(app).options(
        "/api/v1/me",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "GET"},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
