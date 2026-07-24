from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_root_returns_app_name() -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "PlaceIt AI Backend"


def test_health_check_reports_service_status() -> None:
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert "database" in body["checks"]
    assert "redis" in body["checks"]


def test_unknown_route_returns_404_json() -> None:
    response = client.get("/api/v1/this-route-does-not-exist")
    assert response.status_code == 404
