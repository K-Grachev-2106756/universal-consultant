from fastapi.testclient import TestClient

from agent_api.app import create_app
from tests.test_collections import _service
from tests.test_run import _client


def test_root_opens_local_swagger(tmp_path) -> None:
    client, _gateway, _service_obj = _client(tmp_path)

    root = client.get("/", follow_redirects=False)
    docs = client.get("/docs")
    script = client.get("/swagger/swagger-ui-bundle.js")
    style = client.get("/swagger/swagger-ui.css")

    assert root.status_code == 307
    assert root.headers["location"] == "/docs"
    assert docs.status_code == 200
    assert "/swagger/swagger-ui-bundle.js" in docs.text
    assert "/swagger/swagger-ui.css" in docs.text
    assert "cdn.jsdelivr.net" not in docs.text
    assert script.status_code == 200
    assert script.text.startswith("/*!")
    assert style.status_code == 200
    assert ".swagger-ui" in style.text


def test_openapi_explains_agent_header_and_run(tmp_path) -> None:
    service, _gateway = _service(tmp_path)
    client = TestClient(create_app(service))
    spec = client.get("/openapi.json")

    assert spec.status_code == 200
    body = spec.json()
    assert "X-Agent-Id" in body["info"]["description"]
    assert body["info"]["title"] == "Universal Consultant"
    run = body["paths"]["/agent/run"]["post"]
    header = next(item for item in run["parameters"] if item["name"] == "X-Agent-Id")
    assert header["in"] == "header"
    assert header["required"] is False
    assert "GET /agents" in header["description"]
    assert run["summary"] == "Провести реплику"
    schemas = body["components"]["schemas"]
    assert "channel" in schemas["RunRequest"]["properties"]
    assert schemas["AgentSummary"]["properties"]["id"]["description"]
    assert "Агенты" in {tag["name"] for tag in body["tags"]}
