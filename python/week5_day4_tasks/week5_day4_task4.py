from week5_day4_task3 import request_counter

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_missing_key(client):
    response = client.post("/chat", params={"message": "Hello"})

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"

def test_invalid_key(client):
    response = client.post(
        "/chat",
        params={"message": "Hello"},
        headers={"x-api-key": "wrong"}
    )

    assert response.status_code == 403
    assert response.json()["error"] == "forbidden"

def test_valid_key(client):
    response = client.post(
        "/chat",
        params={"message": "Hello"},
        headers={"x-api-key": "key123"}
    )

    assert response.status_code == 200
    assert response.json()["user"] == "user1"

def test_chat_success(client):
    response = client.post(
        "/chat",
        params={"message": "Hello Python"},
        headers={"x-api-key": "key123"}
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Fake LLM response"

def test_validation(client):
    response = client.post(
        "/chat",
        headers={"x-api-key": "key123"}
    )

    assert response.status_code == 422

def test_session_not_found(client):
    response = client.get(
        "/sessions/unknown",
        headers={"x-api-key": "key123"}
    )

    assert response.status_code == 404
    assert response.json()["error"] == "not_found"
    assert response.json()["detail"] == "Session not found"

def test_session_success(client):
    response = client.get(
        "/sessions/123",
        headers={"x-api-key": "key456"}
    )

    assert response.status_code == 200
    assert response.json()["user"] == "user2"

def test_request_counter(client):
    before = request_counter["user1"]

    client.get(
        "/sessions/123",
        headers={"x-api-key": "key123"}
    )

    assert request_counter["user1"] == before + 1