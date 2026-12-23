import pytest
from fastapi.testclient import TestClient
from week5_day4_task3 import app, get_llm_client, get_db


class FakeLLM:
    async def chat(self, message):
        return "Fake LLM response"


class FakeDatabase:
    async def save_message(self, message):
        return "Message saved"


@pytest.fixture
def client():

    app.dependency_overrides[get_llm_client] = lambda: FakeLLM()
    app.dependency_overrides[get_db] = lambda: FakeDatabase()

    test_client = TestClient(app)

    yield test_client

    app.dependency_overrides.clear()