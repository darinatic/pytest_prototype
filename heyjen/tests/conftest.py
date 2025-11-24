import pytest
import sys
import os
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

from Routers.api_scenario_based_learning_v2 import router

@pytest.fixture
def app():
    app = FastAPI()
    app.include_router(router)
    return app

@pytest.fixture
def client(app):
    return TestClient(app)

@pytest.fixture
def mock_db():
    with patch("Routers.api_scenario_based_learning_v2.call_db", new_callable=AsyncMock) as mock:
        yield mock