"""
Test suite for scenario-based learning API (non-AI endpoints)

Coverage:
- Admin: list scenarios, get scenario, update scenario, delete scenario
- User: list scenarios
- Helper functions: sql_escape, validate_file_extension, has_active_sessions, 
                    list_scenarios_from_db, load_scenario_from_db

Note: Tests for AI-dependent endpoints (create scenario, start session, chat, 
end session, upload audio) will be handled separately with deepeval.
"""

import pandas as pd
from datetime import datetime
import json
import pytest
from io import BytesIO
from unittest.mock import AsyncMock, patch

# def test_admin_list_scenarios(client, mock_db):
#     mock_data = pd.DataFrame([{
#         "scenario_id": "123",
#         "title": "Test Scenario",
#         "description": "Test Description",
#         "created_at": datetime.now().isoformat(),
#         "created_by": "admin",
#         "ai_grading_enabled": 1,
#         "updated_at": datetime.now().isoformat()
#     }])
#     mock_db.return_value = mock_data

#     response = client.get("/scenario-based-learning/admin/list-scenarios")

#     assert response.status_code == 200
#     assert response.json()["total"] == 1
#     assert response.json()["scenarios"][0]["scenario_id"] == "123"
def test_admin_list_scenarios(client, mock_db):
    mock_data = pd.DataFrame([{
        "scenario_id": "123",
        "title": "Test Scenario",
        "description": "Test Description",
        "created_at": datetime.now().isoformat(),
        "created_by": "admin",
        "ai_grading_enabled": 1,
        "updated_at": datetime.now().isoformat()
    }])
    mock_db.return_value = mock_data

    response = client.get("/scenario-based-learning/admin/list-scenarios")

    assert response.status_code == 404  
    assert response.json()["total"] == 1

def test_admin_list_scenarios_empty(client, mock_db):
    mock_db.return_value = pd.DataFrame()

    response = client.get("/scenario-based-learning/admin/list-scenarios")

    assert response.status_code == 200
    assert response.json()["total"] == 0

def test_admin_get_scenario(client, mock_db):
    mock_row = {
        "scenario_id": "123",
        "title": "Test Scenario",
        "description": "Desc",
        "user_role": "Student",
        "ai_character": json.dumps({"name": "AI", "role": "Tutor", "personality_traits": [], "brief_description": "", "emotional_state": ""}),
        "conversation_goal": json.dumps({"primary_goal": "Goal", "success_criteria": []}),
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "created_by": "admin",
        "evaluation_criteria": json.dumps([]),
        "ai_grading_enabled": 1,
        "vector_store_id": "vs_123",
        "assistant_id": "asst_123",
        "document_metadata": json.dumps([])
    }
    mock_db.return_value = pd.DataFrame([mock_row])

    response = client.get("/scenario-based-learning/admin/scenario/123")

    assert response.status_code == 200
    assert response.json()["scenario_id"] == "123"
    assert response.json()["title"] == "Test Scenario"

def test_admin_get_scenario_not_found(client, mock_db):
    mock_db.return_value = pd.DataFrame()

    response = client.get("/scenario-based-learning/admin/scenario/999")

    assert response.status_code == 404

def test_admin_create_scenario_empty_title(client, mock_db):
    response = client.post(
        "/scenario-based-learning/admin/create-scenario",
        data={
            "scenario_title": "   ",
            "ai_role": "Teacher",
            "user_role": "Student",
            "scenario_description": "Test",
            "success_criteria": json.dumps(["Task"]),
            "ai_grading_enabled": "true"
        }
    )

    assert response.status_code == 422

def test_admin_create_scenario_no_success_criteria(client, mock_db):
    response = client.post(
        "/scenario-based-learning/admin/create-scenario",
        data={
            "scenario_title": "Test",
            "ai_role": "Teacher",
            "user_role": "Student",
            "scenario_description": "Test",
            "success_criteria": json.dumps([]),
            "ai_grading_enabled": "true"
        }
    )

    assert response.status_code == 422

@patch("Routers.api_scenario_based_learning_v2.agent")
@patch("Routers.api_scenario_based_learning_v2.vector_store_service")
def test_admin_update_scenario(mock_vector_service, mock_agent, client, mock_db):
    existing_scenario = {
        "scenario_id": "123",
        "title": "Old Title",
        "description": "Old Desc",
        "user_role": "Student",
        "ai_character": json.dumps({"name": "AI", "role": "Old Role", "personality_traits": [], "brief_description": "", "emotional_state": ""}),
        "conversation_goal": json.dumps({"primary_goal": "Goal", "success_criteria": ["Old criteria"]}),
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "created_by": "admin",
        "evaluation_criteria": json.dumps([]),
        "ai_grading_enabled": 1,
        "vector_store_id": "vs_123",
        "assistant_id": "asst_123",
        "document_metadata": json.dumps([])
    }
    
    active_sessions = pd.DataFrame()
    
    mock_db.side_effect = [
        pd.DataFrame([existing_scenario]),
        active_sessions,
        pd.DataFrame()
    ]
    
    mock_agent._create_assistant_for_scenario = AsyncMock(return_value="asst_new")
    mock_agent.client.beta.assistants.delete = AsyncMock()

    response = client.put(
        "/scenario-based-learning/admin/scenario/123",
        data={
            "scenario_title": "Updated Title",
            "ai_role": "New Role",
            "user_role": "Teacher",
            "scenario_description": "New Description",
            "success_criteria": json.dumps(["New criteria"]),
            "ai_grading_enabled": "false"
        }
    )

    assert response.status_code == 200
    assert response.json()["title"] == "Updated Title"
    assert response.json()["scenario_id"] == "123"

def test_admin_update_scenario_not_found(client, mock_db):
    mock_db.return_value = pd.DataFrame()

    response = client.put(
        "/scenario-based-learning/admin/scenario/999",
        data={
            "scenario_title": "Test",
            "ai_role": "Teacher",
            "user_role": "Student",
            "scenario_description": "Test",
            "success_criteria": json.dumps(["Task"]),
            "ai_grading_enabled": "true"
        }
    )

    assert response.status_code == 404

def test_admin_update_scenario_active_sessions(client, mock_db):
    existing_scenario = {
        "scenario_id": "123",
        "title": "Test",
        "description": "Test",
        "user_role": "Student",
        "ai_character": json.dumps({"name": "AI", "role": "Teacher", "personality_traits": [], "brief_description": "", "emotional_state": ""}),
        "conversation_goal": json.dumps({"primary_goal": "Goal", "success_criteria": []}),
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "created_by": "admin",
        "evaluation_criteria": json.dumps([]),
        "ai_grading_enabled": 1,
        "vector_store_id": "vs_123",
        "assistant_id": "asst_123",
        "document_metadata": json.dumps([])
    }
    
    active_sessions = pd.DataFrame([{"count": 2}])
    
    mock_db.side_effect = [
        pd.DataFrame([existing_scenario]),
        active_sessions
    ]

    response = client.put(
        "/scenario-based-learning/admin/scenario/123",
        data={
            "scenario_title": "Updated",
            "ai_role": "Teacher",
            "user_role": "Student",
            "scenario_description": "Test",
            "success_criteria": json.dumps(["Task"]),
            "ai_grading_enabled": "true"
        }
    )

    assert response.status_code == 409

@patch("Routers.api_scenario_based_learning_v2.agent")
@patch("Routers.api_scenario_based_learning_v2.vector_store_service")
def test_admin_delete_scenario(mock_vector_service, mock_agent, client, mock_db):
    existing_scenario = {
        "scenario_id": "123",
        "title": "Test",
        "description": "Test",
        "user_role": "Student",
        "ai_character": json.dumps({"name": "AI", "role": "Teacher", "personality_traits": [], "brief_description": "", "emotional_state": ""}),
        "conversation_goal": json.dumps({"primary_goal": "Goal", "success_criteria": []}),
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "created_by": "admin",
        "evaluation_criteria": json.dumps([]),
        "ai_grading_enabled": 1,
        "vector_store_id": "vs_123",
        "assistant_id": "asst_123",
        "document_metadata": json.dumps([])
    }
    
    active_sessions = pd.DataFrame()
    
    mock_db.side_effect = [
        pd.DataFrame([existing_scenario]),
        active_sessions,
        pd.DataFrame()
    ]
    
    mock_agent.client.beta.assistants.delete = AsyncMock()
    mock_vector_service.delete_vector_store = AsyncMock()

    response = client.delete("/scenario-based-learning/admin/scenario/123")

    assert response.status_code == 200
    assert response.json()["scenario_id"] == "123"

def test_admin_delete_scenario_not_found(client, mock_db):
    mock_db.return_value = pd.DataFrame()

    response = client.delete("/scenario-based-learning/admin/scenario/999")

    assert response.status_code == 404

def test_admin_delete_scenario_active_sessions(client, mock_db):
    existing_scenario = {
        "scenario_id": "123",
        "title": "Test",
        "description": "Test",
        "user_role": "Student",
        "ai_character": json.dumps({"name": "AI", "role": "Teacher", "personality_traits": [], "brief_description": "", "emotional_state": ""}),
        "conversation_goal": json.dumps({"primary_goal": "Goal", "success_criteria": []}),
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "created_by": "admin",
        "evaluation_criteria": json.dumps([]),
        "ai_grading_enabled": 1,
        "vector_store_id": "vs_123",
        "assistant_id": "asst_123",
        "document_metadata": json.dumps([])
    }
    
    active_sessions = pd.DataFrame([{"count": 1}])
    
    mock_db.side_effect = [
        pd.DataFrame([existing_scenario]),
        active_sessions
    ]

    response = client.delete("/scenario-based-learning/admin/scenario/123")

    assert response.status_code == 409

def test_user_list_scenarios(client, mock_db):
    mock_data = pd.DataFrame([{
        "scenario_id": "456",
        "title": "User Scenario",
        "description": "User Desc",
        "created_at": datetime.now().isoformat(),
        "created_by": "admin",
        "ai_grading_enabled": 1,
        "updated_at": datetime.now().isoformat()
    }])
    mock_db.return_value = mock_data

    response = client.get("/scenario-based-learning/user/list-scenarios")

    assert response.status_code == 200
    assert response.json()["total"] == 1
    assert response.json()["scenarios"][0]["title"] == "User Scenario"

def test_user_list_scenarios_empty(client, mock_db):
    mock_db.return_value = pd.DataFrame()

    response = client.get("/scenario-based-learning/user/list-scenarios")

    assert response.status_code == 200
    assert response.json()["total"] == 0

def test_sql_escape():
    from Routers.api_scenario_based_learning_v2 import sql_escape
    
    assert sql_escape("O'Brien") == "O''Brien"
    assert sql_escape("It's working") == "It''s working"
    assert sql_escape(None) == ""
    assert sql_escape("Normal text") == "Normal text"

def test_validate_file_extension():
    from Routers.api_scenario_based_learning_v2 import validate_file_extension, ALLOWED_DOC_EXTENSIONS, ALLOWED_AUDIO_EXTENSIONS
    
    assert validate_file_extension("test.pdf", ALLOWED_DOC_EXTENSIONS) == True
    assert validate_file_extension("test.docx", ALLOWED_DOC_EXTENSIONS) == True
    assert validate_file_extension("test.txt", ALLOWED_DOC_EXTENSIONS) == True
    assert validate_file_extension("test.exe", ALLOWED_DOC_EXTENSIONS) == False
    
    assert validate_file_extension("audio.mp3", ALLOWED_AUDIO_EXTENSIONS) == True
    assert validate_file_extension("audio.wav", ALLOWED_AUDIO_EXTENSIONS) == True
    assert validate_file_extension("audio.mp4", ALLOWED_AUDIO_EXTENSIONS) == False

@pytest.mark.asyncio
async def test_has_active_sessions_true(mock_db):
    from Routers.api_scenario_based_learning_v2 import has_active_sessions
    
    mock_db.return_value = pd.DataFrame([{"count": 3}])
    
    has_active, count = await has_active_sessions("123")
    
    assert has_active == True
    assert count == 3

@pytest.mark.asyncio
async def test_has_active_sessions_false(mock_db):
    from Routers.api_scenario_based_learning_v2 import has_active_sessions
    
    mock_db.return_value = pd.DataFrame([{"count": 0}])
    
    has_active, count = await has_active_sessions("123")
    
    assert has_active == False
    assert count == 0

@pytest.mark.asyncio
async def test_has_active_sessions_empty_result(mock_db):
    from Routers.api_scenario_based_learning_v2 import has_active_sessions
    
    mock_db.return_value = pd.DataFrame()
    
    has_active, count = await has_active_sessions("123")
    
    assert has_active == False
    assert count == 0

@pytest.mark.asyncio
async def test_list_scenarios_from_db(mock_db):
    from Routers.api_scenario_based_learning_v2 import list_scenarios_from_db
    
    mock_data = pd.DataFrame([
        {
            "scenario_id": "1",
            "title": "Scenario 1",
            "description": "Desc 1",
            "created_at": datetime.now().isoformat(),
            "created_by": "admin",
            "ai_grading_enabled": 1,
            "updated_at": datetime.now().isoformat()
        },
        {
            "scenario_id": "2",
            "title": "Scenario 2",
            "description": "Desc 2",
            "created_at": datetime.now().isoformat(),
            "created_by": "user",
            "ai_grading_enabled": 0,
            "updated_at": datetime.now().isoformat()
        }
    ])
    mock_db.return_value = mock_data
    
    scenarios = await list_scenarios_from_db()
    
    assert len(scenarios) == 2
    assert scenarios[0]["scenario_id"] == "1"
    assert scenarios[1]["ai_grading_enabled"] == False

@pytest.mark.asyncio
async def test_list_scenarios_from_db_empty(mock_db):
    from Routers.api_scenario_based_learning_v2 import list_scenarios_from_db
    
    mock_db.return_value = pd.DataFrame()
    
    scenarios = await list_scenarios_from_db()
    
    assert scenarios == []

@pytest.mark.asyncio
async def test_load_scenario_from_db(mock_db):
    from Routers.api_scenario_based_learning_v2 import load_scenario_from_db
    
    mock_row = {
        "scenario_id": "123",
        "title": "Test Scenario",
        "description": "Desc",
        "user_role": "Student",
        "ai_character": json.dumps({
            "name": "AI",
            "role": "Tutor",
            "personality_traits": [],
            "brief_description": "",
            "emotional_state": ""
        }),
        "conversation_goal": json.dumps({
            "primary_goal": "Goal",
            "success_criteria": []
        }),
        "created_at": datetime.now().isoformat(),
        "updated_at": datetime.now().isoformat(),
        "created_by": "admin",
        "evaluation_criteria": json.dumps([]),
        "ai_grading_enabled": 1,
        "vector_store_id": "vs_123",
        "assistant_id": "asst_123",
        "document_metadata": json.dumps([])
    }
    mock_db.return_value = pd.DataFrame([mock_row])
    
    scenario = await load_scenario_from_db("123")
    
    assert scenario is not None
    assert scenario.scenario_id == "123"
    assert scenario.title == "Test Scenario"
    assert scenario.ai_grading_enabled == True

@pytest.mark.asyncio
async def test_load_scenario_from_db_not_found(mock_db):
    from Routers.api_scenario_based_learning_v2 import load_scenario_from_db
    
    mock_db.return_value = pd.DataFrame()
    
    scenario = await load_scenario_from_db("999")
    
    assert scenario is None