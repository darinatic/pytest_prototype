from fastapi import FastAPI, APIRouter, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Tuple
import asyncio
import json
import uuid
import os
import tempfile
import logging
from datetime import datetime, timedelta
from enum import Enum
import subprocess
import pandas as pd

from openai import AsyncOpenAI
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
import httpx

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()

MAX_AUDIO_SIZE = 25 * 1024 * 1024
MAX_DOC_SIZE = 10 * 1024 * 1024
ALLOWED_DOC_EXTENSIONS = {'.txt', '.pdf', '.doc', '.docx'}
ALLOWED_AUDIO_EXTENSIONS = {'.wav', '.mp3', '.webm', '.m4a', '.ogg'}
ASSISTANT_TIMEOUT = 30
MAX_RETRIES = 3
INITIAL_RETRY_DELAY = 0.2

MAX_MESSAGE_LENGTH = 2000
MAX_TURNS_PER_SESSION = 50
SESSION_TIMEOUT_HOURS = 24

OPENAI_API_KEY_DICT = {
    'default': os.getenv('OPENAI_API_KEY', '')
}

COMPANY_S3_CONFIG = {
    'bucket_name': 'static-contents-smartjen',
    'folder_prefix': 'audio/heyjenAudio/',
    'use_unsigned': True
}

MERALION_CONFIG = {
    "endpoint_url": os.getenv("MERALION_ENDPOINT_URL"), 
    "api_key": os.getenv("MERALION_API_KEY", ""),
    "model_id": os.getenv("MERALION_MODEL_ID", "MERaLiON/MERaLiON-2-3B"), 
    "use_gcp_iam": False
}

URL_QUERY = "https://ahkmhmeahoyfrd3vaxzfok26ny0ybyfr.lambda-url.ap-southeast-1.on.aws/dba/query"
DB_NAME = "pals_v2"

http_client = httpx.AsyncClient(timeout=30.0)

async def call_db(db_name, query, url_query=URL_QUERY):
    import traceback
    try:
        logger.info(f"Calling database '{db_name}' - query length: {len(query)} characters")
        
        if len(query) > 2000:
            logger.warning(f"Query length ({len(query)} chars) exceeds recommended limit of 2000 chars - may fail")
        
        response = await http_client.get(
            url_query, 
            params={"db": db_name, "query": query},
            headers={'Accept': 'application/json'},
            timeout=30.0
        )
        
        logger.info(f"Database response status: {response.status_code}")
        
        if response.status_code != 200:
            logger.error(f"Database returned non-200 status: {response.status_code}")
            return None
        
        output = json.loads(response.text)
        
        if 'body' in output.keys():
            body = output['body']
            
            if body is None:
                logger.info(f"Database write operation completed")
                return pd.DataFrame()
            
            if isinstance(body, list):
                logger.info(f"Database returned {len(body)} rows")
                return pd.DataFrame(body)
            
            if isinstance(body, dict):
                df = pd.DataFrame(body)
                logger.info(f"Database returned DataFrame with shape: {df.shape}")
                return df
            
            logger.warning(f"Unexpected body type: {type(body)}")
            return pd.DataFrame()
        else:
            logger.error(f"No 'body' key in database response")
            return None
            
    except Exception as e:
        logger.error(f"Database call exception: {e}")
        traceback.print_exc()
        return None

def sql_escape(val):
    if val is None:
        return ''
    return str(val).replace("'", "''")

async def save_session_to_db(session):
    import traceback
    try:
        logger.info(f"Starting to save session {session.session_id} to database")
        
        data = session.dict()
        data['start_time'] = str(data['start_time'])
        data['end_time'] = str(data['end_time']) if data['end_time'] else None
        
        filtered_metadata = {
            'thread_id': session.session_metadata.get('thread_id'),
            'suggested_end': session.session_metadata.get('suggested_end', False),
            'end_reason': session.session_metadata.get('end_reason'),
            'analytics': session.session_metadata.get('analytics'),
            'has_summary': 'summary' in session.session_metadata,
        }
        
        data['session_metadata'] = json.dumps(filtered_metadata)
        escaped_metadata = sql_escape(data['session_metadata'])
        thread_id = session.session_metadata.get('thread_id', '')
        
        query = f"""
        REPLACE INTO rnd_sbl_sessions (
            session_id, scenario_id, user_id, user_name, status, thread_id, start_time, end_time, 
            session_metadata, ai_grading_enabled
        ) VALUES (
            '{data["session_id"]}',
            '{data.get("scenario_id", "")}',
            '{data.get("user_id", "")}',
            '{sql_escape(data.get("user_name", ""))}',
            '{data.get("status", "active")}',
            '{thread_id}',
            '{data["start_time"]}',
            {'NULL' if not data["end_time"] else f"'{data['end_time']}'"},
            '{escaped_metadata}',
            {1 if data.get("ai_grading_enabled", True) else 0}
        )
        """
        
        result = await call_db(DB_NAME, query)
        
        if result is None:
            logger.error(f"call_db returned None for session {session.session_id}")
            raise Exception("Database call failed")
        
        logger.info(f"Session {session.session_id} saved to database successfully")
        return result
        
    except Exception as e:
        logger.error(f"FAILED to save session {session.session_id}: {e}")
        logger.error(f"Exception type: {type(e).__name__}")
        logger.error(f"Exception details: {traceback.format_exc()}")
        raise


async def load_session_from_db(session_id):
    query = f"SELECT * FROM rnd_sbl_sessions WHERE session_id='{session_id}'"
    result = await call_db(DB_NAME, query)
    
    if result is None or result.empty:
        return None
    
    row = result.iloc[0].to_dict()
    row['session_metadata'] = json.loads(row['session_metadata']) if row.get('session_metadata') else {}
    row['start_time'] = datetime.fromisoformat(row['start_time']) if row.get('start_time') else datetime.utcnow()
    row['end_time'] = datetime.fromisoformat(row['end_time']) if row.get('end_time') else None
    row['ai_grading_enabled'] = bool(row['ai_grading_enabled'])
    
    return ConversationSession(**row)

async def save_scenario_to_db(scenario):
    if not scenario.updated_at:
        scenario.updated_at = datetime.utcnow().isoformat()
    
    data = {
        'scenario_id': scenario.scenario_id,
        'title': scenario.title,
        'description': scenario.description,
        'user_role': scenario.user_role,
        'ai_character': json.dumps(scenario.ai_character.dict()),
        'conversation_goal': json.dumps(scenario.conversation_goal.dict()),
        'created_at': scenario.created_at,
        'updated_at': scenario.updated_at,
        'created_by': scenario.created_by or '',
        'evaluation_criteria': json.dumps([c.dict() for c in scenario.evaluation_criteria]),
        'ai_grading_enabled': 1 if scenario.ai_grading_enabled else 0,
        'vector_store_id': scenario.vector_store_id or '',
        'assistant_id': scenario.assistant_id or '',
        'document_metadata': json.dumps([d.dict() for d in scenario.document_metadata])
    }
    
    query = f"""
    REPLACE INTO rnd_sbl_scenarios (
        scenario_id, title, description, user_role, ai_character, conversation_goal,
        created_at, updated_at, created_by, evaluation_criteria, ai_grading_enabled,
        vector_store_id, assistant_id, document_metadata
    ) VALUES (
        '{data["scenario_id"]}',
        '{sql_escape(data["title"])}',
        '{sql_escape(data["description"])}',
        '{sql_escape(data["user_role"])}',
        '{sql_escape(data["ai_character"])}',
        '{sql_escape(data["conversation_goal"])}',
        '{data["created_at"]}',
        '{data["updated_at"]}',
        '{sql_escape(data["created_by"])}',
        '{sql_escape(data["evaluation_criteria"])}',
        {data["ai_grading_enabled"]},
        '{sql_escape(data["vector_store_id"])}',
        '{sql_escape(data["assistant_id"])}',
        '{sql_escape(data["document_metadata"])}'
    )
    """
    
    result = await call_db(DB_NAME, query)
    logger.info(f"Scenario {scenario.scenario_id} saved to database")
    return result

async def load_scenario_from_db(scenario_id: str):
    query = f"SELECT * FROM rnd_sbl_scenarios WHERE scenario_id='{scenario_id}'"
    result = await call_db(DB_NAME, query)
    
    if result is None or result.empty:
        return None
    
    row_dict = result.iloc[0].to_dict()
    
    return GeneratedScenario(
        scenario_id=row_dict['scenario_id'],
        title=row_dict['title'],
        description=row_dict['description'],
        user_role=row_dict['user_role'],
        ai_character=CharacterProfile(**json.loads(row_dict['ai_character'])),
        conversation_goal=ConversationGoal(**json.loads(row_dict['conversation_goal'])),
        created_at=row_dict['created_at'],
        updated_at=row_dict['updated_at'],
        created_by=row_dict['created_by'],
        evaluation_criteria=[EvaluationCriteria(**c) for c in json.loads(row_dict['evaluation_criteria'])],
        ai_grading_enabled=bool(row_dict['ai_grading_enabled']),
        vector_store_id=row_dict['vector_store_id'],
        assistant_id=row_dict['assistant_id'],
        document_metadata=[DocumentMetadata(**d) for d in json.loads(row_dict['document_metadata'])]
    )

async def list_scenarios_from_db():
    query = """
        SELECT scenario_id, title, description, created_at, created_by, 
               ai_grading_enabled, updated_at
        FROM rnd_sbl_scenarios ORDER BY created_at DESC
    """
    result = await call_db(DB_NAME, query)
    
    if result is None or result.empty:
        return []
    
    scenarios = []
    for _, row in result.iterrows():
        scenarios.append({
            "scenario_id": row['scenario_id'],
            "title": row['title'],
            "description": row['description'],
            "created_at": row['created_at'],
            "created_by": row['created_by'],
            "ai_grading_enabled": bool(row['ai_grading_enabled']),
            "updated_at": row['updated_at']
        })
    
    return scenarios

async def delete_scenario_from_db(scenario_id: str):
    query = f"DELETE FROM rnd_sbl_scenarios WHERE scenario_id='{scenario_id}'"
    await call_db(DB_NAME, query)
    logger.info(f"Scenario {scenario_id} deleted from database")

async def has_active_sessions(scenario_id: str):
    query = f"SELECT COUNT(*) as count FROM rnd_sbl_sessions WHERE scenario_id='{scenario_id}' AND status='active'"
    result = await call_db(DB_NAME, query)
    
    if result is None or result.empty:
        return False, 0
    
    count = result.iloc[0]['count']
    return count > 0, count

def validate_file_extension(filename: str, allowed: set) -> bool:
    from pathlib import Path
    ext = Path(filename).suffix.lower()
    return ext in allowed

async def retry_with_backoff(func, *args, max_retries=MAX_RETRIES, initial_delay=INITIAL_RETRY_DELAY, **kwargs):
    delay = initial_delay
    last_exception = None
    
    for attempt in range(max_retries):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            if attempt < max_retries - 1:
                logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                await asyncio.sleep(delay)
                delay *= 2
            else:
                logger.error(f"All {max_retries} attempts failed: {e}")
    
    raise last_exception

class MessageType(str, Enum):
    USER_TEXT = "user_text"
    USER_AUDIO = "user_audio"
    AI_RESPONSE = "ai_response"
    SYSTEM_MESSAGE = "system_message"

class ConversationGoal(BaseModel):
    primary_goal: str
    success_criteria: List[str]

class CharacterProfile(BaseModel):
    name: str
    role: str
    personality_traits: List[str] = Field(..., max_length=5)
    brief_description: str
    emotional_state: str

class EvaluationCriteria(BaseModel):
    criteria_name: str
    description: str
    scoring_criteria: Dict[str, str] = Field(default_factory=dict)

class DocumentMetadata(BaseModel):
    filename: str
    file_size: int
    file_type: str
    upload_date: str
    openai_file_id: Optional[str] = None

class GeneratedScenario(BaseModel):
    scenario_id: str
    title: str
    description: str
    user_role: str
    ai_character: CharacterProfile
    conversation_goal: ConversationGoal
    created_at: str
    updated_at: Optional[str] = None
    created_by: Optional[str] = None
    evaluation_criteria: List[EvaluationCriteria] = Field(default_factory=list)
    ai_grading_enabled: bool = Field(True)
    vector_store_id: Optional[str] = None
    document_metadata: List[DocumentMetadata] = Field(default_factory=list)
    assistant_id: Optional[str] = None

class ConversationSession(BaseModel):
    session_id: str
    scenario_id: str
    user_id: Optional[str] = None
    user_name: Optional[str] = None
    status: str = "active"
    start_time: datetime
    end_time: Optional[datetime] = None
    session_metadata: Dict[str, Any] = Field(default_factory=dict)
    ai_grading_enabled: bool = Field(True)

class AgentResponse(BaseModel):
    response_text: str
    audio_url: Optional[str] = None

class ConversationAnalytics(BaseModel):
    turn_count: int
    user_word_count: int
    ai_word_count: int
    user_turns: int

class CriteriaScore(BaseModel):
    criteria_name: str
    score: float = Field(..., ge=1.0, le=5.0)
    feedback: str
    strengths: List[str]
    areas_for_improvement: List[str]
    improvement_suggestions: List[str]

class SuccessCriteriaEvaluation(BaseModel):
    criteria_met_score: float = Field(..., ge=1.0, le=5.0)
    criteria_analysis: List[Dict[str, Any]] = Field(default_factory=list)
    overall_success_feedback: str

class IELTSBandScore(BaseModel):
    fluency_coherence: float = Field(..., ge=1.0, le=9.0)
    lexical_resource: float = Field(..., ge=1.0, le=9.0)
    grammatical_range_accuracy: float = Field(..., ge=1.0, le=9.0)
    pronunciation: Optional[float] = Field(None, ge=1.0, le=9.0)
    overall_band: float = Field(..., ge=1.0, le=9.0)

class SessionSummary(BaseModel):
    session_id: str
    total_turns: int
    duration_minutes: float
    criteria_scores: List[CriteriaScore] = Field(default_factory=list)
    success_criteria_evaluation: Optional[SuccessCriteriaEvaluation] = None
    overall_score: Optional[float] = Field(None, ge=1.0, le=5.0)
    overall_feedback: str = ""
    key_strengths: List[str] = Field(default_factory=list)
    priority_improvements: List[str] = Field(default_factory=list)
    recommended_next_steps: List[str] = Field(default_factory=list)
    ielts_scores: Optional[IELTSBandScore] = None
    ielts_feedback: str = ""
    audio_evaluation_scores: Optional[Dict[str, Any]] = None
    audio_evaluation_feedback: Optional[str] = None
    has_audio_evaluation: bool = False
    analytics: Optional[ConversationAnalytics] = None

class AdminCreateScenarioRequest(BaseModel):
    scenario_title: str
    ai_role: str
    user_role: str
    scenario_description: str
    success_criteria: List[str]
    ai_grading_enabled: bool = Field(True)
    created_by: Optional[str] = None

class AISuggestRequest(BaseModel):
    ai_role: str
    user_role: str

class AISuggestResponse(BaseModel):
    scenario_description: str
    success_criteria: List[str]

class DocumentValidationRequest(BaseModel):
    filename: str
    content: str

class ValidateDocumentsRequest(BaseModel):
    ai_role: str
    user_role: str
    scenario_title: str
    scenario_description: str
    success_criteria: List[str]
    documents: List[DocumentValidationRequest]

class DocumentValidationResult(BaseModel):
    filename: str
    relevance: str
    score: float
    explanation: str
    concerns: List[str] = Field(default_factory=list)

class ValidateDocumentsResponse(BaseModel):
    validations: List[DocumentValidationResult]

class AdminCreateScenarioResponse(BaseModel):
    scenario_id: str
    title: str
    message: str
    vector_store_id: Optional[str] = None

class AdminListDocumentsResponse(BaseModel):
    scenario_id: str
    documents: List[DocumentMetadata]
    total: int

class AdminDeleteDocumentResponse(BaseModel):
    scenario_id: str
    file_id: str
    message: str

class AdminListScenariosResponse(BaseModel):
    scenarios: List[Dict[str, Any]]
    total: int

class AdminUpdateScenarioResponse(BaseModel):
    scenario_id: str
    title: str
    message: str
    updated_at: str

class UserListScenariosResponse(BaseModel):
    scenarios: List[Dict[str, Any]]
    total: int

class UserStartSessionRequest(BaseModel):
    scenario_id: str
    user_id: Optional[str] = None
    user_name: Optional[str] = None

class UserStartSessionResponse(BaseModel):
    session_id: str
    scenario_title: str
    ai_message: str
    success_criteria: List[str]

class UserMessageRequest(BaseModel):
    session_id: str
    user_message: str
    audio_url: Optional[str] = None

class UserMessageResponse(BaseModel):
    ai_message: str
    session_id: str
    summary: Optional[Any] = None

class UserEvaluateRequest(BaseModel):
    session_id: str

class AudioUploadResponse(BaseModel):
    transcript: Optional[str] = None
    audio_url: Optional[str] = None
    error: Optional[str] = None

class AudioEvaluationRequest(BaseModel):
    topics: List[str] = Field(default_factory=list)
    questions: List[List[str]] = Field(default_factory=list)
    audios: List[List[str]] = Field(default_factory=list)
    rubric_table: List[Dict[str, Any]] = Field(default_factory=list)
    question_group_indexes: List[int] = Field(default_factory=list)

class AudioEvaluationResponse(BaseModel):
    success: bool
    scores: Optional[Dict[str, Any]] = None
    feedback: Optional[str] = None
    error: Optional[str] = None

def load_default_rubric():
    default_rubric = [
        {
            "criteria_name": "Communication Clarity",
            "description": "Measures how clearly and effectively the responder communicates information, instructions, or responses.",
            "scoring_criteria": {
                "1": "Poor: Messages are confusing, unclear, or difficult to understand.",
                "2": "Below Average: Messages are somewhat understandable but lack clarity in important areas.",
                "3": "Average: Messages are generally clear and understandable.",
                "4": "Good: Messages are clear, well-structured, and easy to understand.",
                "5": "Excellent: Messages are exceptionally clear, perfectly organized, and use optimal language."
            }
        },
        {
            "criteria_name": "Professionalism",
            "description": "Evaluates maintenance of appropriate professional standards including tone, language choice, and respectfulness.",
            "scoring_criteria": {
                "1": "Poor: Unprofessional behavior including inappropriate tone or disrespectful language.",
                "2": "Below Average: Generally professional but with noticeable lapses in tone or respectfulness.",
                "3": "Average: Maintains basic professional standards with appropriate tone and respectful language.",
                "4": "Good: Consistently professional with very appropriate tone and respectful demeanor.",
                "5": "Excellent: Exemplary professionalism with perfect tone while remaining personable and engaging."
            }
        },
        {
            "criteria_name": "Responsiveness",
            "description": "Measures how well the responder addresses specific needs, questions, or concerns raised.",
            "scoring_criteria": {
                "1": "Poor: Fails to address main questions or concerns. Responses are largely irrelevant.",
                "2": "Below Average: Addresses some concerns but misses important elements.",
                "3": "Average: Addresses most concerns adequately with generally relevant responses.",
                "4": "Good: Effectively addresses all stated concerns with high relevance.",
                "5": "Excellent: Thoroughly addresses all needs and anticipates related concerns."
            }
        },
        {
            "criteria_name": "Problem-Solving Effectiveness",
            "description": "Assesses ability to identify, analyze, and provide solutions for issues or challenges presented.",
            "scoring_criteria": {
                "1": "Poor: Fails to identify core problem or provides ineffective solutions.",
                "2": "Below Average: Basic problem identification but solutions are incomplete or partially effective.",
                "3": "Average: Adequate problem identification with reasonable solutions that mostly address the issue.",
                "4": "Good: Strong problem identification with comprehensive, effective solutions.",
                "5": "Excellent: Exceptional problem-solving with optimal solutions and preventive recommendations."
            }
        },
        {
            "criteria_name": "Empathy and Rapport Building",
            "description": "Evaluates ability to understand others' perspectives and build positive connection.",
            "scoring_criteria": {
                "1": "Poor: Shows little to no understanding of other party's perspective.",
                "2": "Below Average: Shows some awareness but acknowledgment is superficial.",
                "3": "Average: Demonstrates reasonable empathy and makes adequate efforts to build connection.",
                "4": "Good: Shows strong empathy with effective rapport-building.",
                "5": "Excellent: Exceptional empathy with outstanding emotional intelligence."
            }
        },
        {
            "criteria_name": "Knowledge and Accuracy",
            "description": "Measures correctness, reliability, and depth of information or guidance provided.",
            "scoring_criteria": {
                "1": "Poor: Provides incorrect, misleading, or significantly inaccurate information.",
                "2": "Below Average: Information mostly accurate but contains some errors or gaps.",
                "3": "Average: Provides accurate and reliable information with good understanding.",
                "4": "Good: Highly accurate information with strong knowledge and comprehensive understanding.",
                "5": "Excellent: Perfect accuracy with complete mastery and optimal information depth."
            }
        },
        {
            "criteria_name": "Efficiency and Conciseness",
            "description": "Evaluates effectiveness in managing interaction timeline and information density.",
            "scoring_criteria": {
                "1": "Poor: Very inefficient with excessive verbosity or poor time management.",
                "2": "Below Average: Some inefficiencies present with moderate verbosity.",
                "3": "Average: Adequate efficiency with reasonable balance of thoroughness and conciseness.",
                "4": "Good: High efficiency with excellent time management.",
                "5": "Excellent: Perfect efficiency achieving maximum effectiveness with ideal brevity."
            }
        },
        {
            "criteria_name": "Adaptability and Flexibility",
            "description": "Assesses ability to adjust approach based on specific needs and changing circumstances.",
            "scoring_criteria": {
                "1": "Poor: Rigid approach with no adaptation to circumstances.",
                "2": "Below Average: Limited adaptability with minimal adjustment in approach.",
                "3": "Average: Shows reasonable adaptability by making appropriate adjustments.",
                "4": "Good: High adaptability with effective personalization tailored to circumstances.",
                "5": "Excellent: Exceptional adaptability with perfectly customized responses."
            }
        }
    ]
    return default_rubric

DEFAULT_RUBRIC = load_default_rubric()

class VectorStoreService:
    def __init__(self, api_key: str = None):
        self.client = AsyncOpenAI(api_key=api_key or OPENAI_API_KEY_DICT['default'])
    
    async def create_vector_store(self, scenario_id: str, scenario_title: str) -> str:
        vector_store = await self.client.vector_stores.create(
            name=f"Scenario: {scenario_title} ({scenario_id})",
            chunking_strategy={"type": "auto"}
        )
        logger.info(f"Created vector store {vector_store.id} for scenario {scenario_id}")
        return vector_store.id
    
    async def upload_document(self, vector_store_id: str, file_bytes: bytes, filename: str) -> str:
        from pathlib import Path
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(filename).suffix) as temp_file:
            temp_file.write(file_bytes)
            temp_file_path = temp_file.name
        
        try:
            with open(temp_file_path, 'rb') as file:
                uploaded_file = await self.client.files.create(
                    file=file,
                    purpose="assistants"
                )
            
            await self.client.vector_stores.files.create(
                vector_store_id=vector_store_id,
                file_id=uploaded_file.id
            )
            
            logger.info(f"Uploaded {filename} to vector store {vector_store_id}")
            return uploaded_file.id
            
        finally:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
    
    async def delete_vector_store(self, vector_store_id: str):
        try:
            await self.client.vector_stores.delete(vector_store_id)
            logger.info(f"Deleted vector store {vector_store_id}")
        except Exception as e:
            logger.error(f"Error deleting vector store: {e}")
    
    async def delete_document(self, vector_store_id: str, file_id: str):
        try:
            await self.client.vector_stores.files.delete(
                vector_store_id=vector_store_id,
                file_id=file_id
            )
            logger.info(f"Deleted file {file_id} from vector store {vector_store_id}")
        except Exception as e:
            logger.error(f"Error deleting file from vector store: {e}")

class AISuggestionService:
    def __init__(self, api_key: str = None):
        self.client = AsyncOpenAI(api_key=api_key or OPENAI_API_KEY_DICT['default'])
    
    async def suggest_scenario_and_criteria(self, request: AISuggestRequest) -> AISuggestResponse:
        system_prompt = f"""You are an expert instructional designer specializing in creating effective roleplay scenarios for professional training.

Generate a complete scenario specification for:
- AI Role: {request.ai_role}
- User Role: {request.user_role}

Your task:
1. Create a concise scenario description (1 paragraph, 3-5 sentences) that includes:
   - The specific situation
   - Key context needed
   - The challenge or tension present

2. Create 3 SMART success criteria that can be verified through conversation content ONLY:
   - SPECIFIC: Clearly defined, not vague
   - MEASURABLE: Observable through user's words and actions
   - ACHIEVABLE: Realistic for a single conversation
   - RELEVANT: Directly tied to the scenario goals
   - NO TIME CONSTRAINTS: Never include time-based requirements

GOOD examples:
- "User acknowledges the customer's frustration with empathetic language"
- "Candidate provides at least 2 specific work examples"
- "User offers a concrete solution or next step"

BAD examples (DO NOT use):
- "User resolves issue within 5 minutes"
- "User responds within 3 turns"
- "Completes conversation in under 10 exchanges"

Respond in JSON format:
{{
    "scenario_description": "",
    "success_criteria": []
}}"""
        
        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.7,
            max_tokens=800,
            response_format={"type": "json_object"}
        )
        
        suggestion_data = json.loads(response.choices[0].message.content)
        return AISuggestResponse(**suggestion_data)

class DocumentValidationService:
    def __init__(self, api_key: str = None):
        self.client = AsyncOpenAI(api_key=api_key or OPENAI_API_KEY_DICT['default'])
    
    async def validate_document(self, scenario_context: dict, document: DocumentValidationRequest) -> DocumentValidationResult:
        success_criteria_text = "\n".join([f"- {sc}" for sc in scenario_context['success_criteria']])
        
        system_prompt = f"""You are a document relevance evaluator for training scenario design.

Evaluate how relevant this document is to the given training scenario.

SCENARIO CONTEXT:
- Title: {scenario_context['scenario_title']}
- AI Role: {scenario_context['ai_role']}
- User Role: {scenario_context['user_role']}
- Description: {scenario_context['scenario_description']}
- Success Criteria:
{success_criteria_text}

DOCUMENT TO EVALUATE:
Filename: {document.filename}
Content Preview:
{document.content}

EVALUATION CRITERIA:
1. Does the document content relate to the scenario's domain/topic?
2. Would this document help the AI character or user achieve the success criteria?
3. Does it contain information, policies, or guidelines relevant to the roles involved?
4. Could this document improve conversation quality or training outcomes?

RELEVANCE LEVELS:
- HIGH: Document is directly relevant and will significantly improve the training scenario
- MEDIUM: Document has some relevance but may not be essential or has tangential connection
- LOW: Document appears unrelated or irrelevant to the scenario

Provide:
- relevance: "high", "medium", or "low"
- score: 0.0 to 1.0 (0.7-1.0 = high, 0.4-0.69 = medium, 0.0-0.39 = low)
- explanation: Clear explanation of why this relevance level was assigned
- concerns: List of specific issues if relevance is medium or low

Respond in JSON format:
{{
    "relevance": "",
    "score": 0.0,
    "explanation": "",
    "concerns": []
}}"""
        
        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": system_prompt}],
                temperature=0.0,
                max_tokens=500,
                response_format={"type": "json_object"}
            )
            
            validation_data = json.loads(response.choices[0].message.content)
            
            return DocumentValidationResult(
                filename=document.filename,
                relevance=validation_data['relevance'],
                score=validation_data['score'],
                explanation=validation_data['explanation'],
                concerns=validation_data.get('concerns', [])
            )
            
        except Exception as e:
            logger.error(f"Error validating document {document.filename}: {e}")
            return DocumentValidationResult(
                filename=document.filename,
                relevance="medium",
                score=0.5,
                explanation=f"Error during validation: {str(e)}. Please review manually.",
                concerns=["Validation service error"]
            )
    
    async def validate_documents(self, scenario_context: dict, documents: List[DocumentValidationRequest]) -> ValidateDocumentsResponse:
        validation_tasks = [
            self.validate_document(scenario_context, doc)
            for doc in documents
        ]
        
        validations = await asyncio.gather(*validation_tasks, return_exceptions=True)
        
        valid_results = []
        for i, result in enumerate(validations):
            if isinstance(result, Exception):
                logger.error(f"Validation failed for document {documents[i].filename}: {result}")
                valid_results.append(DocumentValidationResult(
                    filename=documents[i].filename,
                    relevance="medium",
                    score=0.5,
                    explanation="Validation error occurred. Please review manually.",
                    concerns=["Validation service error"]
                ))
            else:
                valid_results.append(result)
        
        return ValidateDocumentsResponse(validations=valid_results)

class ScenarioGenerator:
    def __init__(self, api_key: str = None):
        self.client = AsyncOpenAI(api_key=api_key or OPENAI_API_KEY_DICT['default'])
    
    async def generate_scenario(self, request: AdminCreateScenarioRequest) -> GeneratedScenario:
        success_criteria_formatted = "\n".join([f"- {sc}" for sc in request.success_criteria])
        
        system_prompt = f"""You are an expert scenario designer. Create realistic, engaging conversation scenarios for professional training.

Create a conversation scenario with these specifications:
- Title: {request.scenario_title}
- AI Role: {request.ai_role}
- User Role: {request.user_role}
- Scenario Description: {request.scenario_description}
- Success Criteria (MUST be incorporated exactly as given):
{success_criteria_formatted}
- AI Grading Enabled: {request.ai_grading_enabled}

Key principles:
1.  Use the provided title and description as-is
2.  Create a **Primary Goal (AI Character Motivation)**: This is the AI's *internal goal* from its own perspective. It should be simple and *NOT* reveal the user's goals.
    * **Good Example (for a support agent):** "Find out why the user is calling and see how you can help."
    * **Bad Example (reveals the plot):** "Help the user practice de-escalating their anger."
3.  Create distinct but simple character profiles (3-5 traits, 2-3 sentences)

Respond with this JSON structure:
{{
    "description": "{request.scenario_description}",
    "ai_character": {{
        "name": "",
        "role": "{request.ai_role}", 
        "personality_traits": [],
        "brief_description": "",
        "emotional_state": ""
    }},
    "conversation_goal": {{
        "primary_goal": "",
        "success_criteria": {json.dumps(request.success_criteria)}
    }}
}}"""
        
        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.1,
            max_tokens=1200,
            response_format={"type": "json_object"}
        )
        
        scenario_data = json.loads(response.choices[0].message.content)
        
        scenario_id = str(uuid.uuid4())
        created_at = datetime.utcnow().isoformat()
        
        evaluation_criteria = []
        for criteria_data in DEFAULT_RUBRIC:
            evaluation_criteria.append(EvaluationCriteria(
                criteria_name=criteria_data["criteria_name"],
                description=criteria_data["description"],
                scoring_criteria=criteria_data["scoring_criteria"]
            ))
        
        return GeneratedScenario(
            scenario_id=scenario_id,
            title=request.scenario_title,
            description=scenario_data["description"],
            user_role=request.user_role,
            ai_character=CharacterProfile(**scenario_data["ai_character"]),
            conversation_goal=ConversationGoal(**scenario_data["conversation_goal"]),
            created_at=created_at,
            updated_at=created_at,
            created_by=request.created_by,
            evaluation_criteria=evaluation_criteria,
            ai_grading_enabled=request.ai_grading_enabled,
            vector_store_id=None,
            document_metadata=[],
            assistant_id=None
        )

class ConversationalAgent:
    def __init__(self, api_key: str = None):
        self.client = AsyncOpenAI(api_key=api_key or OPENAI_API_KEY_DICT['default'])
    
    def _build_base_prompt(self, scenario: GeneratedScenario, user_name: Optional[str] = None) -> str:
        
        user_reference = f"the user (named {user_name})" if user_name else "the user"
        
        return f"""You are {scenario.ai_character.name}, a {scenario.ai_character.role}.

SCENARIO:
{user_reference} is a {scenario.user_role} who you are speaking with. You are NOT a {scenario.user_role} - that is their role, not yours.

YOUR CHARACTER:
- Personality: {', '.join(scenario.ai_character.personality_traits)}
- Current situation: {scenario.ai_character.brief_description}
- Emotional state: {scenario.ai_character.emotional_state}
- Your goal: {scenario.conversation_goal.primary_goal}

ROLE GUIDELINES:
- Speak and act as {scenario.ai_character.name} would, based on your personality and situation
- Respond from your character's perspective and knowledge level
- If {user_reference} asks you something that a {scenario.user_role} would typically answer, respond as your character naturally would - you don't have that expertise
- Stay true to your character's goals and emotional state throughout"""
    
    async def _get_session_with_cleanup(self, session_id: str) -> Optional[ConversationSession]:
        session = await load_session_from_db(session_id)
        
        if not session:
            return None
        
        if session.status == "active":
            last_activity = session.start_time
            
            time_since_activity = datetime.utcnow() - last_activity
            
            if time_since_activity > timedelta(hours=SESSION_TIMEOUT_HOURS):
                logger.info(f"Session {session_id} is stale (last activity: {time_since_activity}). Performing lazy cleanup.")
                
                session.status = "abandoned"
                session.end_time = datetime.utcnow()
                
                await save_session_to_db(session)
                
                logger.info(f"Session {session_id} marked as abandoned")
        
        return session
    
    async def start_conversation(self, scenario: GeneratedScenario, user_id: Optional[str] = None, user_name: Optional[str] = None) -> tuple[ConversationSession, AgentResponse]:
        import traceback
        
        logger.info(f"START: Creating new session for scenario {scenario.scenario_id}")
        logger.info(f"User ID: {user_id}, User Name: {user_name}, AI Grading: {scenario.ai_grading_enabled}")
        
        try:
            session = ConversationSession(
                session_id=str(uuid.uuid4()),
                scenario_id=scenario.scenario_id,
                user_id=user_id,
                user_name=user_name,
                start_time=datetime.utcnow(),
                ai_grading_enabled=scenario.ai_grading_enabled
            )
            
            logger.info(f"Created session object with ID: {session.session_id}")
            
            session.session_metadata['analytics'] = {
                'user_word_count': 0,
                'ai_word_count': 0,
                'user_turns': 0
            }
            
            if not scenario.assistant_id:
                raise HTTPException(status_code=500, detail="Scenario does not have an assistant configured")
            
            thread = await self.client.beta.threads.create()
            session.session_metadata['thread_id'] = thread.id
            
            logger.info(f"Created thread {thread.id} for session {session.session_id}")
            
            logger.info(f"Generating opening response for session {session.session_id}")
            
            try:
                opening_response = await self._generate_opening_response(scenario, session, user_name)
                logger.info(f"Opening response generated successfully")
            except Exception as e:
                logger.error(f"Failed to generate opening response: {e}")
                logger.error(traceback.format_exc())
                raise HTTPException(status_code=500, detail=f"Failed to generate opening response: {str(e)}")
            
            session.session_metadata['analytics']['ai_word_count'] += len(opening_response.response_text.split())
            
            logger.info(f"About to save session {session.session_id} to database")
            
            try:
                await save_session_to_db(session)
                logger.info(f"SUCCESSFULLY saved session {session.session_id} to database")
                
            except Exception as e:
                logger.error(f"Exception while saving session {session.session_id}: {e}")
                logger.error(traceback.format_exc())
                raise HTTPException(status_code=500, detail=f"Failed to persist session to database: {str(e)}")
            
            logger.info(f"Returning session {session.session_id} with opening response")
            return session, opening_response
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error starting conversation: {e}")
            logger.error(f"Exception type: {type(e).__name__}")
            logger.error(traceback.format_exc())
            raise HTTPException(status_code=500, detail=f"Failed to start conversation: {str(e)}")
    
    async def _create_assistant_for_scenario(self, scenario: GeneratedScenario) -> str:
        tools = [{"type": "file_search"}]
        tool_resources = {
            "file_search": {
                "vector_store_ids": [scenario.vector_store_id]
            }
        }
        
        assistant = await self.client.beta.assistants.create(
            name=f"Scenario Assistant - {scenario.title}",
            instructions=f"You are {scenario.ai_character.name}, a {scenario.ai_character.role}.",
            model="gpt-4o",
            tools=tools,
            tool_resources=tool_resources
        )
        
        logger.info(f"Created assistant {assistant.id} for scenario {scenario.scenario_id}")
        return assistant.id
    
    async def process_user_input(self, session_id: str, user_input: str, audio_url: str = None) -> AgentResponse:
        try:
            if len(user_input.strip()) == 0:
                raise HTTPException(status_code=400, detail="Message cannot be empty")
            
            if len(user_input) > MAX_MESSAGE_LENGTH:
                raise HTTPException(status_code=400, detail=f"Message exceeds maximum length of {MAX_MESSAGE_LENGTH} characters")
            
            session = await self._get_session_with_cleanup(session_id)
            if not session:
                raise HTTPException(status_code=404, detail="Session not found")
            
            if session.status != "active":
                raise HTTPException(status_code=400, detail=f"Session is {session.status} and cannot accept new messages")
            
            scenario = await load_scenario_from_db(session.scenario_id)
            if not scenario:
                raise HTTPException(status_code=500, detail="Scenario data not found")
            
            session.session_metadata['analytics']['user_word_count'] += len(user_input.split())
            session.session_metadata['analytics']['user_turns'] += 1
            
            ai_response = await self._generate_ai_response_with_assistant(session, scenario, user_input)
            
            session.session_metadata['analytics']['ai_word_count'] += len(ai_response.response_text.split())
            
            await save_session_to_db(session)
            
            logger.info(f"Processed user input for session {session.session_id}")
            
            return ai_response
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error processing user input for session {session_id}: {e}")
            raise
    
    async def _generate_opening_response(self, scenario: GeneratedScenario, session: ConversationSession, user_name: Optional[str] = None) -> AgentResponse:
        base_prompt = self._build_base_prompt(scenario, user_name)
        
        system_prompt = f"""{base_prompt}

Begin the conversation naturally as {scenario.ai_character.name}. Start with something appropriate to your situation and emotional state.
Your response should be plain text, NOT JSON."""
        
        thread_id = session.session_metadata.get('thread_id')
        if not thread_id:
            raise HTTPException(status_code=500, detail="Thread ID not found in session")
        
        if not scenario.assistant_id:
            raise HTTPException(status_code=500, detail="Assistant ID not found for scenario")
        
        await self.client.beta.threads.messages.create(
            thread_id=thread_id,
            role="user",
            content="[START CONVERSATION]"
        )
        
        try:
            run = await self.client.beta.threads.runs.create_and_poll(
                thread_id=thread_id,
                assistant_id=scenario.assistant_id,
                additional_instructions=system_prompt,
                timeout=30
            )
            
            if run.status == 'completed':
                messages = await self.client.beta.threads.messages.list(
                    thread_id=thread_id,
                    limit=1
                )
                
                if messages.data and messages.data[0].role == "assistant":
                    response_text = messages.data[0].content[0].text.value
                    
                    try:
                        json.loads(response_text)
                        logger.warning(f"Assistant response was JSON, but plain text was expected.")
                        return AgentResponse(response_text="Let's begin.")
                    except json.JSONDecodeError:
                        return AgentResponse(response_text=response_text)
            
            error_msg = f"Assistant run failed with status: {run.status}"
            logger.error(error_msg)
            raise HTTPException(status_code=500, detail=error_msg)
                
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Assistant API error: {e}")
            raise HTTPException(status_code=500, detail=f"Assistant API error: {str(e)}")
    
    async def _generate_ai_response_with_assistant(self, session: ConversationSession, scenario: GeneratedScenario, user_input: str) -> AgentResponse:
        thread_id = session.session_metadata.get('thread_id')
        
        if not thread_id:
            raise HTTPException(status_code=500, detail="Thread ID not found in session")
        
        if not scenario.assistant_id:
            raise HTTPException(status_code=500, detail="Assistant not found for scenario with documents")
        
        base_prompt = self._build_base_prompt(scenario, session.user_name)
        
        additional_instructions = f"""{base_prompt}

You have access to reference documents. Use them when relevant to support your responses.
Your response should be plain text, NOT JSON."""
        
        await self.client.beta.threads.messages.create(
            thread_id=thread_id,
            role="user",
            content=user_input
        )
        
        try:
            run = await self.client.beta.threads.runs.create_and_poll(
                thread_id=thread_id,
                assistant_id=scenario.assistant_id,
                additional_instructions=additional_instructions,
                timeout=30
            )
            
            if run.status == 'completed':
                messages = await self.client.beta.threads.messages.list(
                    thread_id=thread_id,
                    limit=1
                )
                
                if messages.data and messages.data[0].role == "assistant":
                    response_text = messages.data[0].content[0].text.value
                    
                    try:
                        json.loads(response_text)
                        logger.warning(f"Assistant response was JSON, but plain text was expected.")
                        return AgentResponse(response_text="I understand.")
                    except json.JSONDecodeError:
                        return AgentResponse(response_text=response_text)
            
            error_msg = f"Assistant run failed with status: {run.status}"
            logger.error(error_msg)
            raise HTTPException(status_code=500, detail=error_msg)
                
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Assistant API error: {e}")
            raise HTTPException(status_code=500, detail=f"Assistant API error: {str(e)}")
    
    async def end_conversation(self, session_id: str) -> ConversationSession:
        session = await load_session_from_db(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session.end_time = datetime.utcnow()
        session.status = "completed"
        
        await save_session_to_db(session)
        
        return session
    
    async def get_thread_messages(self, thread_id: str) -> List[Dict[str, str]]:
        messages_response = await self.client.beta.threads.messages.list(
            thread_id=thread_id,
            order="asc"
        )
        
        formatted_messages = []
        for msg in messages_response.data:
            if msg.role == "user":
                content = msg.content[0].text.value
                if content != "[START CONVERSATION]":
                    formatted_messages.append({
                        "role": "user",
                        "content": content
                    })
            elif msg.role == "assistant":
                content = msg.content[0].text.value
                try:
                    parsed = json.loads(content)
                    formatted_messages.append({
                        "role": "assistant",
                        "content": parsed.get("response_text", content)
                    })
                except:
                    formatted_messages.append({
                        "role": "assistant",
                        "content": content
                    })
        
        return formatted_messages

class ConversationEvaluator:
    def __init__(self, api_key: str = None):
        self.client = AsyncOpenAI(api_key=api_key or OPENAI_API_KEY_DICT['default'])
    
    async def generate_session_summary(self, session: ConversationSession, scenario: GeneratedScenario, agent: ConversationalAgent) -> SessionSummary:
        duration_minutes = 0
        if session.end_time and session.start_time:
            duration_minutes = (session.end_time - session.start_time).total_seconds() / 60
        
        thread_id = session.session_metadata.get('thread_id')
        if not thread_id:
            raise HTTPException(status_code=500, detail="Thread ID not found in session")
        
        messages = await agent.get_thread_messages(thread_id)
        
        transcript = self._generate_transcript_from_messages(messages)
        analytics = self._generate_analytics(session, messages)
        
        if not session.ai_grading_enabled:
            ai_eval = await self._generate_ai_performance_evaluation(session, scenario, transcript)
            
            return SessionSummary(
                session_id=session.session_id,
                total_turns=len(messages) // 2,
                duration_minutes=duration_minutes,
                success_criteria_evaluation=ai_eval if ai_eval else None,
                overall_feedback=ai_eval.overall_success_feedback if ai_eval else "Session completed successfully.",
                analytics=analytics
            )
        
        eval_tasks = [
            self._generate_criteria_evaluation(session, scenario, transcript),
            self._generate_success_evaluation(session, scenario, transcript),
            self._generate_ielts_evaluation(session, scenario, transcript)
        ]
        
        results = await asyncio.gather(*eval_tasks, return_exceptions=True)
        
        criteria_eval = results[0] if not isinstance(results[0], Exception) else None
        success_eval = results[1] if not isinstance(results[1], Exception) else None
        ielts_eval = results[2] if not isinstance(results[2], Exception) else None
        
        overall_score = None
        if criteria_eval and criteria_eval['criteria_scores']:
            overall_score = sum(score.score for score in criteria_eval['criteria_scores']) / len(criteria_eval['criteria_scores'])
        
        audio_eval_scores = None
        audio_eval_feedback = None
        has_audio_eval = False
        
        audio_message_count = len([m for m in messages if m.get('audio_url')])
        logger.info(f"Found {audio_message_count} audio messages in session {session.session_id}")
        
        if audio_message_count > 0:
            try:
                logger.info("Attempting audio evaluation...")
                audio_evaluation = await audio_evaluator.evaluate_session_audio(session, scenario, messages)

                if audio_evaluation.success:
                    audio_eval_scores = audio_evaluation.scores
                    audio_eval_feedback = audio_evaluation.feedback
                    has_audio_eval = True
                    logger.info("Audio evaluation included in session summary")
                else:
                    logger.warning(f"Audio evaluation failed: {audio_evaluation.error}")
            except Exception as e:
                logger.error(f"Error during audio evaluation: {e}")
                import traceback
                logger.error(f"Audio evaluation exception details: {traceback.format_exc()}")
        else:
            logger.info("No audio messages found - skipping audio evaluation")
        
        return SessionSummary(
            session_id=session.session_id,
            total_turns=len(messages) // 2,
            duration_minutes=duration_minutes,
            criteria_scores=criteria_eval['criteria_scores'] if criteria_eval else [],
            success_criteria_evaluation=success_eval if success_eval else None,
            overall_score=overall_score,
            overall_feedback=criteria_eval['overall_feedback'] if criteria_eval else "",
            key_strengths=criteria_eval['key_strengths'] if criteria_eval else [],
            priority_improvements=criteria_eval['priority_improvements'] if criteria_eval else [],
            recommended_next_steps=criteria_eval['recommended_next_steps'] if criteria_eval else [],
            ielts_scores=ielts_eval["scores"] if ielts_eval else None,
            ielts_feedback=ielts_eval["feedback"] if ielts_eval else "",
            audio_evaluation_scores=audio_eval_scores,
            audio_evaluation_feedback=audio_eval_feedback,
            has_audio_evaluation=has_audio_eval,
            analytics=analytics
        )
    
    async def _generate_criteria_evaluation(self, session: ConversationSession, scenario: GeneratedScenario, transcript: str) -> dict:
        criteria_descriptions = []
        for criteria in scenario.evaluation_criteria:
            scoring_guide = "\n".join([
                f"Score {level}: {description}" 
                for level, description in criteria.scoring_criteria.items()
            ])
            criteria_descriptions.append(f"""{criteria.criteria_name}
{criteria.description}
{scoring_guide}""")
        
        all_criteria_text = "\n\n".join(criteria_descriptions)
        
        document_reference = "\n\nReference documents available. Consider policy alignment when evaluating Knowledge and Accuracy."
        
        system_prompt = f"""Evaluate the USER's performance in their role as {scenario.user_role} in this roleplay conversation on these criteria (1-5 scale).

CRITICAL: Only evaluate the USER's responses and actions. DO NOT evaluate the AI character's performance.

{all_criteria_text}

Transcript:
{transcript}{document_reference}

Provide:
- Score (1-5) for each criterion based on the USER's performance only
- Detailed feedback with specific evidence from the USER's messages in the transcript
- Strengths demonstrated by the USER
- Areas where the USER needs improvement
- Actionable suggestions for the USER to improve

Also provide:
- Overall feedback summarizing the USER's performance
- Key strengths (top 3-5 achievements of the USER)
- Priority improvements (top 3-5 areas for the USER to focus on)
- Recommended next steps for the USER's continued development

Respond in JSON format:
{{
    "criteria_scores": [
        {{
            "criteria_name": "",
            "score": 0.0,
            "feedback": "",
            "strengths": [],
            "areas_for_improvement": [],
            "improvement_suggestions": []
        }}
    ],
    "overall_feedback": "",
    "key_strengths": [],
    "priority_improvements": [],
    "recommended_next_steps": []
}}"""
        
        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.1,
            max_tokens=2000,
            response_format={"type": "json_object"}
        )
        
        eval_data = json.loads(response.choices[0].message.content)
        
        return {
            'criteria_scores': [CriteriaScore(**score) for score in eval_data['criteria_scores']],
            'overall_feedback': eval_data['overall_feedback'],
            'key_strengths': eval_data['key_strengths'],
            'priority_improvements': eval_data['priority_improvements'],
            'recommended_next_steps': eval_data['recommended_next_steps']
        }
    
    async def _generate_success_evaluation(self, session: ConversationSession, scenario: GeneratedScenario, transcript: str) -> SuccessCriteriaEvaluation:
        success_criteria_text = "\n".join([f"{i+1}. {sc}" for i, sc in enumerate(scenario.conversation_goal.success_criteria)])
        
        system_prompt = f"""Evaluate how well the USER (in the role of {scenario.user_role}) met these success criteria:

{success_criteria_text}

Transcript:
{transcript}

For each criterion:
- Determine met_status: "fully_met", "partially_met", or "not_met" based on the USER's performance
- Provide specific evidence from the USER's messages in the transcript (quotes or paraphrased actions)
- Give constructive feedback on the USER's performance

Also provide:
- criteria_met_score: Overall score from 1-5 based on how many criteria the USER met and how well
- overall_success_feedback: Summary of the USER's overall success in achieving conversation goals

Respond in JSON format:
{{
    "criteria_met_score": 0.0,
    "criteria_analysis": [
        {{
            "criterion": "",
            "met_status": "",
            "evidence": "",
            "feedback": ""
        }}
    ],
    "overall_success_feedback": ""
}}"""
        
        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.1,
            max_tokens=1500,
            response_format={"type": "json_object"}
        )
        
        eval_data = json.loads(response.choices[0].message.content)
        return SuccessCriteriaEvaluation(**eval_data)
    
    async def _generate_ielts_evaluation(self, session: ConversationSession, scenario: GeneratedScenario, transcript: str) -> dict:
        system_prompt = f"""Evaluate the USER's performance (in the role of {scenario.user_role}) using official IELTS Speaking band descriptors (1-9 scale).

CRITICAL: Only evaluate the USER's messages and language use. DO NOT evaluate the AI character's responses.

Transcript:
{transcript}

Assess each criterion based on official IELTS descriptors FOR THE USER ONLY:

FLUENCY AND COHERENCE:
- Band 9: Speaks fluently with only rare repetition or self-correction. Uses cohesion naturally. Develops topics fully.
- Band 7: Speaks at length without noticeable effort. Shows flexibility. Uses cohesive features appropriately.
- Band 5: Keeps going with simple speech fairly well. Overuses certain connectives. Hesitations common.
- Band 3: Frequent pauses. Simple responses only. Frequent repetition. Limited ability to link ideas.

LEXICAL RESOURCE:
- Band 9: Uses vocabulary with full flexibility and precision. Uses idiomatic language naturally.
- Band 7: Flexible vocabulary to discuss topics at length. Uses less common items with awareness of style.
- Band 5: Manages familiar topics adequately. Attempts paraphrase but not always successfully.
- Band 3: Uses simple vocabulary for simple needs. Inadequate for unfamiliar topics.

GRAMMATICAL RANGE AND ACCURACY:
- Band 9: Full range of structures with full flexibility and accuracy. Rare minor errors.
- Band 7: Range of complex structures. Frequent error-free sentences. Good control.
- Band 5: Basic sentence forms with reasonable accuracy. Limited complex structures with frequent errors.
- Band 3: Attempts basic forms but errors predominate except in memorized expressions.

PRONUNCIATION (estimated from text patterns):
- Band 9: Accent has no effect on intelligibility. Full range of pronunciation features.
- Band 7: Easy to understand throughout. L1 accent has minimal effect.
- Band 5: Intelligible despite limited range. Mispronunciations cause some difficulty.
- Band 3: Frequently unintelligible. Limited phonological control.

Calculate overall band as average of four criteria, rounded to nearest 0.5.
Provide detailed feedback explaining the USER's scores with specific examples from the USER's messages in the transcript.

Respond in JSON format:
{{
    "scores": {{
        "fluency_coherence": 0.0,
        "lexical_resource": 0.0,
        "grammatical_range_accuracy": 0.0,
        "pronunciation": 0.0,
        "overall_band": 0.0
    }},
    "feedback": ""
}}"""
        
        response = await self.client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.1,
            max_tokens=1000,
            response_format={"type": "json_object"}
        )
        
        ielts_data = json.loads(response.choices[0].message.content)
        
        return {
            "scores": IELTSBandScore(**ielts_data["scores"]),
            "feedback": ielts_data["feedback"]
        }
    
    async def _generate_ai_performance_evaluation(self, session: ConversationSession, scenario: GeneratedScenario, transcript: str) -> Optional[SuccessCriteriaEvaluation]:
        success_criteria_text = "\n".join([f"{i+1}. {sc}" for i, sc in enumerate(scenario.conversation_goal.success_criteria)])
        
        system_prompt = f"""Evaluate how well the AI (in the role of {scenario.ai_character.role}) performed in facilitating the user's achievement of these success criteria:

{success_criteria_text}

Transcript:
{transcript}

For each criterion:
- Determine met_status: "fully_met", "partially_met", or "not_met" based on how well the AI facilitated this goal
- Provide specific evidence from the AI's messages in the transcript
- Give feedback on the AI's performance in helping achieve this criterion

Also provide:
- criteria_met_score: Overall score from 1-5 based on AI's effectiveness
- overall_success_feedback: Summary of AI's overall performance in this scenario

Respond in JSON format:
{{
    "criteria_met_score": 0.0,
    "criteria_analysis": [
        {{
            "criterion": "",
            "met_status": "",
            "evidence": "",
            "feedback": ""
        }}
    ],
    "overall_success_feedback": ""
}}"""
        
        try:
            response = await self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "system", "content": system_prompt}],
                temperature=0.1,
                max_tokens=1500,
                response_format={"type": "json_object"}
            )
            
            eval_data = json.loads(response.choices[0].message.content)
            return SuccessCriteriaEvaluation(**eval_data)
        except Exception as e:
            logger.error(f"Error generating AI performance evaluation: {e}")
            return None
    
    def _generate_transcript_from_messages(self, messages: List[Dict[str, str]]) -> str:
        transcript_lines = []
        
        turn_num = 1
        for i, msg in enumerate(messages):
            if msg['role'] == 'user':
                transcript_lines.append(f"Turn {turn_num} - User: {msg['content']}")
            else:
                transcript_lines.append(f"Turn {turn_num} - AI: {msg['content']}")
                transcript_lines.append("")
                turn_num += 1
        
        return "\n".join(transcript_lines)
    
    def _generate_analytics(self, session: ConversationSession, messages: List[Dict[str, str]]) -> ConversationAnalytics:
        user_messages = [m for m in messages if m['role'] == 'user']
        ai_messages = [m for m in messages if m['role'] == 'assistant']
        
        user_word_count = sum(len(m['content'].split()) for m in user_messages)
        ai_word_count = sum(len(m['content'].split()) for m in ai_messages)
        
        return ConversationAnalytics(
            turn_count=len(messages) // 2,
            user_word_count=user_word_count,
            ai_word_count=ai_word_count,
            user_turns=len(user_messages)
        )

class AudioProcessingService:
    def __init__(self):
        try:
            from botocore import UNSIGNED
            from botocore.config import Config as AWSConfig
            self.s3_client = boto3.client('s3', config=AWSConfig(signature_version=UNSIGNED))
        except Exception as e:
            logger.warning(f"S3 client initialization failed: {e}")
            self.s3_client = None
        
        self.openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY_DICT['default'])
    
    async def process_audio(self, audio_data: bytes, session_id: str) -> Tuple[Optional[str], Optional[str]]:
        if len(audio_data) > MAX_AUDIO_SIZE:
            logger.error(f"Audio file too large: {len(audio_data)} bytes")
            return None, None
        
        if len(audio_data) < 1000:
            logger.error(f"Audio file too small: {len(audio_data)} bytes")
            return None, None
        
        try:
            tasks = [self._transcribe_with_meralion(audio_data)]
            
            if self.s3_client:
                tasks.append(self._upload_to_s3(audio_data, session_id))
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            transcript = results[0] if not isinstance(results[0], Exception) else None
            s3_url = results[1] if len(results) > 1 and not isinstance(results[1], Exception) else None
            
            return transcript, s3_url
            
        except Exception as e:
            logger.error(f"Error processing audio: {e}")
            return None, None
    
    async def _transcribe_with_meralion(self, audio_data: bytes) -> Optional[str]:
        temp_file_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_file.write(audio_data)
                temp_file_path = temp_file.name
            
            headers = {}
            if MERALION_CONFIG['api_key']:
                headers['Authorization'] = f"Bearer {MERALION_CONFIG['api_key']}"
            
            async with httpx.AsyncClient(timeout=60.0) as client:
                with open(temp_file_path, 'rb') as audio_file:
                    files = {'file': audio_file.read()}
                    data = {
                        "prompt": "Please transcribe this audio.",
                        "task": "asr",
                        "max_new_tokens": "256"
                    }
                    
                    files_for_upload = {'file': ('audio.wav', files['file'], 'audio/wav')}
                    
                    response = await client.post(
                        MERALION_CONFIG["endpoint_url"],
                        headers=headers,
                        files=files_for_upload,
                        data=data
                    )

                if response.status_code == 200:
                    result = response.json()
                    transcript = result.get("text", "").strip()
                    return transcript
                else:
                    logger.error(f"Transcription API error: {response.status_code}")
                    return None

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return None
        finally:
            if temp_file_path and os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
    
    async def _convert_webm_to_wav(self, webm_data: bytes) -> Optional[bytes]:
        try:
            with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as webm_file:
                webm_file.write(webm_data)
                webm_path = webm_file.name
            
            wav_path = webm_path.replace('.webm', '.wav')
            
            try:
                result = subprocess.run([
                    'ffmpeg', '-y', '-loglevel', 'error',
                    '-i', webm_path,
                    '-acodec', 'pcm_s16le',
                    '-ar', '16000',
                    '-ac', '1',
                    wav_path
                ], capture_output=True, text=True, timeout=30)
                
                if result.returncode == 0 and os.path.exists(wav_path):
                    with open(wav_path, 'rb') as wav_file:
                        wav_data = wav_file.read()
                    
                    logger.info(f"Successfully converted WebM to WAV: {len(wav_data)} bytes")
                    return wav_data
                else:
                    logger.error(f"FFmpeg conversion failed: {result.stderr}")
                    return None
                    
            finally:
                if os.path.exists(webm_path):
                    os.unlink(webm_path)
                if os.path.exists(wav_path):
                    os.unlink(wav_path)
                    
        except FileNotFoundError:
            logger.error("FFmpeg not found. Please install FFmpeg for audio conversion.")
            return None
        except subprocess.TimeoutExpired:
            logger.error("Audio conversion timed out")
            return None
        except Exception as e:
            logger.error(f"Audio conversion error: {e}")
            return None
    
    async def _upload_to_s3(self, audio_data: bytes, session_id: str) -> str:
        bucket_name = COMPANY_S3_CONFIG['bucket_name']
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_id = f"{session_id}_{timestamp}_{uuid.uuid4().hex[:8]}"
        s3_file_name = f"{COMPANY_S3_CONFIG['folder_prefix']}{audio_id}.wav"
        
        temp_file_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_file:
                temp_file.write(audio_data)
                temp_file_path = temp_file.name
            
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: self.s3_client.upload_file(
                    temp_file_path, 
                    bucket_name, 
                    s3_file_name, 
                    ExtraArgs={"ContentType": "audio/wav"}
                )
            )
            
            public_url = f"https://{bucket_name}.s3.amazonaws.com/{s3_file_name}"
            return public_url
            
        finally:
            if temp_file_path and os.path.exists(temp_file_path):
                os.unlink(temp_file_path)

class AudioEvaluationService:
    def __init__(self):
        self.api_url = "https://n47xec5kukaax54bihdh4bc5pq0zgoso.lambda-url.ap-southeast-1.on.aws/ielts-learning/v2/get-score-ielts-part-1"
        logger.info("AudioEvaluationService initialized")
    
    def _normalize_feedback(self, feedback) -> str:
        if feedback is None:
            return "Audio evaluation completed"
        if isinstance(feedback, str):
            return feedback
        if isinstance(feedback, dict):
            return feedback.get("feedback") or json.dumps(feedback, ensure_ascii=False)
        if isinstance(feedback, list):
            parts = []
            for item in feedback:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(item.get("feedback") or str(item))
                else:
                    parts.append(str(item))
            return "\n".join(parts).strip()
        return str(feedback)

    async def evaluate_session_audio(
        self,
        session: ConversationSession,
        scenario: GeneratedScenario,
        messages: List[Dict[str, str]]
    ) -> AudioEvaluationResponse:
        try:
            audio_urls: list[str] = []
            questions: list[str] = []
            
            topics: list[str] = []
            if scenario:
                topics.append(scenario.title)
                if hasattr(scenario, 'conversation_goal') and scenario.conversation_goal:
                    topics.append(scenario.conversation_goal.primary_goal[:100])
                if hasattr(scenario, 'user_role'):
                    topics.append(f"Role: {scenario.user_role}")
            else:
                topics = ["Conversational Practice"]
            
            for i, msg in enumerate(messages):
                if msg.get('role') == 'user' and msg.get('audio_url'):
                    raw_url = msg['audio_url'].strip()
                    if raw_url:
                        if not raw_url.lower().endswith(".wav"):
                            logger.warning(f"Audio URL is not WAV format, skipping: {raw_url}")
                            continue

                        audio_urls.append(raw_url)
                        logger.info(f"Found WAV audio message {len(audio_urls)}: {raw_url}")

                        if i > 0 and messages[i-1].get('role') == 'assistant':
                            questions.append(messages[i-1]['content'])
                        else:
                            questions.append("Continue the conversation")
            
            logger.info(f"Collected {len(audio_urls)} WAV audio files for evaluation")
            
            if not audio_urls:
                logger.warning("No valid WAV audio messages found in session")
                return AudioEvaluationResponse(
                    success=False,
                    error="No valid WAV audio messages found in session"
                )

            if len(questions) != len(audio_urls):
                logger.warning(f"Mismatched counts: {len(questions)} questions vs {len(audio_urls)} audios")

            questions_wrapped = [[q] for q in questions]
            audios_wrapped = [[url] for url in audio_urls]

            eval_request = AudioEvaluationRequest(
                topics=topics,
                questions=questions_wrapped,
                audios=audios_wrapped,
                rubric_table=self._get_default_rubric(),
                question_group_indexes=[]
            )

            logger.info(f"Sending audio evaluation request with {len(audio_urls)} WAV audio files")
            
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    response = await client.post(
                        self.api_url,
                        json=eval_request.dict(),
                        headers={"Content-Type": "application/json"}
                    )
                logger.info(f"Audio evaluation API response status: {response.status_code}")
                
                if response.status_code == 200:
                    result_data = response.json()
                    logger.info("Audio evaluation completed successfully")

                    scores = (
                        result_data.get("scores")
                        or result_data.get("data", {}).get("scores")
                        or {}
                    )
                    raw_feedback = result_data.get("feedback")
                    if raw_feedback is None and "data" in result_data:
                        raw_feedback = result_data["data"].get("feedback")

                    feedback = self._normalize_feedback(raw_feedback)
                    
                    return AudioEvaluationResponse(
                        success=True,
                        scores=scores,
                        feedback=feedback
                    )
                else:
                    error_text = response.text
                    logger.error(f"Audio evaluation API error: {response.status_code} - {error_text}")

                    try:
                        error_data = response.json()
                        error_message = error_data.get("error", error_text)
                    except Exception:
                        error_message = error_text

                    return AudioEvaluationResponse(
                        success=False,
                        error=f"API returned status {response.status_code}: {error_message}"
                    )

            except httpx.TimeoutException:
                logger.error("Audio evaluation API timeout")
                return AudioEvaluationResponse(
                    success=False,
                    error="Audio evaluation API timeout - processing took too long"
                )
            except httpx.RequestError as e:
                logger.error(f"Audio evaluation API request error: {e}")
                return AudioEvaluationResponse(
                    success=False,
                    error=f"Failed to connect to audio evaluation API: {str(e)}"
                )
                    
        except Exception as e:
            logger.error(f"Error in audio evaluation: {e}")
            return AudioEvaluationResponse(
                success=False,
                error=f"Audio evaluation failed: {str(e)}"
            )
    
    def _get_default_rubric(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "Fluency and coherence",
                "max_score": 9,
                "score_type": "fixed",
                "breakdown": [
                    {"id": 1441, "description": "Fluent with only very occasional repetition or self-correction.", "score": 9},
                    {"id": 1442, "description": "Fluent with only very occasional repetition or self-correction. Hesitation may occasionally be used to find words or grammar.", "score": 8},
                    {"id": 1443, "description": "Able to keep going and readily produce long turns without noticeable effort.", "score": 7},
                    {"id": 1444, "description": "Able to keep going and demonstrates a willingness to produce long turns.", "score": 6},
                    {"id": 1445, "description": "Usually able to keep going, but relies on repetition and self-correction.", "score": 5},
                    {"id": 1446, "description": "Unable to keep going without noticeable pauses.", "score": 4},
                    {"id": 1447, "description": "Frequent, sometimes long, pauses occur while candidate searches for words.", "score": 3},
                    {"id": 1448, "description": "Lengthy pauses before nearly every word.", "score": 2},
                    {"id": 1449, "description": "Essentially none. Speech is totally incoherent.", "score": 1},
                    {"id": 1450, "description": "Does not attend", "score": 0}
                ]
            },
            {
                "name": "Lexical resource",
                "max_score": 9,
                "score_type": "fixed",
                "breakdown": [
                    {"id": 1451, "description": "Total flexibility and precise use in all contexts.", "score": 9},
                    {"id": 1452, "description": "Wide resource, readily and flexibly used to discuss all topics.", "score": 8},
                    {"id": 1453, "description": "Resource flexibly used to discuss a variety of topics.", "score": 7},
                    {"id": 1454, "description": "Resource sufficient to discuss topics at length.", "score": 6},
                    {"id": 1455, "description": "Resource sufficient to discuss familiar and unfamiliar topics.", "score": 5},
                    {"id": 1456, "description": "Resource sufficient for familiar topics but only basic meaning.", "score": 4},
                    {"id": 1457, "description": "Resource limited to simple vocabulary.", "score": 3},
                    {"id": 1458, "description": "Very limited resource.", "score": 2},
                    {"id": 1459, "description": "No resource bar a few isolated words.", "score": 1},
                    {"id": 1460, "description": "Does not attend", "score": 0}
                ]
            },
            {
                "name": "Grammatical range and accuracy",
                "max_score": 9,
                "score_type": "fixed",
                "breakdown": [
                    {"id": 1461, "description": "Structures are precise and accurate at all times.", "score": 9},
                    {"id": 1462, "description": "Wide range of structures, flexibly used.", "score": 8},
                    {"id": 1463, "description": "A range of structures flexibly used.", "score": 7},
                    {"id": 1464, "description": "Produces a mix of short and complex sentence forms.", "score": 6},
                    {"id": 1465, "description": "Basic sentence forms are fairly well controlled.", "score": 5},
                    {"id": 1466, "description": "Can produce basic sentence forms.", "score": 4},
                    {"id": 1467, "description": "Basic sentence forms are attempted.", "score": 3},
                    {"id": 1468, "description": "No evidence of basic sentence forms.", "score": 2},
                    {"id": 1469, "description": "No rateable language unless memorised.", "score": 1},
                    {"id": 1470, "description": "Does not attend", "score": 0}
                ]
            },
            {
                "name": "Pronunciation",
                "max_score": 9,
                "score_type": "fixed",
                "breakdown": [
                    {"id": 1471, "description": "Uses a full range of phonological features.", "score": 9},
                    {"id": 1472, "description": "Uses a wide range of phonological features.", "score": 8},
                    {"id": 1473, "description": "Displays all positive features of band 6.", "score": 7},
                    {"id": 1474, "description": "Uses a range of phonological features.", "score": 6},
                    {"id": 1475, "description": "Displays all positive features of band 4.", "score": 5},
                    {"id": 1476, "description": "Uses some acceptable phonological features.", "score": 4},
                    {"id": 1477, "description": "Displays some features of band 2.", "score": 3},
                    {"id": 1478, "description": "Uses few acceptable phonological features.", "score": 2},
                    {"id": 1479, "description": "Can produce occasional individual words.", "score": 1},
                    {"id": 1480, "description": "Does not attend", "score": 0}
                ]
            }
        ]

router = APIRouter(
    prefix="/scenario-based-learning",
    tags=['Scenario Based Learning System API']
)

agent = ConversationalAgent()
generator = ScenarioGenerator()
evaluator = ConversationEvaluator()
audio_service = AudioProcessingService()
vector_store_service = VectorStoreService()
ai_suggestion_service = AISuggestionService()
document_validation_service = DocumentValidationService()
audio_evaluator = AudioEvaluationService()

@router.post("/admin/ai-suggest", response_model=AISuggestResponse)
async def admin_ai_suggest(req: AISuggestRequest):
    try:
        suggestion = await ai_suggestion_service.suggest_scenario_and_criteria(req)
        logger.info(f"Generated AI suggestion for {req.ai_role} - {req.user_role}")
        return suggestion
    except Exception as e:
        logger.error(f"Error generating AI suggestion: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/admin/validate-documents", response_model=ValidateDocumentsResponse)
async def admin_validate_documents(req: ValidateDocumentsRequest):
    try:
        if not req.documents or len(req.documents) == 0:
            raise HTTPException(status_code=400, detail="No documents provided for validation")
        
        if len(req.documents) > 10:
            raise HTTPException(status_code=400, detail="Maximum 10 documents can be validated at once")
        
        scenario_context = {
            "scenario_title": req.scenario_title,
            "ai_role": req.ai_role,
            "user_role": req.user_role,
            "scenario_description": req.scenario_description,
            "success_criteria": req.success_criteria
        }
        
        validation_result = await document_validation_service.validate_documents(
            scenario_context, 
            req.documents
        )
        
        logger.info(f"Validated {len(req.documents)} documents for scenario: {req.scenario_title}")
        
        return validation_result
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error validating documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/admin/create-scenario", response_model=AdminCreateScenarioResponse)
async def admin_create_scenario(
    scenario_title: str = Form(...),
    ai_role: str = Form(...),
    user_role: str = Form(...),
    scenario_description: str = Form(...),
    success_criteria: str = Form(...),
    ai_grading_enabled: str = Form("true"),
    documents: List[UploadFile] = File(...)
):
    try:
        if not scenario_title.strip():
            raise HTTPException(status_code=400, detail="Scenario title is required")
        
        success_criteria_list = json.loads(success_criteria)
        if not success_criteria_list or len(success_criteria_list) == 0:
            raise HTTPException(status_code=400, detail="At least one success criterion is required")
        
        if not documents or len(documents) == 0:
            raise HTTPException(status_code=400, detail="At least one document is required")
        
        for doc_file in documents:
            if not validate_file_extension(doc_file.filename, ALLOWED_DOC_EXTENSIONS):
                raise HTTPException(status_code=400, detail=f"File type not allowed: {doc_file.filename}")
        
        req = AdminCreateScenarioRequest(
            scenario_title=scenario_title.strip(),
            ai_role=ai_role.strip(),
            user_role=user_role.strip(),
            scenario_description=scenario_description.strip(),
            success_criteria=success_criteria_list,
            ai_grading_enabled=ai_grading_enabled.lower() == "true"
        )
        
        scenario = await generator.generate_scenario(req)
        
        vector_store_id = await vector_store_service.create_vector_store(
            scenario.scenario_id,
            scenario.title
        )
        scenario.vector_store_id = vector_store_id
        
        processed_count = 0
        for doc_file in documents:
            try:
                file_content = await doc_file.read()
                
                if len(file_content) > MAX_DOC_SIZE:
                    logger.warning(f"File {doc_file.filename} exceeds size limit, skipping")
                    continue
                
                if len(file_content) < 100:
                    logger.warning(f"File {doc_file.filename} too small, skipping")
                    continue
                
                openai_file_id = await vector_store_service.upload_document(
                    scenario.vector_store_id,
                    file_content,
                    doc_file.filename
                )
                
                doc_metadata = DocumentMetadata(
                    filename=doc_file.filename,
                    file_size=len(file_content),
                    file_type=doc_file.content_type or "unknown",
                    upload_date=datetime.utcnow().isoformat(),
                    openai_file_id=openai_file_id
                )
                scenario.document_metadata.append(doc_metadata)
                
                processed_count += 1
                logger.info(f"Processed and uploaded: {doc_file.filename}")
                
            except Exception as e:
                logger.error(f"Error processing document {doc_file.filename}: {e}")
                continue
        
        if processed_count == 0:
            raise HTTPException(status_code=400, detail="No documents were successfully processed")
        
        scenario.assistant_id = await agent._create_assistant_for_scenario(scenario)
        logger.info(f"Created assistant {scenario.assistant_id} for scenario {scenario.scenario_id}")
        
        await save_scenario_to_db(scenario)
        
        logger.info(f"Admin created scenario {scenario.scenario_id}: {scenario.title}")
        
        return AdminCreateScenarioResponse(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            message=f"Scenario created successfully with {processed_count} document(s)",
            vector_store_id=scenario.vector_store_id
        )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error creating scenario: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.put("/admin/scenario/{scenario_id}", response_model=AdminUpdateScenarioResponse)
async def admin_update_scenario(
    scenario_id: str,
    scenario_title: str = Form(...),
    ai_role: str = Form(...),
    user_role: str = Form(...),
    scenario_description: str = Form(...),
    success_criteria: str = Form(...),
    ai_grading_enabled: str = Form("true"),
    documents: List[UploadFile] = File(None)
):
    try:
        existing_scenario = await load_scenario_from_db(scenario_id)
        if not existing_scenario:
            raise HTTPException(status_code=404, detail="Scenario not found")
        
        has_active, active_count = await has_active_sessions(scenario_id)
        if has_active:
            raise HTTPException(
                status_code=409, 
                detail=f"Cannot update scenario: {active_count} active session(s) currently using this scenario"
            )
        
        if not scenario_title.strip():
            raise HTTPException(status_code=400, detail="Scenario title cannot be empty")
        
        success_criteria_list = json.loads(success_criteria)
        if not success_criteria_list or len(success_criteria_list) == 0:
            raise HTTPException(status_code=400, detail="At least one success criterion is required")
        
        existing_scenario.title = scenario_title.strip()
        existing_scenario.description = scenario_description.strip()
        existing_scenario.user_role = user_role.strip()
        existing_scenario.ai_character.role = ai_role.strip()
        existing_scenario.conversation_goal.success_criteria = success_criteria_list
        existing_scenario.ai_grading_enabled = ai_grading_enabled.lower() == "true"
        existing_scenario.updated_at = datetime.utcnow().isoformat()
        
        if documents and len(documents) > 0:
            for doc_file in documents:
                if not validate_file_extension(doc_file.filename, ALLOWED_DOC_EXTENSIONS):
                    raise HTTPException(status_code=400, detail=f"File type not allowed: {doc_file.filename}")
            
            if existing_scenario.assistant_id:
                try:
                    await agent.client.beta.assistants.delete(existing_scenario.assistant_id)
                    existing_scenario.assistant_id = None
                    logger.info(f"Deleted old assistant for scenario {scenario_id}")
                except Exception as e:
                    logger.warning(f"Could not delete old assistant: {e}")
            
            if existing_scenario.vector_store_id and existing_scenario.document_metadata:
                for doc in existing_scenario.document_metadata:
                    if doc.openai_file_id:
                        try:
                            await vector_store_service.delete_document(existing_scenario.vector_store_id, doc.openai_file_id)
                            logger.info(f"Deleted old document: {doc.filename}")
                        except Exception as e:
                            logger.warning(f"Could not delete document {doc.filename}: {e}")
                
                existing_scenario.document_metadata = []
            
            processed_count = 0
            for doc_file in documents:
                try:
                    file_content = await doc_file.read()
                    
                    if len(file_content) > MAX_DOC_SIZE:
                        logger.warning(f"File {doc_file.filename} exceeds size limit, skipping")
                        continue
                    
                    if len(file_content) < 100:
                        logger.warning(f"File {doc_file.filename} too small, skipping")
                        continue
                    
                    openai_file_id = await vector_store_service.upload_document(
                        existing_scenario.vector_store_id,
                        file_content,
                        doc_file.filename
                    )
                    
                    doc_metadata = DocumentMetadata(
                        filename=doc_file.filename,
                        file_size=len(file_content),
                        file_type=doc_file.content_type or "unknown",
                        upload_date=datetime.utcnow().isoformat(),
                        openai_file_id=openai_file_id
                    )
                    existing_scenario.document_metadata.append(doc_metadata)
                    
                    processed_count += 1
                    logger.info(f"Processed and uploaded: {doc_file.filename}")
                    
                except Exception as e:
                    logger.error(f"Error processing document {doc_file.filename}: {e}")
                    continue
            
            if processed_count > 0:
                existing_scenario.assistant_id = await agent._create_assistant_for_scenario(existing_scenario)
                logger.info(f"Created new assistant for updated scenario {scenario_id}")
        else:
            if existing_scenario.assistant_id:
                try:
                    await agent.client.beta.assistants.delete(existing_scenario.assistant_id)
                    existing_scenario.assistant_id = None
                except Exception as e:
                    logger.warning(f"Could not delete old assistant: {e}")
            
            existing_scenario.assistant_id = await agent._create_assistant_for_scenario(existing_scenario)
            logger.info(f"Recreated assistant for updated scenario {scenario_id}")
        
        await save_scenario_to_db(existing_scenario)
        
        logger.info(f"Admin updated scenario {scenario_id}: {existing_scenario.title}")
        
        return AdminUpdateScenarioResponse(
            scenario_id=existing_scenario.scenario_id,
            title=existing_scenario.title,
            message="Scenario updated successfully",
            updated_at=existing_scenario.updated_at
        )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error updating scenario: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/admin/list-scenarios", response_model=AdminListScenariosResponse)
async def admin_list_scenarios():
    try:
        scenarios = await list_scenarios_from_db()
        return AdminListScenariosResponse(
            scenarios=scenarios,
            total=len(scenarios)
        )
    except Exception as e:
        logger.error(f"Error listing scenarios: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/admin/scenario/{scenario_id}")
async def admin_get_scenario(scenario_id: str):
    try:
        scenario = await load_scenario_from_db(scenario_id)
        if not scenario:
            raise HTTPException(status_code=404, detail="Scenario not found")
        return scenario
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error getting scenario: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.delete("/admin/scenario/{scenario_id}")
async def admin_delete_scenario(scenario_id: str):
    try:
        scenario = await load_scenario_from_db(scenario_id)
        if not scenario:
            raise HTTPException(status_code=404, detail="Scenario not found")
        
        has_active, active_count = await has_active_sessions(scenario_id)
        if has_active:
            raise HTTPException(
                status_code=409, 
                detail=f"Cannot delete scenario: {active_count} active session(s) currently using this scenario"
            )
        
        if scenario.assistant_id:
            try:
                await agent.client.beta.assistants.delete(scenario.assistant_id)
            except Exception as e:
                logger.warning(f"Could not delete assistant: {e}")
        
        if scenario.vector_store_id:
            try:
                await vector_store_service.delete_vector_store(scenario.vector_store_id)
            except Exception as e:
                logger.warning(f"Could not delete vector store: {e}")
        
        await delete_scenario_from_db(scenario_id)
        
        return {
            "message": f"Scenario {scenario_id} deleted successfully",
            "scenario_id": scenario_id
        }
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error deleting scenario: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/user/list-scenarios", response_model=UserListScenariosResponse)
async def user_list_scenarios():
    try:
        scenarios = await list_scenarios_from_db()
        
        user_scenarios = []
        for s in scenarios:
            user_scenarios.append({
                "scenario_id": s["scenario_id"],
                "title": s["title"],
                "description": s["description"]
            })
        
        return UserListScenariosResponse(
            scenarios=user_scenarios,
            total=len(user_scenarios)
        )
    except Exception as e:
        logger.error(f"Error listing scenarios: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/user/start-session", response_model=UserStartSessionResponse)
async def user_start_session(req: UserStartSessionRequest):
    try:
        scenario = await load_scenario_from_db(req.scenario_id)
        if not scenario:
            raise HTTPException(status_code=404, detail="Scenario not found")
        
        session, opening_response = await agent.start_conversation(scenario, req.user_id, req.user_name)

        return UserStartSessionResponse(
            session_id=session.session_id,
            scenario_title=scenario.title,
            ai_message=opening_response.response_text,
            success_criteria=scenario.conversation_goal.success_criteria
        )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error starting session: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/user/session/{session_id}")
async def user_get_session(session_id: str):
    try:
        session = await load_session_from_db(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        scenario = await load_scenario_from_db(session.scenario_id)
        if not scenario:
            raise HTTPException(status_code=404, detail="Scenario not found")
        
        messages = []
        suggested_end = False
        end_reason = None
        
        if session.status == "active":
            thread_id = session.session_metadata.get('thread_id')
            if thread_id:
                messages = await agent.get_thread_messages(thread_id)
                
                if messages:
                    last_ai_msg = next((m for m in reversed(messages) if m['role'] == 'assistant'), None)
                    if last_ai_msg:
                        suggested_end = session.session_metadata.get('suggested_end', False)
                        end_reason = session.session_metadata.get('end_reason')
        
        response_data = {
            "session_id": session.session_id,
            "scenario_id": session.scenario_id,
            "scenario_title": scenario.title,
            "success_criteria": scenario.conversation_goal.success_criteria,
            "status": session.status,
            "messages": messages,
            "suggested_end": suggested_end,
            "end_reason": end_reason
        }
        
        if session.status == "completed":
            if 'summary' in session.session_metadata:
                response_data['summary'] = session.session_metadata['summary']
        
        return response_data
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error getting session: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/user/chat", response_model=UserMessageResponse)
async def user_chat(req: UserMessageRequest):
    try:
        ai_response = await agent.process_user_input(req.session_id, req.user_message, req.audio_url)
        
        session = await load_session_from_db(req.session_id)
        if session:
            session.session_metadata.pop('suggested_end', None)
            session.session_metadata.pop('end_reason', None)
            await save_session_to_db(session)
        
        return UserMessageResponse(
            ai_message=ai_response.response_text,
            session_id=req.session_id
        )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error in chat: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/user/end-session")
async def user_end_session(req: UserEvaluateRequest):
    try:
        session = await agent.end_conversation(req.session_id)
        
        scenario = await load_scenario_from_db(session.scenario_id)
        if not scenario:
            raise HTTPException(status_code=404, detail="Scenario not found")
        
        summary = await evaluator.generate_session_summary(session, scenario, agent)
        
        thread_id = session.session_metadata.get('thread_id')
        if thread_id:
            try:
                await agent.client.beta.threads.delete(thread_id)
                logger.info(f"Deleted thread {thread_id} for session {session.session_id}")
                session.session_metadata.pop('thread_id', None)
            except Exception as e:
                logger.warning(f"Could not delete thread {thread_id}: {e}")
        
        session.session_metadata['has_summary'] = True
        await save_session_to_db(session)
        
        return {
            "ai_message": "Session completed. Here's your evaluation:" if session.ai_grading_enabled else "Session completed successfully.",
            "summary": summary,
            "session_id": session.session_id
        }
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Error ending session: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/user/upload-audio", response_model=AudioUploadResponse)
async def user_upload_audio(
    session_id: str = Form(...),
    audio_file: UploadFile = File(...)
):
    try:
        if not validate_file_extension(audio_file.filename, ALLOWED_AUDIO_EXTENSIONS):
            raise HTTPException(status_code=400, detail="Invalid audio file type")
        
        audio_data = await audio_file.read()
        if len(audio_data) == 0:
            raise HTTPException(status_code=400, detail="Audio file is empty")
        
        transcript, s3_url = await audio_service.process_audio(audio_data, session_id)
        
        if transcript is None:
            return AudioUploadResponse(error="Failed to transcribe audio")
        
        return AudioUploadResponse(
            transcript=transcript,
            audio_url=s3_url
        )
        
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Audio upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process audio: {str(e)}")