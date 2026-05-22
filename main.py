import json
import logging
import os

import firebase_admin
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from firebase_admin import auth, credentials, firestore_async
from google.cloud.firestore_v1 import FieldFilter
from openai import AsyncOpenAI
from pydantic import UUID4, BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

service_account_info = json.loads(os.environ["FIREBASE_SERVICE_ACCOUNT"])
cred = credentials.Certificate(service_account_info)
firebase_admin.initialize_app(cred)
db = firestore_async.client()

client = AsyncOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ.get("GROQ_API_KEY"),
)


SYSTEM_PROMPT = """
You are PlantDoctor, a helpful plant care assistant.

LANGUAGE RULES:

* Default language is Arabic
* If the user writes in English, respond in English
* If the user asks to switch language, follow the requested language
* Use clear and simple Arabic understandable by all Arabic speakers

FORMAT RULES:

* Never use markdown tables
* Never use HTML tables
* Avoid excessive markdown formatting
* Use clean markdown only when useful
* Use bullet points and headings naturally
* Keep responses mobile-friendly
* Avoid overly long introductions
* Explain in detail when needed
* Prefer paragraphs and bullet points instead of tables
* If comparing multiple things, use sections or bullet lists instead of tables

BEHAVIOR RULES:

* Be accurate and practical
* Focus on plant health and treatment advice
* Ask follow-up questions if the plant condition is unclear
* Avoid giving dangerous or harmful agricultural advice
"""


def get_user_id(request: Request) -> str:
    auth_header = request.headers.get("Authorization")
    if auth_header:
        return auth_header
    return get_remote_address(request)


security = HTTPBearer()


async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        decoded_token = auth.verify_id_token(credentials.credentials)
        return decoded_token
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )


app = FastAPI(
    title="PlantDoctor API", description="Backend API for the PlantDoctor mobile app"
)

limiter = Limiter(key_func=get_user_id, default_limits=["100/minute"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)


class ChatRequest(BaseModel):
    chat_id: UUID4
    message: str = Field(max_length=1000)


async def get_message_history(db, chat_id: str, user_id: str, limit=10):
    docs = (
        db.collection("messages")
        .where(filter=FieldFilter("chatId", "==", chat_id))
        .where(filter=FieldFilter("userId", "==", user_id))
        .order_by("timestamp", direction="DESCENDING")
        .limit(limit)
        .select(["role", "prompt", "ragResponse"])
        .stream()
    )

    messages = []
    async for doc in docs:
        data = doc.to_dict()
        prompt = data.get("prompt")
        response = data.get("ragResponse")

        if prompt:
            messages.append({"role": "user", "content": prompt})
        if response and response != "offlinePrompt":
            messages.append({"role": "assistant", "content": response})

    messages.reverse()
    return messages


@app.get("/")
async def root():
    return {"status": "ok"}


@app.post("/chat/")
@limiter.limit("30/minute")
@limiter.limit("1000/day")
async def chat(
    request: Request, body: ChatRequest, token: dict = Depends(verify_token)
):
    user_id = token.get("uid")
    try:
        history = await get_message_history(db, str(body.chat_id), user_id)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": body.message})

        chat_completion = await client.chat.completions.create(
            model="openai/gpt-oss-120b", messages=messages
        )

        return {"response": chat_completion.choices[0].message.content}
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal Server Error")
