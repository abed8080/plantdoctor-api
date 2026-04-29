import json
import os
from dotenv import load_dotenv
from fastapi import FastAPI, Request, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
import firebase_admin
from firebase_admin import auth, credentials, firestore
from google.cloud.firestore_v1 import FieldFilter
from groq import Groq

load_dotenv()

app = FastAPI()
security = HTTPBearer()

service_account_info = json.loads(os.environ["FIREBASE_SERVICE_ACCOUNT"])
cred = credentials.Certificate(service_account_info)
firebase_admin.initialize_app(cred)
db = firestore.client()
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


class ChatRequest(BaseModel):
    chat_id: str
    message: str


def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    try:
        decoded = auth.verify_id_token(credentials.credentials)
        return decoded
    except auth.ExpiredIdTokenError:
        raise HTTPException(status_code=401, detail="Token expired")
    except auth.InvalidIdTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")


def get_message_history(db, chat_id, limit=10):
    docs = (
        db.collection("messages")
        .where(filter=FieldFilter("chatId", "==", chat_id))
        .order_by("timestamp", direction="ASCENDING")
        .limit(limit)
        .select(["role", "prompt", "ragResponse"])
        .stream()
    )

    messages = []
    for doc in docs:
        data = doc.to_dict()
        prompt = data.get("prompt")
        response = data.get("ragResponse")

        if prompt:
            messages.append({"role": "user", "content": prompt})
        if response and response != "offlinePrompt":
            messages.append({"role": "assistant", "content": response})

    return messages


@app.get("/")
async def root():
    return {"status": "ok"}


@app.post("/chat/")
async def chat(request: ChatRequest, user=Depends(verify_token)):
    try:
        messages = get_message_history(db, request.chat_id)

        messages.append({"role": "user", "content": request.message})

        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile", messages=messages
        )

        return {"response": completion.choices[0].message.content}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
