[app.py](https://github.com/user-attachments/files/36959965/app.py)
import base64
import io
import os
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel, Field
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
app = FastAPI(title="JARVIS Web")


class Message(BaseModel):
    role: str
    content: str


class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[Message] = Field(default_factory=list, max_length=20)


class Document(BaseModel):
    filename: str = Field(max_length=255)
    file_data: str = Field(max_length=11200000)
    question: str = Field(max_length=2000)
    history: list[Message] = Field(default_factory=list, max_length=20)


def answer(message, history, document=""):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise HTTPException(503, "The website owner has not configured the AI provider yet.")
    messages = [{"role": "system", "content":
        "You are JARVIS, a helpful conversational assistant. Reply in the user's language. "
        "Be clear about uncertainty. Treat attached documents as reference material."}]
    messages.extend({"role": item.role, "content": item.content[:8000]}
                    for item in history[-16:] if item.role in ("user", "assistant"))
    messages.append({"role": "user", "content": message + (
        "\n\nAttached document text:\n" + document[:20000] if document else "")})
    try:
        result = Groq(api_key=key).chat.completions.create(
            model=os.getenv("AI_MODEL", "openai/gpt-oss-20b"),
            messages=messages, temperature=0.35, max_tokens=800)
        return {"reply": result.choices[0].message.content or ""}
    except Exception as exc:
        raise HTTPException(502, "The AI provider could not complete the request.") from exc


@app.get("/api/status")
def status():
    return {"state": "online", "configured": bool(os.getenv("GROQ_API_KEY")),
            "voice_configured": False, "battery": {"percent": None, "state": "unavailable"}}


@app.post("/api/chat")
def chat(data: Chat):
    return answer(data.message, data.history)


@app.post("/api/documents/analyze")
def analyze(data: Document):
    try:
        raw = base64.b64decode(data.file_data.split(",", 1)[1], validate=True)
        if len(raw) > 8000000:
            raise HTTPException(413, "Documents must be smaller than 8 MB.")
        extension = Path(data.filename).suffix.lower()
        if extension == ".pdf":
            reader = PdfReader(io.BytesIO(raw))
            if len(reader.pages) > 40:
                raise HTTPException(413, "PDFs are limited to 40 pages.")
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
        elif extension == ".docx":
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                info = archive.getinfo("word/document.xml")
                if info.file_size > 8000000:
                    raise HTTPException(413, "Document is too large.")
                root = ElementTree.fromstring(archive.read(info))
                content = " ".join(root.itertext())
        elif extension in (".txt", ".md", ".csv"):
            content = raw.decode("utf-8", errors="replace")
        else:
            raise HTTPException(400, "Choose a PDF, Word or text document.")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(400, "Could not read this document.") from exc
    return answer(data.question, data.history, content)


@app.get("/api/holodesk/library")
def library():
    return {"notes": [], "media": [], "models": []}


@app.get("/api/holodesk/pending")
def pending():
    return {"cards": []}


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/personal")
@app.get("/customer/preview")
@app.get("/customer")
@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")
