import json
import os
import sys
import datetime
import re
from typing import Optional, List, Any, Union
import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from train import AssistantNet, tokenize, train_model, DATASET_PATH, MODEL_PATH, VOCAB_PATH

app = FastAPI(
    title="Abbos AI Standalone PyTorch Server",
    description="Tashqi API'siz mustaqil o'zbek tilida ishlaydigan PyTorch sun'iy intellekt serveri",
    version="2.0"
)

# CORS sozlamasi (Android ilova va brauzerlar erkin ulanishi uchun)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Xotirada modelni keshlab saqlash
_cached_model = None
_cached_vocab = None
_cached_answers = None
_cached_actions = None

def get_loaded_model(force_reload: bool = False):
    global _cached_model, _cached_vocab, _cached_answers, _cached_actions
    if _cached_model is not None and not force_reload:
        return _cached_model, _cached_vocab, _cached_answers, _cached_actions

    if not os.path.exists(MODEL_PATH) or not os.path.exists(VOCAB_PATH):
        train_model()

    checkpoint = torch.load(MODEL_PATH, weights_only=False)
    model = AssistantNet(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["output_size"])
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    _cached_model = model
    _cached_vocab = checkpoint["vocab"]
    _cached_answers = checkpoint["answers"]
    _cached_actions = checkpoint.get("actions", [])
    return _cached_model, _cached_vocab, _cached_answers, _cached_actions

def execute_action(action_name: str, user_query: str) -> Optional[str]:
    if action_name == "get_time":
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"Hozirgi aniq vaqt: {now}"
    elif action_name == "list_files":
        try:
            files = os.listdir(BASE_DIR)
            return "Server papkasidagi fayllar: " + ", ".join(files)
        except Exception as e:
            return f"Fayllarni o'qishda xatolik: {e}"
    elif action_name == "create_file":
        try:
            filename = os.path.join(BASE_DIR, "abbos_note.txt")
            with open(filename, "a", encoding="utf-8") as f:
                f.write(f"[{datetime.datetime.now()}] {user_query}\n")
            return f"'{filename}' fayliga eslatma yozildi!"
        except Exception as e:
            return f"Fayl yaratishda xatolik: {e}"
    elif action_name == "calculate":
        nums = re.findall(r'\d+', user_query)
        if len(nums) >= 2:
            n1, n2 = int(nums[0]), int(nums[1])
            q_lower = user_query.lower()
            if "qo'sh" in q_lower or "+" in q_lower:
                return f"{n1} + {n2} = {n1 + n2}"
            if "ayir" in q_lower or "-" in q_lower:
                return f"{n1} - {n2} = {n1 - n2}"
            if "ko'paytir" in q_lower or "*" in q_lower:
                return f"{n1} * {n2} = {n1 * n2}"
            if "bo'l" in q_lower or "/" in q_lower:
                if n2 != 0:
                    return f"{n1} / {n2} = {n1 / n2}"
        return "Hisoblash moduli tayyor."
    return None

class ChatRequest(BaseModel):
    message: Optional[str] = ""
    prompt: Optional[str] = None
    messages: Optional[List[dict]] = None

class LearnRequest(BaseModel):
    question: str
    answer: str
    category: Optional[str] = "umumiy"

@app.get("/", response_class=HTMLResponse)
async def get_index():
    html_path = os.path.join(BASE_DIR, "index.html")
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return HTMLResponse("<h1>Abbos AI Standalone PyTorch Server ishlamoqda.</h1>")

@app.get("/health")
@app.get("/v1/status")
async def health_check():
    model, vocab, answers, _ = get_loaded_model()
    return {
        "status": "online",
        "is_connected": True,
        "active_model": "Abbos-PyTorch-Standalone",
        "external_ai_enabled": False,
        "available_models": ["Abbos-PyTorch-Standalone"],
        "vocab_size": len(vocab),
        "answers_count": len(answers),
        "server_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

def process_chat_query(query: str):
    q = query.strip()
    if not q:
        return {
            "answer": "Savolingizni kiriting.",
            "confidence": 0.0,
            "needs_learning": False,
            "action_result": None
        }

    model, vocab, answers, actions = get_loaded_model()
    tokens = tokenize(q)
    vec = [1.0 if w in tokens else 0.0 for w in vocab]
    X = torch.tensor([vec], dtype=torch.float32)

    with torch.no_grad():
        outputs = model(X)
        probs = F.softmax(outputs, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)

    conf_val = confidence.item()
    ans_idx = pred_idx.item()

    if conf_val < 0.60:
        return {
            "answer": f"Kechirasiz, bu savolga aniq javob topolmadim (Ishonch: {conf_val*100:.1f}%). Iltimos, menga to'g'ri javobni o'rgating.",
            "confidence": round(conf_val, 4),
            "needs_learning": True,
            "action_result": None
        }

    reply = answers[ans_idx]
    action = actions[ans_idx] if ans_idx < len(actions) else "none"
    action_res = execute_action(action, q) if action != "none" else None

    final_text = reply
    if action_res:
        final_text = f"{reply}\n{action_res}"

    return {
        "answer": final_text,
        "confidence": round(conf_val, 4),
        "needs_learning": False,
        "action_result": action_res
    }

@app.post("/chat")
@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest):
    # Extract query from message, prompt, or messages list
    query = req.message or req.prompt or ""
    if not query and req.messages:
        # Get last user message
        for m in reversed(req.messages):
            if m.get("role") == "user":
                query = m.get("content", "")
                break
    return process_chat_query(query)

@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    # OpenAI compatibility endpoint
    query = req.message or req.prompt or ""
    if not query and req.messages:
        for m in reversed(req.messages):
            if m.get("role") == "user":
                query = m.get("content", "")
                break
    res = process_chat_query(query)
    ans = res["answer"]
    return {
        "id": f"chatcmpl-{int(datetime.datetime.now().timestamp())}",
        "object": "chat.completion",
        "created": int(datetime.datetime.now().timestamp()),
        "model": "Abbos-PyTorch-Standalone",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": ans
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {"prompt_tokens": len(query.split()), "completion_tokens": len(ans.split()), "total_tokens": len(query.split()) + len(ans.split())}
    }

@app.post("/learn")
@app.post("/api/learn")
async def learn_endpoint(req: LearnRequest):
    q = req.question.strip().lower()
    ans = req.answer.strip()
    cat = (req.category or "umumiy").strip().lower()

    if not q or not ans:
        raise HTTPException(status_code=400, detail="Savol va javob to'ldirilishi shart.")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Dublikat borligini tekshirish
    exists = any(s.get("question", "").lower() == q for s in data.get("samples", []))
    if not exists:
        data["samples"].append({
            "question": q,
            "answer": ans,
            "category": cat,
            "action": "none"
        })
        with open(DATASET_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # Modelni qayta o'qitish va keshni yangilash
    train_model()
    get_loaded_model(force_reload=True)

    return {
        "status": "success",
        "message": f"Yangi bilim muvaffaqiyatli o'rganildi va model qayta o'qitildi! (Jami namunalar: {len(data['samples'])})"
    }

@app.post("/sync-knowledge")
async def sync_knowledge(request: Request):
    """
    Google Drive 'Xotira' papkasidagi abbos_knowledge_export.json yoki bilimlar ro'yxatini
    qabul qilib, dataset.json ga qo'shadi va neyron tarmoqni avtomatik qayta o'qitadi.
    """
    try:
        body = await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Noto'g'ri JSON formati: {e}")

    # Turli formatlarni qo'llab-quvvatlash
    raw_items = []
    if isinstance(body, list):
        raw_items = body
    elif isinstance(body, dict):
        raw_items = body.get("items") or body.get("knowledge") or body.get("documents") or []
        if not raw_items and ("title" in body or "content" in body or "question" in body):
            raw_items = [body]

    if not raw_items:
        return {
            "status": "success",
            "synced_count": 0,
            "message": "Sinxronlash uchun bilimlar topilmadi."
        }

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    existing_questions = {s.get("question", "").strip().lower() for s in data.get("samples", [])}
    new_added = 0

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        q = (item.get("question") or item.get("title") or "").strip().lower()
        ans = (item.get("answer") or item.get("content") or "").strip()
        cat = (item.get("category") or "google_drive").strip().lower()

        if q and ans and q not in existing_questions:
            data["samples"].append({
                "question": q,
                "answer": ans,
                "category": cat,
                "action": "none"
            })
            existing_questions.add(q)
            new_added += 1

    if new_added > 0:
        with open(DATASET_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        # Neyron tarmoqni qayta o'qitish va xotiradagi modelni yangilash
        train_model()
        get_loaded_model(force_reload=True)

        return {
            "status": "success",
            "synced_count": new_added,
            "total_samples": len(data["samples"]),
            "message": f"{new_added} ta yangi bilim Google Drive xotirasidan o'zlashtirildi va model qayta o'qitildi!"
        }
    else:
        return {
            "status": "success",
            "synced_count": 0,
            "total_samples": len(data["samples"]),
            "message": "Barcha yuborilgan bilimlar allaqachon neyron tarmoq xotirasida mavjud."
        }

@app.get("/api/dataset")
async def get_dataset():
    if os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"samples": []}
