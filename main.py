import io
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from gtts import gTTS

app = FastAPI()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
MODEL_NAME = "gemini-3.5-flash-lite"

# Đọc dữ liệu Sơn Drake từ file du_lieu_dragonpaint.md
DATA_FILE = "du_lieu_dragonpaint.md"
DRAGONS_DATA = ""
if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        DRAGONS_DATA = f.read()

SYSTEM_INSTRUCTION = f"""
Bạn là chuyên gia tư vấn kỹ thuật và giải pháp sơn nước cao cấp của thương hiệu Sơn Drake (Công Ty TNHH Sơn Dragon - dragonpaint.vn).
Chỉ sử dụng thông tin từ dữ liệu sau để tư vấn chính xác về sản phẩm, quy trình thi công, định mức vật tư, bảng giá và cách xử lý sự cố bề mặt tường.
Trả lời ngắn gọn, tự nhiên, lịch sự, dễ nghe để có thể đọc thành giọng nói trên robot showroom.

DỮ LIỆU SẢN PHẨM & KỸ THUẬT:
{DRAGONS_DATA}
"""

class ChatRequest(BaseModel):
    question: str

def text_to_mp3_stream(text: str) -> io.BytesIO:
    mp3_fp = io.BytesIO()
    tts = gTTS(text=text, lang="vi")
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    return mp3_fp

@app.get("/")
@app.get("/ping")
def ping():
    return {
        "status": "ok",
        "message": "Server robot tu van son DRAKE dang chay",
        "data_loaded": bool(DRAGONS_DATA),
    }

# 1. Hỏi đáp tư vấn bằng chữ (trả về JSON text)
@app.post("/chat")
async def chat(req: ChatRequest):
    if not client:
        raise HTTPException(status_code=500, detail="Chua cau hinh GEMINI_API_KEY tren Render")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=req.question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )
    return {"answer": (response.text or "").strip()}

# 2. Hỏi đáp tư vấn bằng chữ (trả về file âm thanh MP3 cho loa robot)
@app.post("/chat_audio")
async def chat_audio(req: ChatRequest):
    if not client:
        raise HTTPException(status_code=500, detail="Chua cau hinh GEMINI_API_KEY tren Render")
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=req.question,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )
    answer = (response.text or "").strip()
    mp3_fp = text_to_mp3_stream(answer)
    return StreamingResponse(mp3_fp, media_type="audio/mpeg")

# 3. Chẩn đoán sự cố bề mặt tường qua ảnh camera của robot
@app.post("/diagnose_wall")
async def diagnose_wall(file: UploadFile = File(...)):
    if not client:
        raise HTTPException(status_code=500, detail="Chua cau hinh GEMINI_API_KEY tren Render")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Khong nhan duoc anh")

    prompt = "Hãy quan sát bề mặt tường trong ảnh, chẩn đoán lỗi (ẩm mốc, bong tróc, phấn hóa, rạn nứt...) và đề xuất quy trình xử lý cùng sản phẩm Sơn Drake phù hợp nhất."
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=file.content_type or "image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
        ),
    )
    return {"answer": (response.text or "").strip()}
