import os
import shutil
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from fastapi.responses import JSONResponse, StreamingResponse

from fastapi.staticfiles import StaticFiles
from pathlib import Path
import logging

from utils.logger_config import setup_logging
from services.video_processor import VideoProcessor
from services.transcriber import Transcriber
from services.embedder import Embedder
from services.vector_store import VectorStore
from services.rag_engine import RAGEngine

# Initialize logger
logger = setup_logging()

app = FastAPI(title="Video-to-Knowledge AI Assistant")

# Configuration
UPLOAD_DIR = Path("uploads")
TRANSCRIPT_DIR = Path("transcripts")
FRAMES_DIR = Path("frames")
MAX_DURATION_SECONDS = 600  # 10 minutes


# Ensure directories exist
UPLOAD_DIR.mkdir(exist_ok=True)
TRANSCRIPT_DIR.mkdir(exist_ok=True)
FRAMES_DIR.mkdir(exist_ok=True)
Path("static").mkdir(exist_ok=True)

# Initialize services
video_processor = VideoProcessor(upload_dir=str(UPLOAD_DIR))
transcriber = Transcriber(model_size="base")
embedder = Embedder()
vector_store = VectorStore(db_path="db")
rag_engine = RAGEngine()

@app.post("/upload-video")
async def upload_video(file: UploadFile = File(...)):
    # Check if file is mp4
    if not file.filename.endswith(".mp4"):
        raise HTTPException(status_code=400, detail="Only .mp4 files are supported.")

    # Create a unique ID for this request
    request_id = str(uuid.uuid4())
    video_path = UPLOAD_DIR / f"{request_id}_{file.filename}"
    audio_path = UPLOAD_DIR / f"{request_id}.wav"
    transcript_path = TRANSCRIPT_DIR / f"{request_id}.json"
    video_frames_dir = FRAMES_DIR / request_id

    try:
        # Save uploaded file
        logger.info(f"Saving uploaded file: {file.filename}")
        with video_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Check duration
        duration = video_processor.get_video_duration(str(video_path))
        logger.info(f"Video duration: {duration} seconds")
        
        if duration > MAX_DURATION_SECONDS:
            os.remove(video_path)
            raise HTTPException(
                status_code=400, 
                detail=f"Video duration exceeds 5 minutes limit. (Duration: {duration:.2f}s)"
            )

        # Extract audio
        video_processor.extract_audio(str(video_path), str(audio_path))

        # Transcribe
        transcript = transcriber.transcribe(str(audio_path), str(transcript_path))

        # Chunk and Embed
        logger.info("Chunking and embedding transcript...")
        chunks = embedder.chunk_transcript(transcript)
        embeddings = embedder.embed([c["text"] for c in chunks])
        
        # Store in Vector DB
        vector_store.add_chunks(request_id, file.filename, chunks, embeddings)


        # Extract frames
        frames = video_processor.extract_frames(str(video_path), video_frames_dir)

        return JSONResponse(content={
            "request_id": request_id,
            "filename": file.filename,
            "duration_seconds": duration,
            "transcript_file": str(transcript_path),
            "transcript": transcript,
            "frames_count": len(frames),
            "frames_directory": str(video_frames_dir)
        })

    except Exception as e:
        logger.error(f"Error processing video: {e}")
        # Cleanup on failure
        if video_path.exists(): os.remove(video_path)
        if audio_path.exists(): os.remove(audio_path)
        
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ask")
async def ask_question(payload: dict = Body(...)):
    question = payload.get("question")
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")
    
    logger.info(f"Processing question (streaming): {question}")
    return StreamingResponse(
        rag_engine.query(
            question=question, 
            collection=vector_store.collection, 
            embedder=embedder
        ),
        media_type="text/plain"
    )


@app.post("/clear-memory")

async def clear_memory():
    logger.info("Request to clear all knowledge base memory")
    success = vector_store.clear_all_memory()
    if success:
        return {"status": "success", "message": "All vectors cleared from database"}
    else:
        raise HTTPException(status_code=500, detail="Failed to clear memory")

# Serve static files for the frontend

app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*50)
    print("Video-to-Knowledge AI Assistant is starting!")
    print("Access the API at: http://localhost:8000")
    print("Interactive Docs: http://localhost:8000/docs")
    print("="*50 + "\n")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

