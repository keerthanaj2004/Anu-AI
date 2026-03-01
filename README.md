# Video-to-Knowledge AI Assistant - Step 1: Upload & Transcription

This project implements the first step of a Video-to-Knowledge AI assistant: a pipeline to upload videos, extract audio, and transcribe it locally using `faster-whisper`.

## Features
- FastAPI backend with modular service architecture.
- Video upload (`.mp4`) with a **10-minute** duration limit.
- Audio extraction & local transcription using `faster-whisper`.
- Frame extraction at 1 FPS using `ffmpeg`.
- Transcript chunking and embedding using `sentence-transformers`.
- Persistent vector storage via **ChromaDB**.
- **RAG-based Question Answering** via local **Ollama** (Mistral).
- **Streaming Responses**: Real-time token delivery for a fluid chat experience.
- **Modern Web Dashboard** for upload and real-time chat.


## Prerequisites
- Python 3.9+
- `ffmpeg` installed on your system and added to PATH.
- **Ollama** installed locally (for the AI chat).

## Installation

1. **Clone the repository** (or navigate to the project folder).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Setup FFmpeg**: Ensure it's in your PATH.
4. **Setup Ollama**:
   - Download from [ollama.com](https://ollama.com).
   - After installation, run:
     ```bash
     ollama pull mistral
     ```
   - Ensure the Ollama server is running (it usually starts automatically).

## Running Locally

1. **Start the FastAPI server**:
   First, activate the virtual environment:
   ```powershell
   .\venv\Scripts\activate
   ```
   Then run:
   ```bash
   python main.py
   ```

2. **Access the API**:
   - Web UI (Swagger): [http://localhost:8000/docs](http://localhost:8000/docs)
   - Root endpoint: [http://localhost:8000/](http://localhost:8000/)

> [!IMPORTANT]
> Do NOT use `http://0.0.0.0:8000` in your browser. Use `http://localhost:8000` or `http://127.0.0.1:8000`.


## API Endpoints

### 1. Root
- **Method**: `GET /`
- **Description**: Health check.

### 2. Upload Video
- **Method**: `POST /upload-video`
- **Body**: `file` (form-data, .mp4)
- **Description**: Uploads a video, extracts audio, and returns the transcript.
- **Constraints**: Max 10 minutes duration.


## Project Structure
- `main.py`: FastAPI entry point and endpoint definitions.
- `services/video_processor.py`: Handles FFmpeg operations, duration checks, and frame extraction.
- `services/transcriber.py`: Handles Whisper transcription logic.
- `services/embedder.py`: Handles text chunking and embedding generation.
- `services/vector_store.py`: Handles persistent storage and retrieval in ChromaDB.
- `utils/logger_config.py`: Logging configuration.
- `uploads/`: Temporary storage for videos/audio.
- `transcripts/`: Storage for generated JSON transcripts.
- `frames/`: Storage for extracted frames.
- `db/`: Persistent ChromaDB database.
