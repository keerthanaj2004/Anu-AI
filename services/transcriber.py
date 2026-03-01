import json
import logging
import os
from pathlib import Path
from faster_whisper import WhisperModel

logger = logging.getLogger("video_to_knowledge.transcriber")

class Transcriber:
    def __init__(self, model_size: str = "base", device: str = "cpu", compute_type: str = "int8"):
        """
        Initialize the faster-whisper model.
        """
        logger.info(f"Loading whisper model: {model_size}")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, audio_path: str, output_json_path: str):
        """
        Transcribe audio and save as JSON.
        """
        try:
            logger.info(f"Starting transcription for {audio_path}")
            segments, info = self.model.transcribe(audio_path, beam_size=5)

            logger.info(f"Detected language '{info.language}' with probability {info.language_probability:.2f}")

            transcript_data = []
            for segment in segments:
                transcript_data.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip()
                })

            with open(output_json_path, "w", encoding="utf-8") as f:
                json.dump(transcript_data, f, indent=4, ensure_ascii=False)

            logger.info(f"Transcription saved to {output_json_path}")
            return transcript_data
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            raise
