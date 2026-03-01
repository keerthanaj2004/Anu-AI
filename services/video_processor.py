import subprocess
import os
import logging
import shutil
import glob
from pathlib import Path

logger = logging.getLogger("video_to_knowledge.video_processor")

class VideoProcessor:
    def __init__(self, upload_dir: str = "uploads"):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._find_binaries()

    def _find_binaries(self):
        """
        Locate ffmpeg and ffprobe, checking common WinGet locations if not in PATH.
        """
        self.ffmpeg_exe = shutil.which("ffmpeg")
        self.ffprobe_exe = shutil.which("ffprobe")

        if not self.ffmpeg_exe or not self.ffprobe_exe:
            logger.info("ffmpeg/ffprobe not found in PATH, searching WinGet packages...")
            # Common WinGet installation pattern on Windows
            local_appdata = os.environ.get("LOCALAPPDATA", "")
            if local_appdata:
                pattern = os.path.join(local_appdata, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg_*", "**", "bin", "*.exe")
                binaries = glob.glob(pattern, recursive=True)
                
                for b in binaries:
                    if b.endswith("ffmpeg.exe") and not self.ffmpeg_exe:
                        self.ffmpeg_exe = b
                    if b.endswith("ffprobe.exe") and not self.ffprobe_exe:
                        self.ffprobe_exe = b

        if not self.ffmpeg_exe:
            logger.warning("ffmpeg executable not found. Video processing will fail.")
        else:
            logger.info(f"Using ffmpeg at: {self.ffmpeg_exe}")

        if not self.ffprobe_exe:
            logger.warning("ffprobe executable not found. Duration checks will fail.")
        else:
            logger.info(f"Using ffprobe at: {self.ffprobe_exe}")

    def get_video_duration(self, video_path: str) -> float:
        """
        Get video duration using ffprobe.
        """
        if not self.ffprobe_exe:
            raise FileNotFoundError("ffprobe executable not found on system.")

        try:
            cmd = [
                self.ffprobe_exe, "-v", "error", "-show_entries",
                "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
                video_path
            ]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return float(result.stdout.strip())
        except Exception as e:
            logger.error(f"Error getting video duration: {e}")
            raise

    def extract_audio(self, video_path: str, audio_path: str) -> str:
        """
        Extract audio from video using ffmpeg.
        """
        if not self.ffmpeg_exe:
            raise FileNotFoundError("ffmpeg executable not found on system.")

        try:
            logger.info(f"Extracting audio from {video_path} to {audio_path}")
            # PCM WAV is best for whisper
            cmd = [
                self.ffmpeg_exe, "-i", video_path, "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1", "-y", audio_path
            ]
            subprocess.run(cmd, check=True)
            logger.info("Audio extraction successful")
            return audio_path
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg error: {e}")
            raise
        except Exception as e:
            logger.error(f"Error extracting audio: {e}")
            raise

    def extract_frames(self, video_path: str, frames_dir: Path) -> list[str]:
        """
        Extract 1 frame per second from video using ffmpeg.
        """
        if not self.ffmpeg_exe:
            raise FileNotFoundError("ffmpeg executable not found on system.")

        frames_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            logger.info(f"Extracting frames from {video_path} to {frames_dir}")
            # ffmpeg -i input.mp4 -vf "fps=1" path/to/frames/frame_%04d.jpg
            output_pattern = str(frames_dir / "frame_%04d.jpg")
            cmd = [
                self.ffmpeg_exe, "-i", video_path, "-vf", "fps=1",
                "-q:v", "2", "-y", output_pattern
            ]
            subprocess.run(cmd, check=True)
            
            # Get list of extracted frames
            frame_files = sorted([str(f) for f in frames_dir.glob("*.jpg")])
            logger.info(f"Successfully extracted {len(frame_files)} frames")
            return frame_files
        except subprocess.CalledProcessError as e:
            logger.error(f"FFmpeg frame extraction error: {e}")
            raise
        except Exception as e:
            logger.error(f"Error extracting frames: {e}")
            raise
