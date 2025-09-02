from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import os
import tempfile
import whisper
import re
import uuid
from pathlib import Path
import logging
import subprocess
import shutil
import time
from typing import Tuple, List, Dict, Optional
import nltk
from nltk.tokenize import sent_tokenize
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import aiohttp
import asyncio
from datetime import datetime

# Set up logging
# Set up logging with timestamps
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Download NLTK data (for better sentence tokenization)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Ollama configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")  # or "llama3", "llama3.1:8b"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup event
    logger.info("Starting up application...")
    try:
        # Load Whisper model
        global whisper_model
        whisper_model = whisper.load_model("base", device="cpu")
        logger.info("Whisper model loaded successfully")

        # Check if FFmpeg is available
        if check_ffmpeg_available():
            logger.info("FFmpeg is available")
        else:
            logger.warning("FFmpeg is not available, will use direct Whisper processing")

        # Test Ollama connection
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=500) as response:
                    if response.status == 200:
                        logger.info(f"Ollama connected successfully using model: {OLLAMA_MODEL}")
                    else:
                        logger.warning("Ollama is not available, will use fallback processing")
        except Exception as e:
            logger.warning(f"Ollama not available: {e}. Using fallback processing.")

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise e

    yield

    # Shutdown event
    logger.info("Shutting down application...")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def summarize_with_ollama(transcript: str, max_length: int = 4000) -> Optional[str]:
    logger.info("Starting summarization")
    """Summarize transcript using Ollama LLM"""
    try:
        prompt = f"""Please provide a concise and professional summary of the following meeting transcript. 
        Focus on key decisions, main topics discussed, and important outcomes. 
        Keep the summary clear and structured. Return only the summary without any additional text.

        Transcript:
        {transcript[:max_length]}

        Summary:"""
        logger.info("Making call to ollama")
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    f"{OLLAMA_BASE_URL}/api/generate",
                    json={
                        "model": OLLAMA_MODEL,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.3,
                            "top_p": 0.9,
                            "max_tokens": 500
                        }
                    },
                    timeout=300
            ) as response:
                if response.status == 200:
                    logger.info("Got response from ollamma : 200")
                    result = await response.json()
                    summary = result.get("response", "").strip()
                    # Clean up any extra text that might come from the model
                    if "Summary:" in summary:
                        summary = summary.split("Summary:", 1)[1].strip()
                    return summary
                else:
                    logger.error(f"Ollama API error: {response.status}")
                    return None

    except asyncio.TimeoutError:
        logger.error("Ollama request timed out")
        return None
    except Exception as e:
        logger.error(f"Error calling Ollama: {e}")
        return None


async def extract_actions_with_ollama(transcript: str, max_length: int = 3000) -> Optional[List[Dict]]:
    logger.info("Started extract actions with ollama")
    """Extract action items using Ollama LLM"""
    try:
        prompt = f"""Analyze this meeting transcript and extract specific action items, tasks, and assignments. 
        For each action item, identify:
        1. The specific task or action
        2. Who is responsible (if mentioned)
        3. Deadline or timeframe (if mentioned)
        4. Context or details

        Return ONLY a valid JSON array of objects with keys: action, responsible, deadline, context.
        Do not include any other text or explanations.

        Transcript:
        {transcript[:max_length]}

        JSON response:"""
        logger.info("Making call to ollama")
        async with aiohttp.ClientSession() as session:
            async with session.post(
                    f"{OLLAMA_BASE_URL}/api/generate",
                    json={
                        "model": OLLAMA_MODEL,
                        "prompt": prompt,
                        "stream": False,
                        "options": {
                            "temperature": 0.2,
                            "top_p": 0.8,
                            "max_tokens": 800
                        }
                    },
                    timeout=450
            ) as response:
                if response.status == 200:
                    logger.info("Got 200 response from ollama")
                    result = await response.json()
                    response_text = result.get("response", "").strip()

                    try:
                        # Try to parse JSON response
                        logger.info("Parsing ollama response")
                        json_match = re.search(r'\[\s*{.*}\s*\]', response_text, re.DOTALL)
                        if json_match:
                            actions = json.loads(json_match.group())
                            if isinstance(actions, list):
                                return actions
                        # If no JSON array found, try to parse the whole response
                        actions = json.loads(response_text)
                        if isinstance(actions, list):
                            return actions
                    except json.JSONDecodeError:
                        # If JSON parsing fails, try to extract action items manually
                        logger.warning("Failed to parse JSON from Ollama response")
                        return extract_actions_fallback(response_text)

                    return []
                else:
                    logger.error(f"Ollama API error for actions: {response.status}")
                    return None

    except asyncio.TimeoutError:
        logger.error("Ollama actions request timed out")
        return None
    except Exception as e:
        logger.error(f"Error calling Ollama for actions: {e}")
        return None


def extract_actions_fallback(text: str) -> List[Dict]:
    """Fallback method to extract actions from text response"""
    actions = []
    lines = text.split('\n')

    for line in lines:
        line = line.strip()
        if line and not line.startswith(('{', '[', ']')):
            action_match = re.search(r'(?:action|task|item)[:\s]*(.+?)(?=(?:action|task|item|$))', line, re.IGNORECASE)
            if action_match:
                action_text = action_match.group(1).strip()
                actions.append({
                    "action": action_text,
                    "responsible": "",
                    "deadline": "",
                    "context": ""
                })

    return actions


def check_ffmpeg_available():
    """Check if FFmpeg is available on the system"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, timeout=500)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


def convert_with_ffmpeg(input_path, output_path):
    """Convert audio using FFmpeg"""
    try:
        cmd = [
            'ffmpeg', '-i', input_path,
            '-acodec', 'pcm_s16le',
            '-ar', '16000',
            '-ac', '1',
            '-y',
            output_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            logger.error(f"FFmpeg conversion failed: {result.stderr}")
            return False

        return os.path.exists(output_path) and os.path.getsize(output_path) > 0

    except Exception as e:
        logger.error(f"FFmpeg conversion error: {e}")
        return False


def process_audio_directly(audio_bytes, filename):
    """Process audio directly without conversion - let Whisper handle it"""
    try:
        # Create a temporary file with the original format
        file_extension = Path(filename).suffix.lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
            tmp_file.write(audio_bytes)
            return tmp_file.name

    except Exception as e:
        logger.error(f"Error creating temporary file: {e}")
        raise e


@app.post("/process-meeting/")
async def process_meeting(file: UploadFile = File(...)):
    temp_file_path = None
    try:
        logger.info(f"Received file: {file.filename}")

        # Validate file type
        allowed_extensions = ('.wav', '.mp3', '.m4a', '.mp4', '.mpeg', '.mpga', '.flac', '.ogg', '.webm')
        if not file.filename.lower().endswith(allowed_extensions):
            error_msg = f"Invalid file format. Supported formats: {', '.join(allowed_extensions)}"
            logger.warning(error_msg)
            raise HTTPException(status_code=400, detail=error_msg)

        # Read the file content
        content = await file.read()
        logger.info(f"File size: {len(content)} bytes")

        # Get file extension
        file_extension = Path(file.filename).suffix.lower()

        # For WAV files, use directly
        if file_extension == '.wav':
            temp_dir = tempfile.gettempdir()
            temp_file_path = os.path.join(temp_dir, f"meeting_audio_{uuid.uuid4().hex}.wav")
            with open(temp_file_path, "wb") as f:
                f.write(content)
        else:
            # For other formats, try to convert to WAV if FFmpeg is available
            if check_ffmpeg_available():
                logger.info("Attempting FFmpeg conversion...")

                # Create temporary input file
                with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_input:
                    tmp_input.write(content)
                    input_path = tmp_input.name

                # Create temporary output file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_output:
                    output_path = tmp_output.name

                # Convert using FFmpeg
                if convert_with_ffmpeg(input_path, output_path):
                    temp_file_path = output_path
                    # Clean up input file
                    try:
                        os.unlink(input_path)
                    except:
                        pass
                else:
                    # FFmpeg conversion failed, fall back to direct processing
                    logger.warning("FFmpeg conversion failed, falling back to direct processing")
                    temp_file_path = input_path  # Use the original file
            else:
                # FFmpeg not available, process directly
                logger.info("FFmpeg not available, processing file directly")
                temp_file_path = process_audio_directly(content, file.filename)

        logger.info(f"Using audio file: {temp_file_path}")
        logger.info(f"File exists: {os.path.exists(temp_file_path)}")
        logger.info(f"File size: {os.path.getsize(temp_file_path)} bytes")

        # Process with local Whisper
        logger.info("Starting transcription...")
        result = whisper_model.transcribe(
            temp_file_path,
            fp16=False,  # Force FP32 for CPU compatibility
            verbose=True  # Show progress
        )
        transcript = result["text"]
        logger.info(f"Transcription completed. Length: {len(transcript)} characters")

        # Extract notes and action items
        logger.info("Extracting notes and action items...")
        notes, action_items, detailed_actions = await extract_notes_and_actions(transcript)
        logger.info("Notes and action items extracted successfully")

        return {
            "notes": notes,
            "action_items": action_items,
            "detailed_actions": detailed_actions,
            "transcript": transcript,
            "transcript_length": len(transcript),
            "action_items_count": len(detailed_actions),
            "processing_time": int(time.time()),
            "used_ollama": len(detailed_actions) > 0 or "Ollama" in notes
        }

    except Exception as e:
        logger.error(f"Error processing audio: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

        # Provide helpful error message
        error_detail = f"Error processing audio: {str(e)}"
        raise HTTPException(status_code=500, detail=error_detail)

    finally:
        # Clean up temporary files with retry logic
        if temp_file_path and os.path.exists(temp_file_path):
            max_retries = 3
            for attempt in range(max_retries):
                try:
                    os.unlink(temp_file_path)
                    logger.info(f"Cleaned up temporary file: {temp_file_path}")
                    break
                except Exception as cleanup_error:
                    if attempt == max_retries - 1:
                        logger.error(f"Failed to clean up file {temp_file_path}: {cleanup_error}")
                    else:
                        time.sleep(0.1)  # Wait a bit before retrying


async def extract_notes_and_actions(transcript: str) -> Tuple[str, str, List[Dict]]:
    """Extract meeting notes and action items from transcript with Ollama enhancement"""
    logger.info("Extracting notes and action items from transcript")

    if not transcript or len(transcript.strip()) == 0:
        logger.warning("Empty transcript received")
        return "No content extracted from audio", "No action items found", []

    # Try to get LLM-enhanced summary and actions
    ollama_summary = None
    ollama_actions = None

    try:
        # Run both LLM calls concurrently if transcript is not too long
        if len(transcript) < 5000:  # Only use Ollama for reasonable length transcripts
            ollama_summary, ollama_actions = await asyncio.gather(
                summarize_with_ollama(transcript),
                extract_actions_with_ollama(transcript)
            )
        else:
            logger.info("Transcript too long for Ollama, using fallback")
    except Exception as e:
        logger.warning(f"Ollama processing failed, using fallback: {e}")

    # Use Ollama summary if available, otherwise fallback
    if ollama_summary:
        notes = ollama_summary
        logger.info("Used Ollama for summary")
    else:
        # Fallback to original NLTK-based summary
        try:
            sentences = sent_tokenize(transcript)
            sentences = [s.strip() for s in sentences if len(s.strip()) > 20]

            if len(sentences) > 8:
                summary_sentences = sentences[:2] + sentences[
                                                    len(sentences) // 2 - 1:len(sentences) // 2 + 1] + sentences[-2:]
                notes = ". ".join(summary_sentences) + "."
            elif sentences:
                notes = ". ".join(sentences) + "."
            else:
                notes = "Summary not available. The transcript may contain mostly short phrases."
            logger.info("Used fallback NLTK summary")
        except:
            notes = "Summary not available."

    # Use Ollama actions if available, otherwise fallback to regex
    if ollama_actions:
        detailed_actions = ollama_actions
        action_items_set = set([action.get('action', '') for action in ollama_actions if action.get('action')])
        logger.info(f"Used Ollama for {len(detailed_actions)} action items")
    else:
        # Fallback to regex-based action extraction
        detailed_actions = []
        action_items_set = set()
        action_patterns = [
            r"(?:we|I|you|team|someone|let's|please) (?:need to|should|must|will|have to|going to|shall|would) ([^.!?]*)(?:by|before|until)?\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|next week|tomorrow|today|this week)?",
            r"(?:action item|todo|to do|task|assignment)[\s:]*([^.!?]*)(?:by|before|until)?\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|next week|tomorrow|today|this week)?",
            r"(?:assign(?:ed)? to|responsible for)[\s:]*([^.!?]*)(?:by|before|until)?\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|next week|tomorrow|today|this week)?",
            r"(?:follow up on|discuss|review|complete|prepare|implement|create|build)[\s:]*([^.!?]*)(?:by|before|until)?\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|next week|tomorrow|today|this week)?",
            r"deadline\s*[:]?\s*([^.!?]*)\s*(?:is|for)\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|next week|tomorrow|today|this week)",
            r"due\s*(?:on|by)\s*(\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4}|next week|tomorrow|today|this week)[\s:]*([^.!?]*)"
        ]

        for pattern in action_patterns:
            matches = re.finditer(pattern, transcript, re.IGNORECASE)
            for match in matches:
                action_text = match.group(1).strip() if match.group(1) else ""
                deadline = match.group(2).strip() if match.group(2) and len(match.groups()) > 1 else ""

                if action_text and len(action_text) > 10:
                    cleaned_item = clean_text(action_text)
                    detailed_action = {
                        "action": cleaned_item,
                        "responsible": "",
                        "deadline": deadline,
                        "context": get_context_sentence(transcript, match.start())
                    }
                    detailed_actions.append(detailed_action)
                    action_items_set.add(cleaned_item)
        logger.info(f"Used fallback regex for {len(detailed_actions)} action items")

    # Format action items for display
    if action_items_set:
        formatted_items = "\n".join([f"• {item}" for item in action_items_set])
    else:
        formatted_items = "No specific action items identified in the transcript."

    return notes, formatted_items, detailed_actions


def get_context_sentence(transcript: str, position: int) -> str:
    """Get the full sentence containing the action item for context"""
    # Find sentence boundaries around the position
    start = transcript.rfind('.', 0, position)
    if start == -1:
        start = 0
    else:
        start += 1  # Move past the period

    end = transcript.find('.', position)
    if end == -1:
        end = len(transcript)

    context = transcript[start:end].strip()
    return clean_text(context)


def clean_text(text: str) -> str:
    """Clean and format extracted text"""
    if not text:
        return ""

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Capitalize first letter
    if text and len(text) > 1:
        text = text[0].upper() + text[1:]

    # Ensure it ends with proper punctuation
    if text and not text.endswith(('.', '!', '?')):
        text += '.'

    return text


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting FastAPI server on http://0.0.0.0:8007")
    uvicorn.run(app, host="0.0.0.0", port=8007, log_level="info")