import os
import base64
import tempfile
from pathlib import Path
from anthropic import Anthropic

def process_uploaded_files(files, openai_key=None):
    """
    Process uploaded files and return a list of content blocks for Claude.
    Each block is a dict: {"type": "text", "text": ...} or {"type": "image", "source": {...}}
    For audio, transcribe using OpenAI Whisper if key is available.
    """
    contents = []
    
    for file_path in files:
        path = Path(file_path.name) if hasattr(file_path, 'name') else Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix in ['.txt', '.md']:
            try:
                with open(path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                if text.strip():
                    contents.append({"type": "text", "text": f"[From file: {path.name}]\n{text}"})
            except Exception as e:
                contents.append({"type": "text", "text": f"[Error reading {path.name}: {str(e)}]"})
        
        elif suffix in ['.png', '.jpg', '.jpeg', '.gif', '.webp']:
            try:
                with open(path, 'rb') as f:
                    image_data = base64.b64encode(f.read()).decode('utf-8')
                media_type = f"image/{suffix[1:]}" if suffix != '.jpg' else "image/jpeg"
                contents.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": media_type,
                        "data": image_data
                    }
                })
            except Exception as e:
                contents.append({"type": "text", "text": f"[Error reading image {path.name}: {str(e)}]"})
        
        elif suffix in ['.mp3', '.wav', '.m4a']:
            if not openai_key:
                contents.append({"type": "text", "text": f"[Audio file {path.name} skipped: OPENAI_API_KEY not set for transcription]"})
                continue
            try:
                # Transcribe using OpenAI Whisper
                from openai import OpenAI
                client = OpenAI(api_key=openai_key)
                with open(path, 'rb') as f:
                    transcript = client.audio.transcriptions.create(
                        model="whisper-1",
                        file=f
                    )
                text = transcript.text
                if text.strip():
                    contents.append({"type": "text", "text": f"[Transcribed from audio: {path.name}]\n{text}"})
            except Exception as e:
                contents.append({"type": "text", "text": f"[Error transcribing {path.name}: {str(e)}]"})
        
        else:
            contents.append({"type": "text", "text": f"[Unsupported file type: {path.name}]"})
    
    return contents


def call_claude(contents, system_prompt, temperature, api_key):
    """Call Claude API with the processed contents and return the study guide."""
    client = Anthropic(api_key=api_key)
    
    # Build the user message with all content blocks
    user_message = []
    for block in contents:
        if block["type"] == "text":
            user_message.append({"type": "text", "text": block["text"]})
        elif block["type"] == "image":
            user_message.append({
                "type": "image",
                "source": block["source"]
            })
    
    # Add final instruction
    user_message.append({
        "type": "text",
        "text": "\n\nPlease create a structured study guide from the above material. Include key concepts, practice questions, and a glossary. Format in Markdown."
    })
    
    try:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",  # or claude-3-5-sonnet-20241022
            max_tokens=4096,
            temperature=temperature,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_message}
            ]
        )
        return response.content[0].text
    except Exception as e:
        raise RuntimeError(f"Claude API error: {str(e)}")
