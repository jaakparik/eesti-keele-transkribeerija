import os
import subprocess
import tempfile

import torch
from dotenv import load_dotenv
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

load_dotenv()

MODEL_ID = "TalTechNLP/whisper-large-v3-turbo-et-verbatim"

_pipe = None
_diarization_pipe = None


def get_device_and_dtype():
    """Detect best available compute device."""
    if torch.cuda.is_available():
        return "cuda:0", torch.float16
    elif torch.backends.mps.is_available():
        return "mps", torch.float32  # MPS does not support float16 reliably
    else:
        return "cpu", torch.float32


def load_model():
    """Load Whisper model once at startup."""
    global _pipe
    if _pipe is not None:
        return _pipe

    device, torch_dtype = get_device_and_dtype()
    print(f"Mudeli laadimine seadmele {device} (dtype={torch_dtype})...")

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_ID,
        dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(MODEL_ID)

    _pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        dtype=torch_dtype,
        device=device,
        chunk_length_s=30,
        ignore_warning=True,
    )

    print("Whisper mudel laetud!")
    return _pipe


def load_diarization_model():
    """Load pyannote speaker diarization model once at startup."""
    global _diarization_pipe
    if _diarization_pipe is not None:
        return _diarization_pipe

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        print("HF_TOKEN puudub .env failist — kõnelejate tuvastamine pole saadaval")
        return None

    print("Kõnelejate tuvastamise mudeli laadimine...")
    from pyannote.audio import Pipeline as PyannotePipeline

    _diarization_pipe = PyannotePipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=hf_token,
    )

    device, _ = get_device_and_dtype()
    if device != "cpu":
        _diarization_pipe.to(torch.device(device))

    print("Kõnelejate tuvastamise mudel laetud!")
    return _diarization_pipe


def get_audio_duration(file_path):
    """Get audio duration in seconds using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "csv=p=0",
            file_path,
        ],
        capture_output=True,
        text=True,
    )
    try:
        return float(result.stdout.strip())
    except ValueError:
        return 60.0


def convert_to_wav(input_path):
    """Convert any audio/video file to 16kHz mono WAV with light noise filter."""
    fd, output_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_path,
            "-af", "highpass=f=80",
            "-ar", "16000", "-ac", "1", "-f", "wav",
            output_path,
        ],
        check=True,
        capture_output=True,
    )
    return output_path


def transcribe(file_path):
    """Transcribe an audio file. Returns dict with text and timestamped chunks."""
    pipe = load_model()
    result = pipe(
        file_path,
        generate_kwargs={"task": "transcribe", "language": "et"},
        return_timestamps=True,
    )
    return result


def diarize(wav_path):
    """Run speaker diarization. Returns list of (start, end, speaker) tuples."""
    pipe = load_diarization_model()
    if pipe is None:
        return []

    diarization = pipe(wav_path)
    segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append((turn.start, turn.end, speaker))
    return segments


def align_speakers(whisper_chunks, diarization_segments):
    """Assign a speaker label to each Whisper chunk by maximum temporal overlap."""
    if not diarization_segments:
        return [
            {
                "speaker": "Kõneleja 1",
                "start": chunk["timestamp"][0] or 0.0,
                "end": chunk["timestamp"][1] or 0.0,
                "text": chunk["text"].strip(),
            }
            for chunk in whisper_chunks
            if chunk["text"].strip()
        ]

    result = []
    for chunk in whisper_chunks:
        text = chunk["text"].strip()
        if not text:
            continue

        chunk_start = chunk["timestamp"][0] or 0.0
        chunk_end = chunk["timestamp"][1] or 0.0

        best_speaker = "UNKNOWN"
        best_overlap = 0.0
        for seg_start, seg_end, speaker in diarization_segments:
            overlap = max(0, min(chunk_end, seg_end) - max(chunk_start, seg_start))
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker

        result.append({
            "speaker": best_speaker,
            "start": chunk_start,
            "end": chunk_end,
            "text": text,
        })

    return _rename_speakers(result)


def _rename_speakers(segments):
    """Rename SPEAKER_00 etc. to Kõneleja 1, Kõneleja 2, ..."""
    speaker_map = {}
    counter = 1
    for seg in segments:
        if seg["speaker"] not in speaker_map:
            speaker_map[seg["speaker"]] = f"Kõneleja {counter}"
            counter += 1
        seg["speaker"] = speaker_map[seg["speaker"]]
    return segments


def merge_consecutive(segments):
    """Merge adjacent segments from the same speaker into one block."""
    if not segments:
        return []

    merged = [segments[0].copy()]
    for seg in segments[1:]:
        if seg["speaker"] == merged[-1]["speaker"]:
            merged[-1]["end"] = seg["end"]
            merged[-1]["text"] += " " + seg["text"]
        else:
            merged.append(seg.copy())
    return merged
