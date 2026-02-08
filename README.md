# Eesti Keele Transkribeerija

Estonian speech-to-text transcriber with speaker diarization. Upload an audio file, get back a formatted transcript with speaker labels and timestamps.

Uses [TalTechNLP/whisper-large-v3-turbo-et-verbatim](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim) — the best available open-source model for Estonian speech recognition, fine-tuned on 1,400 hours of Estonian audio by Tallinn University of Technology.

## Features

- **Best-in-class Estonian transcription** — TalTech's fine-tuned Whisper model, significantly better than vanilla Whisper
- **Speaker diarization** — automatically detects and labels multiple speakers (Kõneleja 1, Kõneleja 2, ...)
- **Timestamped segments** — each sentence gets a `[MM:SS - MM:SS]` timestamp
- **LLM text polishing** (optional) — use Claude or GPT-4o-mini to fix punctuation, capitalization, and obvious transcription errors
- **Simple web UI** — drag-and-drop upload, progress bar, copy/download results
- **Wide format support** — WAV, MP3, M4A, OGG, FLAC, MOV, MP4, WEBM
- **Runs locally** — all processing happens on your machine, no data sent to external services (unless LLM polishing is enabled)

## Requirements

- Python 3.10+
- ffmpeg (for audio conversion)
- ~6 GB RAM (for both models)
- Apple Silicon Mac (MPS), NVIDIA GPU (CUDA), or CPU

## Setup

### 1. Install ffmpeg

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows
winget install ffmpeg
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment

Copy the example env file and fill in your tokens:

```bash
cp .env.example .env
```

Edit `.env` with your keys:

```bash
# Required for speaker diarization
HF_TOKEN=hf_yourTokenHere

# Optional: enables LLM text polishing with Claude
ANTHROPIC_API_KEY=sk-ant-yourKeyHere

# Optional: enables LLM text polishing with OpenAI
OPENAI_API_KEY=sk-yourKeyHere
```

#### HuggingFace token (required for speaker diarization)

Speaker diarization uses [pyannote.audio](https://github.com/pyannote/pyannote-audio), which requires accepting model terms on HuggingFace:

1. Create a free account at https://huggingface.co/join
2. Accept terms for these three models (click "Agree and access repository" on each):
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
   - https://huggingface.co/pyannote/speaker-diarization-community-1
3. Create a read token at https://huggingface.co/settings/tokens

> Without a HF token, the app still works — it just won't detect separate speakers.

#### LLM API keys (optional — for text polishing)

Text polishing uses an LLM to fix punctuation, capitalization, and obvious word errors in the transcript. This is optional — without API keys, the polishing dropdown won't appear in the UI.

- **Claude (Anthropic):** Get a key at https://console.anthropic.com/settings/keys
- **OpenAI:** Get a key at https://platform.openai.com/api-keys

You can configure one or both. The UI will show a dropdown with all available models:

| Model | Provider | Speed | Cost |
|-------|----------|-------|------|
| Claude Haiku 4.5 | Anthropic | Fast | ~$0.001/page |
| Claude Sonnet 4.5 | Anthropic | Medium | ~$0.01/page |
| GPT-4o mini | OpenAI | Fast | ~$0.001/page |
| GPT-4o | OpenAI | Medium | ~$0.01/page |

### 4. Run

```bash
python app.py
```

First launch downloads models (~2 GB total). After that, models load from cache.

Open **http://localhost:5001** in your browser.

## How it works

1. **Upload** — you drop an audio/video file into the browser
2. **Convert** — ffmpeg converts it to 16kHz mono WAV with a light highpass filter (80Hz) to remove rumble
3. **Transcribe + Diarize** — Whisper transcribes the speech while pyannote detects speakers (runs in parallel)
4. **Align** — speaker labels are matched to transcription segments by temporal overlap
5. **Polish** (optional) — LLM fixes punctuation, capitalization, and obvious errors
6. **Display** — formatted dialogue with colored speaker labels, timestamps, copy and download buttons

## Tech stack

- **Backend:** Python, Flask, Server-Sent Events for progress streaming
- **Frontend:** Vanilla HTML/CSS/JS (no build tools)
- **Transcription:** [TalTechNLP/whisper-large-v3-turbo-et-verbatim](https://huggingface.co/TalTechNLP/whisper-large-v3-turbo-et-verbatim) via HuggingFace Transformers
- **Diarization:** [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
- **Text polishing:** Claude Haiku/Sonnet (Anthropic) or GPT-4o-mini/4o (OpenAI) — user's choice
- **Audio processing:** ffmpeg

## Device support

| Device | Precision | Notes |
|--------|-----------|-------|
| Apple Silicon (MPS) | float32 | MPS does not support float16 for Whisper |
| NVIDIA GPU (CUDA) | float16 | Fastest option |
| CPU | float32 | Works but slower |

## Credits

- [TalTechNLP](https://huggingface.co/TalTechNLP) — Estonian speech recognition models
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) — Speaker diarization
- [OpenAI Whisper](https://github.com/openai/whisper) — Base speech recognition architecture

## License

MIT
