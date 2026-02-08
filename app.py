import json
import os
import tempfile
import threading
import time
import uuid

from flask import Flask, Response, jsonify, render_template, request, stream_with_context

from polisher import get_available_models, polish_segments
from transcriber import (
    align_speakers,
    convert_to_wav,
    diarize,
    get_audio_duration,
    load_diarization_model,
    load_model,
    merge_consecutive,
    transcribe,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB

ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "ogg", "flac", "mov", "mp4", "webm"}
UPLOAD_DIR = tempfile.mkdtemp(prefix="transcriber_")

# In-memory job store
jobs = {}


def sse_event(event_type, data):
    """Format a Server-Sent Event."""
    return f"event: {event_type}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.route("/")
def index():
    return render_template("index.html", polish_models=get_available_models())


@app.route("/upload", methods=["POST"])
def upload():
    """Accept file upload, return job_id."""
    if "file" not in request.files:
        return jsonify({"error": "Faili ei leitud"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Faili ei valitud"}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Formaat .{ext} ei ole toetatud"}), 400

    job_id = str(uuid.uuid4())
    filepath = os.path.join(UPLOAD_DIR, f"{job_id}.{ext}")
    file.save(filepath)

    polish = request.form.get("polish", "")
    jobs[job_id] = {"status": "uploaded", "filepath": filepath, "polish": polish}
    return jsonify({"job_id": job_id})


@app.route("/transcribe/<job_id>")
def transcribe_stream(job_id):
    """SSE endpoint: convert, transcribe, diarize, align, stream progress."""
    if job_id not in jobs:
        return jsonify({"error": "Tundmatu töö"}), 404

    def generate():
        job = jobs[job_id]
        filepath = job["filepath"]
        wav_path = None

        try:
            # Step 1: Convert to WAV
            yield sse_event("status", {"message": "Teisendamine...", "progress": 5})
            wav_path = convert_to_wav(filepath)

            # Step 2: Get duration
            duration = get_audio_duration(wav_path)
            yield sse_event("status", {
                "message": "Transkribeerimine...",
                "progress": 10,
                "duration": round(duration, 1),
            })

            # Step 3: Transcribe + diarize in parallel threads
            result_holder = {
                "whisper": None,
                "diarization": None,
                "whisper_error": None,
                "diarization_error": None,
                "whisper_done": False,
                "diarization_done": False,
            }

            def do_transcribe():
                try:
                    result_holder["whisper"] = transcribe(wav_path)
                except Exception as e:
                    result_holder["whisper_error"] = str(e)
                finally:
                    result_holder["whisper_done"] = True

            def do_diarize():
                try:
                    result_holder["diarization"] = diarize(wav_path)
                except Exception as e:
                    result_holder["diarization_error"] = str(e)
                finally:
                    result_holder["diarization_done"] = True

            t_whisper = threading.Thread(target=do_transcribe)
            t_diarize = threading.Thread(target=do_diarize)
            t_whisper.start()
            t_diarize.start()

            # Send progress while waiting
            start_time = time.time()
            estimated_seconds = max(duration * 0.4, 15)

            while not (result_holder["whisper_done"] and result_holder["diarization_done"]):
                elapsed = time.time() - start_time

                if result_holder["whisper_done"] and not result_holder["diarization_done"]:
                    message = "Kõnelejate tuvastamine..."
                    progress = min(70 + (elapsed / estimated_seconds) * 25, 92)
                else:
                    message = "Transkribeerimine..."
                    progress = min(10 + (elapsed / estimated_seconds) * 60, 68)

                yield sse_event("status", {
                    "message": message,
                    "progress": round(progress, 1),
                    "elapsed": round(elapsed, 1),
                })
                time.sleep(2)

            t_whisper.join()
            t_diarize.join()

            # Check for critical errors
            if result_holder["whisper_error"]:
                yield sse_event("error", {"message": result_holder["whisper_error"]})
                return

            # Step 4: Align and merge
            yield sse_event("status", {"message": "Joondamine...", "progress": 95})

            whisper_result = result_holder["whisper"]
            chunks = whisper_result.get("chunks", [])
            diarization_segments = result_holder["diarization"] or []

            if result_holder["diarization_error"]:
                print(f"Diariseerimise viga (jätkan ilma): {result_holder['diarization_error']}")

            aligned = align_speakers(chunks, diarization_segments)
            merged = merge_consecutive(aligned)

            # Step 5: Optional LLM polishing
            polish_provider = job.get("polish", "")
            if polish_provider:
                yield sse_event("status", {"message": "Teksti viimistlemine...", "progress": 96})
                try:
                    merged = polish_segments(merged, provider=polish_provider)
                except Exception as e:
                    print(f"Viimistlemise viga (jätkan ilma): {e}")

            yield sse_event("complete", {
                "segments": merged,
                "full_text": whisper_result.get("text", ""),
                "progress": 100,
            })

        except Exception as e:
            yield sse_event("error", {"message": str(e)})

        finally:
            for path in [filepath, wav_path]:
                if path and os.path.exists(path):
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
            jobs.pop(job_id, None)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Load models at startup
print("Mudelite laadimine käivitamisel...")
load_model()
load_diarization_model()
print("Rakendus on valmis! Ava http://localhost:5001")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)
