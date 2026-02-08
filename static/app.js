const sections = {
    upload: document.getElementById("upload-section"),
    progress: document.getElementById("progress-section"),
    result: document.getElementById("result-section"),
    error: document.getElementById("error-section"),
};

// Store result data for copy/download
let resultData = null;

function showSection(name) {
    Object.entries(sections).forEach(([key, el]) => {
        el.hidden = key !== name;
    });
}

// --- File selection ---

const fileInput = document.getElementById("file-input");
const dropZone = document.getElementById("drop-zone");
const transcribeBtn = document.getElementById("transcribe-btn");
const fileInfo = document.getElementById("file-info");
let selectedFile = null;

dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
    dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length > 0) {
        selectFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) {
        selectFile(fileInput.files[0]);
    }
});

function selectFile(file) {
    selectedFile = file;
    document.getElementById("file-name").textContent = file.name;
    document.getElementById("file-size").textContent = formatSize(file.size);
    fileInfo.hidden = false;
    transcribeBtn.disabled = false;
}

// --- Upload and transcribe ---

transcribeBtn.addEventListener("click", async () => {
    if (!selectedFile) return;

    showSection("progress");
    document.getElementById("progress-fill").style.width = "2%";
    document.getElementById("progress-text").textContent = "Faili laadimine...";
    document.getElementById("elapsed-time").textContent = "";

    const formData = new FormData();
    formData.append("file", selectedFile);
    const polishSelect = document.getElementById("polish-select");
    if (polishSelect && polishSelect.value) {
        formData.append("polish", polishSelect.value);
    }

    let resp;
    try {
        resp = await fetch("/upload", { method: "POST", body: formData });
    } catch {
        showError("Serveri ühendus ebaõnnestus");
        return;
    }

    const data = await resp.json();
    if (data.error) {
        showError(data.error);
        return;
    }

    // Open SSE stream
    const evtSource = new EventSource("/transcribe/" + data.job_id);

    evtSource.addEventListener("status", (e) => {
        const d = JSON.parse(e.data);
        document.getElementById("progress-fill").style.width = d.progress + "%";
        document.getElementById("progress-text").textContent = d.message;
        if (d.elapsed != null) {
            document.getElementById("elapsed-time").textContent =
                "Kulunud aeg: " + formatTime(d.elapsed);
        }
    });

    evtSource.addEventListener("complete", (e) => {
        evtSource.close();
        const d = JSON.parse(e.data);
        resultData = d;
        renderSegments(d.segments);
        showSection("result");
    });

    evtSource.addEventListener("error", (e) => {
        evtSource.close();
        try {
            const d = JSON.parse(e.data);
            showError(d.message);
        } catch {
            showError("Ühendus katkes");
        }
    });
});

// --- Render speaker segments ---

const SPEAKER_COLORS = ["#0072CE", "#E85D04", "#2D6A4F", "#7B2D8E", "#C9184A", "#0A9396"];

function renderSegments(segments) {
    const container = document.getElementById("result-segments");
    container.innerHTML = "";

    if (!segments || segments.length === 0) {
        container.textContent = "Transkriptsiooni ei leitud.";
        return;
    }

    // Build speaker → color map (in order of appearance)
    const speakerColors = {};
    let colorIdx = 0;
    segments.forEach((seg) => {
        if (!(seg.speaker in speakerColors)) {
            speakerColors[seg.speaker] = SPEAKER_COLORS[colorIdx % SPEAKER_COLORS.length];
            colorIdx++;
        }
    });

    segments.forEach((seg) => {
        const block = document.createElement("div");
        block.className = "segment-block";
        block.style.borderLeftColor = speakerColors[seg.speaker];

        const header = document.createElement("div");
        header.className = "segment-header";

        const speaker = document.createElement("span");
        speaker.className = "segment-speaker";
        speaker.textContent = seg.speaker;
        speaker.style.color = speakerColors[seg.speaker];

        const time = document.createElement("span");
        time.className = "segment-time";
        time.textContent = formatTimestamp(seg.start) + " \u2013 " + formatTimestamp(seg.end);

        header.appendChild(speaker);
        header.appendChild(time);

        const text = document.createElement("p");
        text.className = "segment-text";
        text.textContent = seg.text;

        block.appendChild(header);
        block.appendChild(text);
        container.appendChild(block);
    });
}

// --- Result actions ---

document.getElementById("copy-btn").addEventListener("click", () => {
    const text = buildPlainText();
    navigator.clipboard.writeText(text).then(() => {
        const btn = document.getElementById("copy-btn");
        btn.textContent = "Kopeeritud!";
        setTimeout(() => { btn.textContent = "Kopeeri tekst"; }, 2000);
    });
});

document.getElementById("download-btn").addEventListener("click", () => {
    const text = buildPlainText();
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = selectedFile
        ? selectedFile.name.replace(/\.[^.]+$/, "") + "_transkriptsioon.txt"
        : "transkriptsioon.txt";
    a.click();
    URL.revokeObjectURL(a.href);
});

document.getElementById("new-btn").addEventListener("click", reset);
document.getElementById("retry-btn").addEventListener("click", reset);

function reset() {
    selectedFile = null;
    resultData = null;
    fileInput.value = "";
    fileInfo.hidden = true;
    transcribeBtn.disabled = true;
    document.getElementById("result-segments").innerHTML = "";
    showSection("upload");
}

// --- Build plain text from segments ---

function buildPlainText() {
    if (!resultData || !resultData.segments) return "";
    return resultData.segments.map((seg) =>
        "[" + formatTimestamp(seg.start) + " - " + formatTimestamp(seg.end) + "] " +
        seg.speaker + "\n" + seg.text
    ).join("\n\n");
}

// --- Error handling ---

function showError(message) {
    document.getElementById("error-text").textContent = message;
    showSection("error");
}

// --- Helpers ---

function formatSize(bytes) {
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    if (bytes < 1024 * 1024 * 1024) return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    return (bytes / (1024 * 1024 * 1024)).toFixed(1) + " GB";
}

function formatTime(seconds) {
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    if (m === 0) return s + "s";
    return m + "m " + s + "s";
}

function formatTimestamp(seconds) {
    if (seconds == null) return "00:00";
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}
