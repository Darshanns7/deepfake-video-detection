
const videoInput = document.getElementById("videoInput");
const uploadArea = document.getElementById("uploadArea");
const fileInfo = document.getElementById("fileInfo");
const videoPreview = document.getElementById("videoPreview");
const analyzeButton = document.getElementById("analyzeButton");
const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");
const resultSection = document.getElementById("resultSection");

let selectedFile = null;
let previewUrl = null;

const allowedExtensions = ["mp4", "avi", "mov", "mkv"];
const maxFileSize = 100 * 1024 * 1024;

function clearMessages() {
    errorMessage.classList.add("hidden");
    resultSection.classList.add("hidden");
}

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.classList.remove("hidden");
}

function handleFile(file) {
    clearMessages();

    if (!file) return;

    const extension = file.name.split(".").pop().toLowerCase();

    if (!allowedExtensions.includes(extension)) {
        selectedFile = null;
        analyzeButton.disabled = true;
        videoPreview.classList.add("hidden");
        showError("Unsupported file format.");
        return;
    }

    if (file.size > maxFileSize) {
        selectedFile = null;
        analyzeButton.disabled = true;
        videoPreview.classList.add("hidden");
        showError("File size must be 100 MB or less.");
        return;
    }

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    selectedFile = file;
    previewUrl = URL.createObjectURL(file);

    fileInfo.textContent =
        file.name + " (" + (file.size / (1024 * 1024)).toFixed(2) + " MB)";

    fileInfo.classList.remove("hidden");

    videoPreview.src = previewUrl;
    videoPreview.classList.remove("hidden");

    analyzeButton.disabled = false;
}

videoInput.addEventListener("change", function () {
    handleFile(this.files[0]);
});

uploadArea.addEventListener("dragover", function (event) {
    event.preventDefault();
    uploadArea.classList.add("dragging");
});

uploadArea.addEventListener("dragleave", function () {
    uploadArea.classList.remove("dragging");
});

uploadArea.addEventListener("drop", function (event) {
    event.preventDefault();
    uploadArea.classList.remove("dragging");

    const file = event.dataTransfer.files[0];
    handleFile(file);
});

analyzeButton.addEventListener("click", async function () {
    if (!selectedFile) return;

    clearMessages();

    analyzeButton.disabled = true;
    loading.classList.remove("hidden");

    const formData = new FormData();
    formData.append("video", selectedFile);

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Video analysis failed.");
        }

        const predictionElement = document.getElementById("prediction");

        predictionElement.textContent = data.prediction;
        predictionElement.className =
            "prediction " + data.prediction.toLowerCase();

        document.getElementById("fakeProbability").textContent =
            data.fake_probability + "%";

        document.getElementById("realProbability").textContent =
            data.real_probability + "%";

        document.getElementById("framesProcessed").textContent =
            data.frames_processed;

        document.getElementById("facesDetected").textContent =
            data.faces_detected;

        document.getElementById("fallbackFrames").textContent =
            data.fallback_frames;

        document.getElementById("warning").textContent =
            data.warning;

        resultSection.classList.remove("hidden");

    } catch (error) {
        showError(error.message);
    } finally {
        loading.classList.add("hidden");
        analyzeButton.disabled = !selectedFile;
    }
});
