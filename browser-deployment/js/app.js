
const TOTAL_FRAMES = 10;
const IMAGE_SIZE = 224;
const FAKE_INDEX = 0;
const REAL_INDEX = 1;
const PREDICTION_THRESHOLD = 0.5;

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const elements = {
    dropZone: document.getElementById("dropZone"),
    videoInput: document.getElementById("videoInput"),
    previewArea: document.getElementById("previewArea"),
    videoPreview: document.getElementById("videoPreview"),
    fileName: document.getElementById("fileName"),
    removeVideo: document.getElementById("removeVideo"),
    analyzeButton: document.getElementById("analyzeButton"),
    status: document.getElementById("status"),
    progressArea: document.getElementById("progressArea"),
    progressBar: document.getElementById("progressBar"),
    progressText: document.getElementById("progressText"),
    resultCard: document.getElementById("resultCard"),
    prediction: document.getElementById("prediction"),
    fakeProbability: document.getElementById("fakeProbability"),
    realProbability: document.getElementById("realProbability"),
    framesProcessed: document.getElementById("framesProcessed"),
    facesDetected: document.getElementById("facesDetected"),
    fallbackFrames: document.getElementById("fallbackFrames")
};

let selectedFile = null;
let videoURL = null;
let modelSession = null;
let faceDetector = null;
let isAnalyzing = false;

function setStatus(message) {
    elements.status.textContent = message;
}

function setProgress(percent, message) {
    elements.progressArea.classList.remove("hidden");
    elements.progressBar.style.width = `${percent}%`;
    elements.progressText.textContent = message;
}

function resetProgress() {
    elements.progressArea.classList.add("hidden");
    elements.progressBar.style.width = "0%";
    elements.progressText.textContent = "";
}

function validateElements() {
    for (const [name, element] of Object.entries(elements)) {
        if (!element) {
            throw new Error(`Required HTML element missing: ${name}`);
        }
    }
}

function selectVideo(file) {
    if (!file) return;

    if (!file.type.startsWith("video/")) {
        setStatus("Please select a valid video file.");
        return;
    }

    if (file.size > 100 * 1024 * 1024) {
        setStatus("Video size must be 100 MB or less.");
        return;
    }

    selectedFile = file;

    if (videoURL) {
        URL.revokeObjectURL(videoURL);
    }

    videoURL = URL.createObjectURL(file);

    elements.videoPreview.src = videoURL;
    elements.fileName.textContent = file.name;
    elements.previewArea.classList.remove("hidden");
    elements.analyzeButton.disabled = false;
    elements.resultCard.classList.add("hidden");

    resetProgress();
    setStatus("Video ready for analysis.");
}

function removeVideo() {
    selectedFile = null;

    if (videoURL) {
        URL.revokeObjectURL(videoURL);
        videoURL = null;
    }

    elements.videoPreview.removeAttribute("src");
    elements.videoPreview.load();

    elements.videoInput.value = "";
    elements.previewArea.classList.add("hidden");
    elements.resultCard.classList.add("hidden");
    elements.analyzeButton.disabled = true;

    resetProgress();
    setStatus("Select a video to begin.");
}

elements.dropZone.addEventListener("click", () => {
    elements.videoInput.click();
});

elements.videoInput.addEventListener("change", event => {
    selectVideo(event.target.files[0]);
});

elements.removeVideo.addEventListener("click", removeVideo);

elements.dropZone.addEventListener("dragover", event => {
    event.preventDefault();
    elements.dropZone.classList.add("dragover");
});

elements.dropZone.addEventListener("dragleave", () => {
    elements.dropZone.classList.remove("dragover");
});

elements.dropZone.addEventListener("drop", event => {
    event.preventDefault();
    elements.dropZone.classList.remove("dragover");

    const file = event.dataTransfer.files[0];
    selectVideo(file);
});

async function initializeModels() {
    if (modelSession && faceDetector) return;

    setStatus("Loading AI models. This may take a moment...");

    if (typeof ort === "undefined") {
        throw new Error("ONNX Runtime could not be loaded.");
    }

    const ortWasmBase = new URL("./ort-wasm/", import.meta.url);

    ort.env.wasm.wasmPaths = {
        mjs: new URL(
            "ort-wasm-simd-threaded.jsep.mjs",
            ortWasmBase
        ).href,
        wasm: new URL(
            "ort-wasm-simd-threaded.jsep.wasm",
            ortWasmBase
        ).href
    };
    ort.env.wasm.numThreads = 1;

    const visionModule = await import("./vision_bundle.mjs");

    const vision = await visionModule.FilesetResolver.forVisionTasks(
        "./js/mediapipe-wasm"
    );

    faceDetector = await visionModule.FaceDetector.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath: "./models/blaze_face_short_range.tflite",
                delegate: "CPU"
            },
            runningMode: "IMAGE",
            minDetectionConfidence: 0.5
        }
    );

    modelSession = await ort.InferenceSession.create(
        "./models/efficientnet_b0_mtcnn.onnx",
        {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all"
        }
    );

    console.log("Face detector initialized.");
    console.log("ONNX model initialized.");
    console.log("Model input:", modelSession.inputNames);
    console.log("Model output:", modelSession.outputNames);
}

function waitForVideoEvent(video, eventName) {
    return new Promise((resolve, reject) => {
        const timeout = setTimeout(() => {
            cleanup();
            reject(new Error(`Video ${eventName} timed out.`));
        }, 15000);

        function cleanup() {
            clearTimeout(timeout);
            video.removeEventListener(eventName, onSuccess);
            video.removeEventListener("error", onError);
        }

        function onSuccess() {
            cleanup();
            resolve();
        }

        function onError() {
            cleanup();
            reject(new Error("Browser could not decode this video."));
        }

        video.addEventListener(eventName, onSuccess, { once: true });
        video.addEventListener("error", onError, { once: true });
    });
}

async function seekVideo(video, time) {
    if (Math.abs(video.currentTime - time) < 0.001) {
        return;
    }

    const seekPromise = waitForVideoEvent(video, "seeked");
    video.currentTime = time;
    await seekPromise;
}

function getLargestFace(detections) {
    const validFaces = (detections || [])
        .filter(detection => {
            const box = detection.boundingBox;
            const confidence = detection.categories?.[0]?.score ?? 0;

            return box &&
                confidence >= 0.9 &&
                box.width > 0 &&
                box.height > 0;
        });

    if (validFaces.length === 0) return null;

    return validFaces.reduce((largest, current) => {
        const a = largest.boundingBox;
        const b = current.boundingBox;

        return b.width * b.height > a.width * a.height
            ? current
            : largest;
    });
}

function createFrameTensor(imageData) {
    const pixels = imageData.data;
    const planeSize = IMAGE_SIZE * IMAGE_SIZE;

    const tensorData = new Float32Array(3 * planeSize);

    for (let y = 0; y < IMAGE_SIZE; y++) {
        for (let x = 0; x < IMAGE_SIZE; x++) {
            const pixelIndex = (y * IMAGE_SIZE + x) * 4;
            const outputIndex = y * IMAGE_SIZE + x;

            for (let channel = 0; channel < 3; channel++) {
                const pixel = pixels[pixelIndex + channel] / 255;

                tensorData[channel * planeSize + outputIndex] =
                    (pixel - MEAN[channel]) / STD[channel];
            }
        }
    }

    return tensorData;
}

async function extractAndPreprocessFrames(video) {
    const canvas = document.createElement("canvas");
    canvas.width = IMAGE_SIZE;
    canvas.height = IMAGE_SIZE;

    const context = canvas.getContext("2d", {
        willReadFrequently: true
    });

    if (!context) {
        throw new Error("Could not initialize video canvas.");
    }

    const allFrames = [];
    let facesDetected = 0;
    let fallbackFrames = 0;

    const duration = video.duration;

    if (!Number.isFinite(duration) || duration <= 0) {
        throw new Error("Invalid or unsupported video duration.");
    }

    for (let i = 0; i < TOTAL_FRAMES; i++) {
        const targetTime = Math.min(
            duration * i / (TOTAL_FRAMES - 1),
            Math.max(0, duration - 0.05)
        );

        await seekVideo(video, targetTime);

        context.clearRect(0, 0, IMAGE_SIZE, IMAGE_SIZE);

        context.drawImage(
            video,
            0,
            0,
            IMAGE_SIZE,
            IMAGE_SIZE
        );

        const detections = faceDetector.detect(canvas).detections;
        const largestFace = getLargestFace(detections);

        if (largestFace) {
            const box = largestFace.boundingBox;

            const x1 = Math.max(0, Math.floor(box.originX));
            const y1 = Math.max(0, Math.floor(box.originY));
            const x2 = Math.min(
                IMAGE_SIZE,
                Math.ceil(box.originX + box.width)
            );
            const y2 = Math.min(
                IMAGE_SIZE,
                Math.ceil(box.originY + box.height)
            );

            if (x2 > x1 && y2 > y1) {
                const faceCanvas = document.createElement("canvas");
                faceCanvas.width = IMAGE_SIZE;
                faceCanvas.height = IMAGE_SIZE;

                const faceContext = faceCanvas.getContext("2d", {
                    willReadFrequently: true
                });

                faceContext.drawImage(
                    canvas,
                    x1, y1, x2 - x1, y2 - y1,
                    0, 0, IMAGE_SIZE, IMAGE_SIZE
                );

                const faceData = faceContext.getImageData(
                    0, 0, IMAGE_SIZE, IMAGE_SIZE
                );

                allFrames.push(createFrameTensor(faceData));
                facesDetected++;
            } else {
                const fullFrame = context.getImageData(
                    0, 0, IMAGE_SIZE, IMAGE_SIZE
                );

                allFrames.push(createFrameTensor(fullFrame));
                fallbackFrames++;
            }
        } else {
            const fullFrame = context.getImageData(
                0, 0, IMAGE_SIZE, IMAGE_SIZE
            );

            allFrames.push(createFrameTensor(fullFrame));
            fallbackFrames++;
        }

        setProgress(
            15 + Math.round(((i + 1) / TOTAL_FRAMES) * 55),
            `Processing frame ${i + 1} of ${TOTAL_FRAMES}`
        );
    }

    return {
        frames: allFrames,
        facesDetected,
        fallbackFrames
    };
}

function calculateSoftmax(logits, index) {
    const maximum = Math.max(logits[0], logits[1]);

    const expFake = Math.exp(logits[0] - maximum);
    const expReal = Math.exp(logits[1] - maximum);

    return index === FAKE_INDEX
        ? expFake / (expFake + expReal)
        : expReal / (expFake + expReal);
}

async function runInference(frames) {
    const planeSize = IMAGE_SIZE * IMAGE_SIZE;

    const batchData = new Float32Array(
        frames.length * 3 * planeSize
    );

    frames.forEach((frame, index) => {
        batchData.set(frame, index * 3 * planeSize);
    });

    const inputTensor = new ort.Tensor(
        "float32",
        batchData,
        [frames.length, 3, IMAGE_SIZE, IMAGE_SIZE]
    );

    const feeds = {
        [modelSession.inputNames[0]]: inputTensor
    };

    const outputs = await modelSession.run(feeds);
    const logits = outputs[modelSession.outputNames[0]].data;

    let totalFakeProbability = 0;
    const framePredictions = [];

    for (let i = 0; i < frames.length; i++) {
        const offset = i * 2;

        const fakeProbability = calculateSoftmax(
            [logits[offset], logits[offset + 1]],
            FAKE_INDEX
        );

        const realProbability = 1 - fakeProbability;

        totalFakeProbability += fakeProbability;

        framePredictions.push({
            frame: i + 1,
            fakeProbability: Number((fakeProbability * 100).toFixed(2)),
            realProbability: Number((realProbability * 100).toFixed(2)),
            prediction: fakeProbability >= PREDICTION_THRESHOLD
                ? "FAKE"
                : "REAL"
        });
    }

    const averageFakeProbability =
        totalFakeProbability / frames.length;

    const averageRealProbability =
        1 - averageFakeProbability;

    return {
        fakeProbability: averageFakeProbability * 100,
        realProbability: averageRealProbability * 100,
        prediction:
            averageFakeProbability >= PREDICTION_THRESHOLD
                ? "FAKE"
                : "REAL",
        framePredictions
    };
}

function displayResults(result, stats) {
    elements.prediction.textContent = result.prediction;
    elements.prediction.className =
        `prediction ${result.prediction.toLowerCase()}`;

    elements.fakeProbability.textContent =
        `${result.fakeProbability.toFixed(2)}%`;

    elements.realProbability.textContent =
        `${result.realProbability.toFixed(2)}%`;

    elements.framesProcessed.textContent = TOTAL_FRAMES;
    elements.facesDetected.textContent = stats.facesDetected;
    elements.fallbackFrames.textContent = stats.fallbackFrames;

    elements.resultCard.classList.remove("hidden");
    elements.resultCard.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}

async function analyzeVideo() {
    if (!selectedFile || isAnalyzing) return;

    isAnalyzing = true;
    elements.analyzeButton.disabled = true;
    elements.resultCard.classList.add("hidden");

    try {
        resetProgress();
        setProgress(5, "Initializing AI models...");

        await initializeModels();

        const video = elements.videoPreview;

        if (video.readyState < 1) {
            const metadataPromise = waitForVideoEvent(
                video,
                "loadedmetadata"
            );

            video.load();
            await metadataPromise;
        }

        if (!video.videoWidth || !video.videoHeight) {
            throw new Error("Could not read video dimensions.");
        }

        setStatus("Extracting and processing video frames...");

        const stats = await extractAndPreprocessFrames(video);

        setProgress(78, "Running EfficientNet-B0 inference...");
        setStatus("Analyzing the extracted frames...");

        const result = await runInference(stats.frames);

        setProgress(100, "Analysis completed.");
        setStatus("Video analysis completed successfully.");

        displayResults(result, stats);

        console.log("Analysis result:", result);
        console.log("INDIVIDUAL FRAME PREDICTIONS:");
        console.table(result.framePredictions);
        console.log("Processing statistics:", stats);

    } catch (error) {
        console.error("Analysis failed:", error);
        setStatus(`Analysis failed: ${error.message}`);
    } finally {
        isAnalyzing = false;
        elements.analyzeButton.disabled = !selectedFile;
    }
}

elements.analyzeButton.addEventListener("click", analyzeVideo);

try {
    validateElements();
    elements.analyzeButton.disabled = true;
    setStatus("Select a video to begin.");
    console.log("DeepGuard application initialized.");
} catch (error) {
    console.error(error);
    setStatus(error.message);
}
