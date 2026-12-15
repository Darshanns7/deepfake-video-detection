# DeepGuard – AI-Powered DeepFake Video Detection System

An AI-powered web application that detects manipulated videos using deep learning, computer vision, and Large Language Model (LLM) integration. DeepGuard uses EfficientNet-B0 to classify videos as REAL or FAKE and Google Gemini to generate human-readable explanations of detection results.

## 🚀 Project Overview

DeepGuard analyzes uploaded videos by extracting video frames, detecting facial regions, and processing them through a trained deep learning model. It calculates REAL and FAKE probabilities and generates a final video-level prediction.

The application also integrates Google Gemini 3.5 Flash Lite to provide dynamic explanations based on the model's prediction statistics.

## ✨ Key Features

- **DeepFake Detection:** Classifies uploaded videos as REAL or FAKE using EfficientNet-B0.
- **Video Frame Extraction:** Extracts 10 evenly spaced frames from each uploaded video using OpenCV.
- **Face Detection:** Uses MTCNN to detect faces and extract facial regions for analysis.
- **Probability Analysis:** Calculates REAL and FAKE prediction probabilities using Softmax.
- **Frame-Level Prediction:** Aggregates predictions across processed frames to generate the final video classification.
- **Fallback Processing:** Uses the complete video frame when a valid face cannot be detected.
- **Gemini LLM Integration:** Generates dynamic, human-readable explanations using Google Gemini 3.5 Flash Lite.
- **Interactive Web Interface:** Allows users to upload videos and view predictions, probabilities, and analysis statistics.

## 🧠 Model Architecture

**EfficientNet-B0**

DeepGuard uses EfficientNet-B0, a convolutional neural network (CNN), for binary classification.

Model workflow:

1. Extract video frames using OpenCV.
2. Convert frames from BGR to RGB.
3. Detect facial regions using MTCNN.
4. Select the largest detected face.
5. Resize images to 224 × 224 pixels.
6. Apply ImageNet normalization.
7. Pass processed images through EfficientNet-B0.
8. Generate REAL and FAKE probabilities using Softmax.
9. Aggregate frame-level FAKE probabilities.
10. Apply a 0.5 threshold to determine the final prediction.

**Classification Labels:**
- FAKE = 0
- REAL = 1

## 📊 Dataset and Model Evaluation

| Metric | Details |
|---|---:|
| Training videos | 1,000 |
| Evaluation videos | 150 |
| REAL evaluation videos | 75 |
| FAKE evaluation videos | 75 |
| Model architecture | EfficientNet-B0 |
| Input image size | 224 × 224 |
| Frames analyzed per video | 10 |
| Classification threshold | 0.5 |
| Video-level test accuracy | 64.67% |

**Note:** The reported accuracy represents the evaluation performed on the 150-video evaluation set. Actual performance may vary on unseen videos and different video qualities.

## 🤖 Gemini LLM Integration

DeepGuard integrates **Google Gemini 3.5 Flash Lite** using the Gemini API.

After the deep learning model generates a prediction, relevant analysis statistics are passed to Gemini, including:

- Final REAL or FAKE prediction.
- REAL probability percentage.
- FAKE probability percentage.
- Number of processed frames.
- Number of detected faces.
- Number of fallback frames.

Gemini generates a natural-language explanation describing the detection results.

**Important:** Gemini does not perform the actual deepfake classification. EfficientNet-B0 handles detection, while Gemini explains the existing prediction and its statistics.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| EfficientNet-B0 | DeepFake classification |
| OpenCV | Video processing and frame extraction |
| MTCNN | Face detection and extraction |
| Flask | Backend development |
| HTML | Webpage structure |
| CSS | User interface styling |
| JavaScript | Frontend functionality |
| Google Gemini API | LLM-powered explanations |

## 📁 Project Structure

```text
DeepGuard/
│
├── app.py
├── gemini_explainer.py
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   │
│   └── js/
│       └── script.js
│
├── model/
│   └── model_weights.pth
│
├── requirements.txt
└── README.md
```

*Note: The model directory and checkpoint filename above are illustrative. Adjust them to match the actual files in your repository.*

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Darshanns7/deepfake-video-detection.git
```

```bash
cd deepfake-video-detection
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API Key

Set your Gemini API key as an environment variable.

**Windows PowerShell:**
```powershell
$env:GEMINI_API_KEY="your_api_key"
```

**Linux / macOS:**
```bash
export GEMINI_API_KEY="your_api_key"
```

Obtain an API key through [Google AI Studio](https://aistudio.google.com/).

### 5. Run the Application

```bash
python app.py
```

Open the local application URL displayed by Flask in your browser.

## 🔍 Application Workflow

```text
        Upload Video
             |
             v
    OpenCV Frame Extraction
             |
             v
      MTCNN Face Detection
             |
             v
     EfficientNet-B0 Model
             |
             v
    REAL / FAKE Probabilities
             |
             v
     Final Video Prediction
             |
             v
       Gemini LLM API
             |
             v
    AI-Powered Explanation
             |
             v
       Display Results
```

## ⚠️ Limitations

- The model is experimental and may produce incorrect predictions.
- Video compression, poor lighting, low resolution, and unfamiliar manipulation techniques can affect detection results.
- Face detection may fail on some frames, requiring fallback processing.
- A REAL prediction does not guarantee that a video is authentic.
- Gemini explanations are based on the statistics provided by the detection system and do not independently verify video authenticity.

## 🔮 Future Improvements

- Improve model performance using larger and more diverse datasets.
- Experiment with advanced deep learning architectures.
- Improve detection of subtle facial manipulations.
- Optimize video processing and inference speed.
- Expand evaluation across different deepfake generation techniques.

## 👨‍💻 Developer

**Darshan N S**

- GitHub: [Darshanns7](https://github.com/Darshanns7)
- Project Repository: [DeepFake Video Detection System](https://github.com/Darshanns7/deepfake-video-detection)

---

⭐ If you find this project interesting, consider giving the repository a star!

**Disclaimer:** DeepGuard is an experimental AI-based deepfake detection system developed for educational and research purposes. Its predictions should not be treated as definitive proof of video authenticity.
