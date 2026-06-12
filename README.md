# 🧠 AI-Powered Employee Burnout Detection System

[![Python Version](https://img.shields.io/badge/Python-3.8+-blue.svg?style=for-the-badge&logo=python)](https://www.python.org/)
[![Flask Version](https://img.shields.io/badge/Flask-2.x-green.svg?style=for-the-badge&logo=flask)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg?style=for-the-badge&logo=tensorflow)](https://www.tensorflow.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.x%20%2F%202.x-ee4c2c.svg?style=for-the-badge&logo=pytorch)](https://pytorch.org/)

An intelligent employee wellness monitoring system that combines **Machine Learning** (tabular data models) and **Computer Vision** (facial emotion analysis) to proactively identify burnout risks among employees. The system uses a web-based Flask interface, captures real-time data from webcams, predicts burnout severity, and generates AI wellness recommendations to support employee mental health.

---

## 🛠️ System Architecture & Workflow

The diagram below illustrates how user sessions, input parameters, face matching, facial emotion analysis, and the machine learning classifier interact to produce real-time predictions and analytical reports.

```mermaid
flowchart TD
    A[Employee Accesses Web UI] --> B{Logged In?}
    B -- No --> C[Register / Login Page]
    C -->|Store/Verify in users.json| B
    B -- Yes --> D[Index Page: Enter Workplace Factors & Upload Face Images]
    D -->|Face Images saved to uploads/| E[Initiate Camera Feed]
    E --> F[Load Reference Faces & Extract Embeddings with DeepFace Facenet]
    F --> G[Real-Time OpenCV Video Stream]
    G --> H[Detect Faces using Haar Cascades]
    H --> I{Match Face with uploads/ embeddings?}
    I -- Yes --> J[Identify Registered Name]
    I -- No --> K[Label as 'Unknown']
    J --> L[Analyze Face Emotion using DeepFace]
    L --> M[Predict Burnout: Random Forest Classifier + Heuristic Rule Override]
    M --> N[Display Burnout Status, AI Suggestion & Stress Alerts on Stream]
    N --> O[Write Record to burnout_history.csv]
    O --> P[Dashboard Analytics & Download PDF Report via ReportLab]
```

---

## ✨ Features

- **Employee Authentication System**: Secure registration and login mechanism storing hashed records in `users.json`.
- **Workplace Assessment Survey**: Input interface for crucial parameters:
  - Age
  - Working Hours
  - Break Time
  - Overtime Hours
  - Subjective Stress Level
  - Task Completion Rate (%)
- **Real-Time Face Recognition**: Uses **DeepFace** (Facenet backbone) to compute face embeddings and matches frames to registered images inside the `uploads/` folder using cosine similarity.
- **Emotion Recognition**: Performs frame-by-frame emotion classification (`angry`, `sad`, `fear`, `disgust`, `neutral`, `surprise`, `happy`) to gauge stress indicators.
- **Hybrid Burnout Predictor**: Combines the predictions of a trained **Random Forest Classifier** with rule-based overrides (e.g., automatically flags High Burnout if Overtime $\ge$ 3, Working Hours $\ge$ 10, or Stress Level $\ge$ 8).
- **AI Wellness Suggestions**: Dynamically displays proactive coping suggestions (e.g., *Take rest, reduce workload*) based on the output burnout levels.
- **Interactive Analytics Dashboard**: Visualizes tracking data, displaying ratios of Low vs. High Burnout.
- **Exportable PDF Reports**: Automated generation of official PDF summaries of historical burnout trends using **ReportLab**.

---

## 🚀 Machine Learning & Computer Vision Pipeline

1. **Data Collection & Preparation**:
   - Integrates the `corporate_work_hours_productivity.csv` and `synthetic_employee_burnout.csv` datasets.
   - Cleans categorical columns, handles NaN values with mean imputation for numbers and defaults for strings, and encodes categories using `LabelEncoder`.
2. **Feature Engineering & Normalization**:
   - Normalizes numerical columns using `StandardScaler` to align workplace metrics.
3. **Model Training**:
   - Trains a **Random Forest Classifier** to identify patterns leading to workplace burnout.
   - Implements a separate **custom CNN** in PyTorch for learning general facial representations (FER-2013).
4. **Real-time Inference**:
   - Extracts face embeddings and detects emotions in the Flask stream to constantly run feedforward predictions.

---

## 📂 Project Structure

```text
├── data/                                     # Raw datasets (e.g., FER-2013 for emotion pre-training)
├── encodings/                                # Saved facial recognition vector pickles
├── models/                                   # Serialized ML models & scalers
│   ├── burnout_model.pkl                     # Random Forest Burnout Classifier
│   ├── scaler.pkl                            # StandardScaler instance
│   └── feature_names.pkl                     # Target columns for model alignment
├── statics/                                  # Static CSS styling, images, and scripts
├── templates/                                # Flask Jinja2 Web Pages
│   ├── index.html                            # Workplace factors questionnaire / image upload
│   ├── login.html                            # Account sign-in / registration
│   ├── camera.html                           # Real-time streaming interface
│   └── dashboard.html                        # Burnout statistics & history visualization
├── uploads/                                  # Temporarily uploaded employee images for face matching
├── app.py                                    # Main Flask server and route endpoints
├── camera.py                                 # Camera framing, DeepFace extraction, and prediction
├── model.py                                  # PyTorch custom CNN definition
├── train_burnout_model.py                    # Random Forest training script
├── train_model.py                            # PyTorch CNN training loop script
├── burnout_history.csv                       # Historical logs database (automatically generated)
├── users.json                                # Credentials store file (automatically generated)
└── requirements.txt                          # Project external dependencies
```

---

## 💻 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Employee-Burnout-Prediction.git
cd Employee-Burnout-Prediction
```

### 2. Configure Virtual Environment
Create a clean environment using Python 3.8+ to avoid version conflicts:
```bash
# Create environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Burnout Model
Run the training script to ingest the CSV files, normalize the variables, and serialize the model files inside `models/`:
```bash
python train_burnout_model.py
```

### 5. Launch the Web Application
Start the Flask development server:
```bash
python app.py
```
Open your browser and navigate to `http://127.0.0.1:5000/`.

---

## 📊 Usage Instructions

1. **Create an Account**: log in on the `/login` screen.
2. **Configure Workplace Metrics**: Fill in your age, expected working hours, overtime hours, current stress rating, and upload standard face images of yourself.
3. **Engage Camera Assessment**: Proceed to the `/camera` view. The system will start your webcam, recognize your face using the uploaded photo, determine your live emotion, predict burnout risk, and trigger warnings if high stress levels are detected.
4. **View Dashboard & Download Reports**: Navigate to the `/dashboard` route to see historical trends and download a complete PDF report of all captured records.

---

## 🔮 Future Enhancements

- **Cloud Infrastructure Integration**: Deploy database logs to a production database (e.g., PostgreSQL) instead of local CSVs.
- **Enhanced Deep Learning Classifier**: Fine-tune state-of-the-art vision models (like ResNet or ViT) for sub-second micro-expression classification.
- **Dedicated HR Panel**: Build multi-tenant dashboards allowing HR administrators to view anonymized organization-wide stress graphs.
- **Mobile Support**: Construct cross-platform applications leveraging device front cameras for remote and on-the-go employee check-ins.
