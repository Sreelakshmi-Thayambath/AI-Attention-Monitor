# AI Attention Monitor

## Overview

AI Attention Monitor is a real-time computer vision application that monitors a candidate's attention during online interviews, remote assessments, and virtual examinations.

The system uses webcam video input along with facial landmark detection, gaze estimation, head pose analysis, eye-closure monitoring, and phone detection to determine whether a candidate remains focused on the screen.

When prolonged distraction is detected, the system generates warnings, updates a focus score, captures screenshots as evidence, and stores session statistics for later review.

---

## Features

### Attention Monitoring

* Real-time face tracking using MediaPipe Face Mesh
* Eye gaze detection
* Head pose estimation
* Eye closure detection using Eye Aspect Ratio (EAR)

### Distraction Detection

* Detects gaze deviation from the screen
* Detects excessive head movement
* Detects prolonged eye closure
* Detects mobile phone usage using YOLOv8

### Violation Management

* Time-based warning system
* Automatic violation counting
* Screenshot capture of violations
* Dynamic focus score calculation

### User Interface

* Live webcam monitoring
* Real-time attention status display
* Warning counter
* Focus score progress bar
* Professional monitoring dashboard

### Data Logging

* Screenshot storage for violations
* CSV-based session result storage
* Automatic overwrite on each new session

---

## Technology Stack

| Component                 | Technology          |
| ------------------------- | ------------------- |
| Programming Language      | Python              |
| Computer Vision           | OpenCV              |
| Facial Landmark Detection | MediaPipe Face Mesh |
| Object Detection          | YOLOv8              |
| Numerical Computing       | NumPy               |
| Data Storage              | CSV                 |
| Utilities                 | Time, Datetime, OS  |

---

## System Workflow

1. Capture live video stream using webcam.
2. Detect facial landmarks using MediaPipe Face Mesh.
3. Estimate eye gaze direction.
4. Calculate head pose angles.
5. Detect prolonged eye closure using EAR.
6. Detect mobile phones using YOLOv8.
7. Evaluate candidate attention status.
8. Generate warnings for continuous distraction.
9. Capture screenshots of violations.
10. Update focus score and save session statistics.

---

## Project Architecture

```text
Webcam Input
      │
      ▼
OpenCV Video Processing
      │
      ▼
MediaPipe Face Mesh
      │
 ┌────┼────┐
 ▼    ▼    ▼
Gaze Head Eye
Detection Pose Closure
      │
      ▼
YOLOv8 Phone Detection
      │
      ▼
Attention Analysis Engine
      │
      ▼
Warning Generation
Focus Score Update
Screenshot Capture
CSV Logging
```

---

## Applications

* Remote Hiring Platforms
* Online Interviews
* Online Examinations
* Virtual Classroom Monitoring
* Employee Assessment Systems
* E-Learning Platforms

---

## Results

The system successfully performs:

* Real-time candidate monitoring
* Gaze tracking and analysis
* Head movement detection
* Eye closure monitoring
* Mobile phone detection
* Violation logging
* Focus score evaluation

This project demonstrates how Artificial Intelligence and Computer Vision can be used to build lightweight proctoring and interview-monitoring solutions.

---

## Future Enhancements

* Multi-person monitoring
* Facial recognition integration
* Emotion detection
* Cloud database integration
* Web dashboard analytics
* Audio-based distraction detection
* Automated report generation

---

## Installation

```bash
git clone https://github.com/Sreelakshmi-Thayambath/AI-Attention-Monitor.git

cd AI-Attention-Monitor

pip install -r requirements.txt

python main.py
```

---

## Author

**Sreelakshmi T**

M.Sc. Data Science

Skills: Python, Machine Learning, Deep Learning, Computer Vision, Generative AI
