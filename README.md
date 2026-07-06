# 🚦 Real-Time Object Detection and Tracking using YOLOv8

## 📌 Project Overview

This project is a Real-Time Object Detection and Tracking System developed using **YOLOv8**, **OpenCV**, and **Streamlit**. It detects and tracks multiple objects such as humans and vehicles from a traffic video. The system also monitors traffic conditions and provides useful analytics through an interactive dashboard.

---

## ✨ Features

- 🚗 Vehicle Detection (Car, Bus, Truck, Two Wheeler)
- 🧍 Human Detection
- 🎯 Object Tracking with Unique IDs
- 🚦 Traffic Signal Monitoring
- 🚨 Red Signal Violation Detection
- 🚑 Emergency Vehicle Detection
- ⚡ Rash Driving Detection
- 📊 Queue Density Analysis
- 📈 Live Dashboard Metrics
- 📋 Violation Details Table

---

## 🛠 Technologies Used

- Python
- Streamlit
- OpenCV
- YOLOv8 (Ultralytics)
- NumPy
- Pandas
- SciPy

---

## 📂 Project Structure

```
AI_Traffic_Dashboard/
│
├── app.py
├── traffic.mp4
├── yolov8s.pt
├── requirements.txt
└── README.md
```

---

## ▶ How to Run

### Step 1

Install the required libraries.

```bash
pip install -r requirements.txt
```

### Step 2

Place the following files in the project folder.

- traffic.mp4
- yolov8s.pt

### Step 3

Run the Streamlit application.

```bash
streamlit run app.py
```

---

## 📊 Dashboard Displays

- Total Vehicles
- Human Count
- Queue Density
- Traffic Density
- Average Speed
- Rash Driving Count
- Signal Violations
- Vehicle-wise Count

---

## 🚗 Detected Object Classes

- Human
- Car
- Two Wheeler
- Bus
- Truck

---

## 📷 Output

The application displays:

- Live processed video
- Bounding boxes around detected objects
- Object labels
- Tracking IDs
- Dashboard metrics
- Violation details table

---

## 📌 Future Enhancements

- Number Plate Recognition (OCR)
- Automatic Fine Generation
- DeepSORT / ByteTrack Integration
- Speed Estimation using Real-world Distance
- Traffic Signal Optimization
- Accident Detection
- Cloud Database Integration

---

## 👨‍💻 Developed By

**Sai Deekshitha**

Ashoka Women's Engineering College

Department of Artificial Intelligence and Machine Learning

---

## 📄 License

This project is developed for educational and learning purposes.
