Pothole Detection System using YOLOv8

1. Introduction

Potholes are a major problem in road infrastructure that can lead to accidents, 
vehicle damage, and increased maintenance costs. Traditional road inspection methods are manual,
time-consuming, and inefficient.This project presents an automated pothole detection system using deep learning techniques.
The system uses the YOLOv8 (You Only Look Once version 8) object detection model to identify potholes in images and video streams in real time. 
The detected results are processed and visualized using a dashboard.

--------------------------------------------------

2. Objectives

The main objectives of this project are:

- To develop an automated system for pothole detection  
- To reduce manual road inspection efforts  
- To implement real-time object detection using artificial intelligence  
- To store and analyze detected pothole data  
- To provide a dashboard for visualization  

--------------------------------------------------

3. System Overview

The system works in the following stages:

1. Input is provided in the form of images, video, or live camera feed  
2. The YOLOv8 model processes the input data  
3. Potholes are detected using bounding boxes  
4. Confidence scores are assigned to each detection  
5. Results are stored and displayed through a dashboard  

--------------------------------------------------

4. Technology Stack

Programming Language:
- Python  

Libraries and Frameworks:
- OpenCV (image and video processing)  
- Ultralytics YOLOv8 (object detection)  
- Streamlit (dashboard interface)  
- Pandas (data handling and analysis)  
- NumPy (numerical computations)  

--------------------------------------------------

5. Project Structure

pothole-detection-yolov8/

│
├── dataset/                 Dataset used for training (not included in repository)  
├── images/                  Sample input images  
├── detected_potholes/       Output images after detection  
├── train.py                 Model training script  
├── detect.py                Detection script  
├── save_detect.py           Script for saving detection results  
├── dashboard.py             Streamlit dashboard  
├── requirements.txt         Project dependencies  
├── README.md                Project documentation  

--------------------------------------------------

6. Installation

Follow the steps below to set up the project:

1. Clone the repository  
   git clone https://github.com/KeshavRJ1/pothole-detection-yolov8.git  

2. Navigate to the project directory  
   cd pothole-detection-yolov8  

3. Install required dependencies  
   pip install -r requirements.txt  

--------------------------------------------------

7. Usage

Run Detection:

python detect.py  

This script processes input images or videos and detects potholes using the trained YOLOv8 model.

Run Dashboard:

streamlit run dashboard.py  

This opens a web-based interface displaying detection results and analysis.

--------------------------------------------------

8. Output Description

The system provides the following outputs:

- Potholes are highlighted using bounding boxes  
- Confidence scores are displayed for each detection  
- Detection data can be stored in CSV format  
- Dashboard provides graphical visualization of results  

--------------------------------------------------

9. Key Features

- Real-time pothole detection using YOLOv8  
- Supports both image and video inputs  
- Detection result logging for analysis  
- Interactive dashboard visualization  
- Modular and scalable system design  

--------------------------------------------------

10. Advantages

- Reduces manual inspection effort  
- Improves efficiency in road monitoring  
- Scalable for large-scale deployment  
- Useful for smart city applications  

--------------------------------------------------

11. Limitations

- Detection accuracy depends on dataset quality  
- Requires proper lighting conditions  
- Real-time performance may vary on low-end systems  

--------------------------------------------------

12. Future Scope

The system can be further enhanced by:

- Integration with live CCTV systems  
- Development of a mobile application  
- GPS-based pothole mapping  
- Cloud deployment for large-scale monitoring  
- Automated alert system for authorities  

--------------------------------------------------
Author:
Keshav Joshi  
