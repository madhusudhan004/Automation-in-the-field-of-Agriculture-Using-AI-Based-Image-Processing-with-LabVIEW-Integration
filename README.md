# Automation-in-the-field-of-Agriculture-Using-AI-Based-Image-Processing-with-LabVIEW-Integration
This project focuses on smart agricultural automation using AI-based image processing and LabVIEW integration. A custom-trained YOLOv5 model is deployed on Raspberry Pi to perform real-time fruit ripeness detection, enabling faster and more accurate decision-making in agricultural environments.
# AI-Based Tomato Sorting System Using YOLOv8 and Raspberry Pi

## Overview

This project presents an intelligent tomato sorting and automation system that combines computer vision, deep learning, and embedded control for real-time agricultural applications. The system uses a Raspberry Pi equipped with a camera and a custom-trained YOLOv8 model to classify tomatoes as **Fresh** or **Rotten** and automatically control sorting mechanisms through relay-driven actuators.

The solution is designed for conveyor-based agricultural environments where tomatoes are continuously monitored and sorted with minimal human intervention. A proximity sensor is integrated to ensure safe operation by temporarily pausing the conveyor when an object is detected in the sensing zone.

## Features

* Real-time tomato classification using a custom-trained YOLOv8 model.
* Detection of Fresh and Rotten tomatoes with configurable confidence thresholds.
* Automatic actuation mechanism for removing rotten tomatoes from the conveyor.
* Relay-controlled conveyor motor and sorting actuator.
* Proximity sensor integration for obstacle detection and operational safety.
* Real-time visualization of detections, system status, and hardware states.
* Optimized for edge deployment on Raspberry Pi.

## Hardware Components

* Raspberry Pi
* Raspberry Pi Camera Module
* Relay Modules
* DC Conveyor Motor
* Linear Actuator / Sorting Mechanism
* Proximity Sensor
* Power Supply Unit

## Software Stack

* Python
* OpenCV
* Ultralytics YOLOv8
* Picamera2
* RPi.GPIO

## Working Principle

1. The Raspberry Pi camera continuously captures images from the conveyor belt.
2. The YOLOv8 model processes each frame and classifies tomatoes as Fresh or Rotten.
3. When a Rotten tomato is detected consistently for a predefined duration, the sorting actuator is activated for 5 seconds to remove the defective tomato.
4. Fresh tomatoes continue along the conveyor without interruption.
5. If the proximity sensor detects an obstacle, the conveyor motor is automatically paused for safety and resumes operation after a configurable delay.
6. Real-time detection results and system status are displayed on the monitoring interface.

## Applications

* Smart Agriculture
* Automated Fruit Sorting
* Quality Inspection Systems
* Agricultural Automation
* Edge AI-Based Industrial Monitoring

## Future Improvements

* Multi-class fruit classification.
* Cloud-based monitoring and analytics.
* IoT integration for remote supervision.
* Performance optimization using TensorRT or ONNX acceleration.
* Support for additional agricultural products.
