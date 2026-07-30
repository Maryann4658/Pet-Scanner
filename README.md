# Pet-Scanner

# 🐱 Cat Hunter Prediction & Health Assessment System

## Overview

This project is a Python-based application that combines **machine learning**, **computer vision**, and **interactive user input** to analyze cat behavior and predict whether a cat is likely to be a hunter.

The application trains a neural network using cat lifestyle data and provides a webcam interface that allows users to:

* Scan sample cats from a dataset.
* Enter information for a new cat.
* Predict hunting probability.
* Assess the cat's health.
* Estimate the cat's mood based on observed behavior.

---

# Features

* **Machine Learning Prediction**

  * Trains a TensorFlow/Keras neural network.
  * Predicts the probability that a cat is a hunter.

* **Dataset Cleaning**

  * Removes incomplete records.
  * Converts boolean values into numerical values.
  * Saves a cleaned dataset for future use.

* **Webcam Interface**

  * Displays a live camera feed using OpenCV.
  * Shows prediction results directly on the video stream.

* **Health Assessment**

  * Scores overall health out of 100 based on:

    * Appetite
    * Activity level
    * Water intake
    * Vomiting
    * Diarrhea
    * Coat condition
    * Eye condition

* **Mood Detection**

  * Estimates mood from simple behavioral observations:

    * Ear position
    * Tail position
    * Eye appearance

---

# Machine Learning Model

The neural network is built using TensorFlow/Keras.

### Input Features

* Hours indoors
* Dry food consumption
* Wet food consumption
* Age (years)

### Model Architecture

```
Input (4 Features)
        │
Dense (8 neurons, ReLU)
        │
Dense (4 neurons, ReLU)
        │
Dense (1 neuron, Sigmoid)
```

### Output

The model returns a probability between **0 and 1**.

* Probability > 0.50 → **Hunter Detected 🐭**
* Probability ≤ 0.50 → **Low Risk / Home Pet 💤**

---

# Technologies Used

* Python
* OpenCV
* TensorFlow / Keras
* NumPy
* Pandas
* Scikit-learn

---

# Project Structure

```
.
├── main.py
├── cats_uk_reference.csv
├── cleaned_dataset.csv
├── README.md
```

---

# Installation

Install the required Python packages:

```bash
pip install opencv-python pandas numpy tensorflow scikit-learn
```

---

# Running the Project

Run the program with:

```bash
python main.py
```

The application will:

1. Load and clean the dataset.
2. Train the neural network.
3. Open the webcam.
4. Wait for user input.

---

# Controls

| Key     | Action                        |
| ------- | ----------------------------- |
| **1**   | Scan Sample Cat #1            |
| **2**   | Scan Sample Cat #2            |
| **3**   | Scan Sample Cat #3            |
| **S**   | Scan a New Cat (manual input) |
| **Q**   | Quit                          |
| **ESC** | Quit                          |

---

# New Cat Scan

When selecting **S**, the program asks for:

* Cat name
* Age
* Hours indoors
* Dry food (Yes/No)
* Wet food (Yes/No)

It then performs:

1. Mood detection
2. Health assessment
3. Hunting probability prediction

The webcam window displays:

* Cat name
* Age
* Hours indoors
* Food type
* Mood
* Hunter probability
* Health score
* Health status

---

# Health Assessment

The health score starts at **100** and decreases depending on the reported symptoms.

### Health Categories

| Score    | Status                                  |
| -------- | --------------------------------------- |
| 90–100   | Healthy                                 |
| 70–89    | Mild concerns                           |
| 50–69    | Veterinary check recommended            |
| Below 50 | Prompt veterinary attention recommended |

---

# Mood Detection

Mood is estimated using simple behavioral rules.

Possible moods include:

* Happy
* Curious
* Relaxed
* Angry
* Scared
* Neutral

---

# Dataset

The project uses a CSV dataset containing cat lifestyle information.

Important columns include:

* `hunt`
* `hrs_indoors`
* `food_dry`
* `food_wet`
* `age_years`

Rows containing missing values in these columns are removed before model training.

---

# Future Improvements

* Real-time cat detection using a trained object detection model (e.g., YOLO or TensorFlow Object Detection).
* Automatic mood recognition from facial expressions and body posture.
* Improved health assessment using veterinary datasets.
* Save scan history to a database or CSV file.
* Deploy the application with a graphical user interface (GUI).
* Train on a larger and more diverse dataset for improved prediction accuracy.

---

# Notes

* A webcam is required for the live camera interface.
* The current mood and health assessments are based on user-provided observations rather than automated image analysis.
* The hunting prediction depends on the quality and size of the training dataset.

---

# Author

Developed as a machine learning and computer vision project using Python, TensorFlow, and OpenCV.
