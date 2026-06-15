# How to Run the Face Recognition Project

This guide provides step-by-step instructions on setting up and running the PCA + ANN Face Recognition project.

## Prerequisites

Make sure you have **Python 3** (version 3.8 or higher) installed on your system.

### Install Required Libraries

Run the following command in your terminal to install all necessary packages:

```bash
pip install numpy scipy opencv-python matplotlib streamlit
```

*(If you are on Windows, you can also use `py -m pip install numpy scipy opencv-python matplotlib streamlit`)*

---

## Dataset Setup

The project uses the face dataset from [github.com/robaita/introduction_to_machine_learning](https://github.com/robaita/introduction_to_machine_learning/blob/main/dataset.zip).

For the workspace directory, the dataset has **already been downloaded and extracted** to:
`data/dataset/faces/`

If you are running this in a new environment, make sure your folder structure looks like this:
```text
your-project-folder/
├── data/
│   └── dataset/
│       └── faces/
│           ├── Aamir/
│           │   ├── face_101.jpg
│           │   └── ...
│           ├── Ajay/
│           └── ...
├── pca_ann.py
├── app.py
└── run_experiments.py
```

---

## Running the Applications

### 1. Launch the Interactive Dashboard (Streamlit)

The web-based interactive interface allows you to select training subjects, sweep components, watch training curves, and do real-time face uploads/testing.

Run this command in the project folder:
```bash
streamlit run app.py
```
*(Alternative: `py -m streamlit run app.py`)*

After launching, your default web browser should automatically open the dashboard. If not, open this URL:
👉 **[http://localhost:8501](http://localhost:8501)**

### 2. Run CLI Experiments & Sweeps

To evaluate the mathematical relationship between the number of principal components ($k$) and accuracy, or to test imposter detection rates across thresholds, run:
```bash
python run_experiments.py
```
*(Alternative: `py run_experiments.py`)*

This script will:
1. Sweep $k$ from 2 to 100 and evaluate enrolled test accuracy.
2. Save the accuracy plot to `accuracy_vs_k.png`.
3. Evaluate imposter FAR (False Acceptance) and FRR (False Rejection) rates across various softmax confidence thresholds.
4. Save the imposter trade-off plot to `imposter_metrics.png`.
