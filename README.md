# Cancer Diagnosis Classification using Apache Spark MLlib

## Project Overview

This project implements a binary classification system for cancer diagnosis using Apache Spark MLlib. The system predicts whether a tumor is **Benign (B)** or **Malignant (M)** based on 30 numerical features extracted from cell nuclei measurements.

The project trains and evaluates two machine learning models:
1. **Logistic Regression** - A linear classification algorithm
2. **Decision Tree Classifier** - A tree-based non-linear classification algorithm

## Requirements

### Software Requirements
- **Python 3.7+**
- **Apache Spark 3.x** (installed via PySpark)
- **PySpark** library

### Installation

Install PySpark using pip:

```bash
pip install pyspark
```

Note: PySpark will automatically download Spark if it's not already installed on your system.

## Dataset

- **File**: `data.csv`
- **Samples**: ~569 instances
- **Features**: 30 numerical features (radius, texture, perimeter, area, smoothness ...)
- **Labels**: "Diagnoses" Binary classification
  - `B` = Benign (encoded as 0)
  - `M` = Malignant (encoded as 1)

## How to Run


### Step 1: Run the script
Execute the following command in your terminal:

```bash
python cancer_classification_spark.py
```

### Step 2: View the output
The script will display:
- Dataset information (sample count, feature count)
- Label distribution
- Training progress for both models
- Evaluation metrics for each model
- A comparison table summarizing both models' performance

## Output Metrics Explained

The script evaluates each model using 4 key metrics:

### Accuracy
- **What it measures**: overall percentage of correct predictions
- **Formula**: (Correct Predictions) / (Total Predictions)
- **Interpretation**: Higher is better. An accuracy of 0.95 means 95% of predictions were correct.

### Precision
- **What it measures**: Of all predictions labeled as "Malignant", how many were actually malignant?
- **Interpretation**: Higher is better. High precision means fewer false positives (fewer benign tumors incorrectly classified as malignant).

### Recall
- **What it measures**: Of all actual malignant cases, how many did we correctly identify?
- **Interpretation**: Higher is better. High recall means fewer false negatives (fewer malignant tumors incorrectly classified as benign).

### F1 Score
- **What it measures**: A balanced metric that combines precision and recall
- **Formula**: 2 × (Precision × Recall) / (Precision + Recall)
- **Interpretation**: Higher is better. F1 score is useful when you need to balance precision and recall, especially with imbalanced datasets.

## Expected Output Format

The script produces output in the following format:

```
MODEL 1: LOGISTIC REGRESSION
----------------------------------------------------------------------
Logistic Regression Results:
----------------------------------------------------------------------
Accuracy:  0.9649
Precision: 0.9651
Recall:    0.9649
F1 Score:  0.9649
----------------------------------------------------------------------

MODEL 2: DECISION TREE CLASSIFIER
----------------------------------------------------------------------
Decision Tree Classifier Results:
----------------------------------------------------------------------
Accuracy:  0.9474
Precision: 0.9485
Recall:    0.9474
F1 Score:  0.9474
----------------------------------------------------------------------

MODEL COMPARISON SUMMARY
----------------------------------------------------------------------
Metric       Logistic Regression  Decision Tree      
----------------------------------------------------------------------
Accuracy     0.9649              0.9474             
Precision    0.9651              0.9485             
Recall       0.9649              0.9474             
F1 Score     0.9649              0.9474             
----------------------------------------------------------------------
```
## Notes

- The script uses a fixed random seed (42) for reproducibility
- Data is split 80% for training and 20% for testing
- All 30 numerical features are used for classification
- The script runs locally using Spark's local mode

