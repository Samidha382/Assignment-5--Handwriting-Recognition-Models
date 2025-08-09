#!/usr/bin/env python
# coding: utf-8

# # Handwriting Recognition Models — Performance & Practicality
# ### Classic models + in-depth Neural Networks (sklearn MLP)
# ### Outputs a single comparison table and plots.

# We’re going to use this code to test and compare different machine learning models for recognizing handwritten digits. The idea is to see not just which model is the most accurate, but also which one is fast, easy to understand, and practical for use in a school.
# 
# First, the code will load our dataset of handwritten digits and split it into training and testing sets. Then, it will scale the pixel values so that all features are on a similar scale, which helps models perform better.
# 
# Next, we’ll train five different models — Logistic Regression, Random Forest, KNN, SVM with an RBF kernel, and a Neural Network (MLP). For each one, we’ll record how accurate it is, how long it takes to train, and how quickly it can make predictions.

# In[2]:


import time, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier


# ### Configuration Setup
# 
# Before running the experiments, we define a few key settings for our project:
# 
# - DATA_PATH – The location of our dataset file (letters.csv), which contains the handwritten digit samples and their labels.
# 
# - OUT_DIR – The folder where all generated outputs, such as results tables and plots, will be saved.
# 
# - SUBSAMPLE – An optional setting to use only part of the dataset (e.g., 12,000 samples) if we want to speed up testing. If set to None, the code uses the entire dataset.
# 
# - RANDOM_STATE – A fixed random seed (42) to ensure the results are reproducible every time the code is run.
# 
# This configuration allows us to easily adjust dataset paths, control experiment size, and ensure consistency in results.

# In[3]:


# Config 
DATA_PATH = "letters.csv"      # put your dataset here
OUT_DIR = Path("outputs_full"); OUT_DIR.mkdir(exist_ok=True)
SUBSAMPLE = None               # e.g., 12000 to speed up; None = use all

RANDOM_STATE = 42


# ### Helper Functions
# 
# To make our workflow cleaner and reusable, we defined a set of helper functions:- 
# 
# - timed(fn, *args, **kwargs) – Runs any given function and records how long it takes to execute. This is used to measure training time and inference time for each model.
# 
# - add_meta(name) – Assigns qualitative scores for ease of interpretation and practical suitability for a school environment, based on the model type. For example, Logistic Regression is rated High for both, while SVM has Low scores due to its complexity and slow inference.
# 
# - barplot(df, col, title, ylabel, filename) – Creates and saves bar plots for model comparisons (e.g., accuracy, training time, inference time) with clean formatting for the final report.
# 
# These helpers simplify repetitive tasks, make the code easier to read, and ensure that our plots and metrics are generated in a consistent way.

# In[4]:


# Helpers 
def timed(fn, *args, **kwargs):
    t0 = time.time()
    out = fn(*args, **kwargs)
    return out, time.time() - t0

def add_meta(name):
    # Interpretation & school practicality heuristics
    if name.startswith("Logistic"):
        return "High", "High"
    if name.startswith("Random Forest"):
        return "Medium", "High"
    if name.startswith("KNN"):
        return "Medium", "Moderate"  # slow inference scales with data size
    if name.startswith("SVM"):
        return "Low", "Low"          # heavier train & inference on CPUs
    # Neural networks (dense MLPs)
    return "Low", "High" if "MLP_128" in name and name.count("_") <= 2 else "Moderate"

def barplot(df, col, title, ylabel, filename):
    plt.figure(figsize=(10, 6))
    plt.bar(df["Model"], df[col])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    outp = OUT_DIR / filename
    plt.savefig(outp, dpi=150)
    plt.close()
    print(f"Saved plot → {outp}")


# ### Data Loading and Preparation
# 
# In this step, we load the dataset from the provided CSV file and prepare it for model training:
# 
# - Loading the data – The dataset is read into a Pandas DataFrame. We verify that it contains a label column, which represents the actual digit for each sample.
# 
# - Optional subsampling – For faster experimentation, we allow an optional subsample size, though in our final run we used the full dataset.
# 
# - Feature and target separation – All pixel intensity columns are stored in X (features), while y (labels) stores the corresponding digits.
# 
# - Train-test split – We split the data into 80% training and 20% testing sets, using stratification to ensure each digit class is evenly represented in both sets.
# 
# - Feature scaling – We standardize the pixel intensity values using StandardScaler. The scaler is fitted only on the training data and applied to the test set to avoid data leakage.
# 
# This ensures the data is clean, balanced, and normalized, giving each model a fair starting point for training and evaluation.

# In[5]:


# Load & Prep 
df = pd.read_csv(DATA_PATH)
if "label" not in df.columns:
    raise ValueError("CSV must include a 'label' column.")

if SUBSAMPLE is not None and SUBSAMPLE < len(df):
    df = df.sample(n=SUBSAMPLE, random_state=RANDOM_STATE)

X = df.drop(columns=["label"]).to_numpy(dtype=float)
y = df["label"].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)


# ### Training and Evaluating Classical Machine Learning Models
# 
# In this stage, we trained a set of well-established, non-deep-learning models to classify handwritten digits:
# 
# - Logistic Regression – A simple yet effective linear model, highly interpretable and quick to train.
# 
# - Random Forest (n=200) – An ensemble method using 200 decision trees to capture complex patterns.
# 
# - K-Nearest Neighbors (k=5) – Classifies digits based on similarity to the 5 closest examples in the training set.
# 
# - Support Vector Machine (SVM, RBF kernel) – A powerful classifier that can handle non-linear boundaries but is computationally heavier, especially during prediction.
# 
# For each model, we:
# 
# - Trained it on the preprocessed training set, measuring training time.
# 
# - Predicted the digit labels on the test set, measuring inference time.
# 
# - Calculated accuracy as the primary performance metric.
# 
# - Assigned qualitative ratings for ease of interpretation and practical suitability in a school environment.
# 
# The results from this step serve as a baseline to compare against more complex neural network approaches.

# In[6]:


# Classic Models
classic_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=None, random_state=RANDOM_STATE),
    "Random Forest (n=200)": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (rbf)": SVC(kernel="rbf", gamma="scale"),
}

def evaluate_estimator(name, est):
    print(f"\nTraining {name} ...")
    _, t_train = timed(est.fit, X_train, y_train)

    def _predict(): return est.predict(X_test)
    y_pred, t_inf = timed(_predict)

    acc = accuracy_score(y_test, y_pred)
    interpret, practical = add_meta(name)
    return {
        "Model": name,
        "Accuracy": round(acc, 4),
        "Training Time (s)": round(t_train, 2),
        "Inference Time (s)": round(t_inf, 4),
        "Ease of Interpretation": interpret,
        "Practical Suitability": practical,
        "Config": json.dumps(getattr(est, "get_params", lambda: {})())
    }

results = []
for name, est in classic_models.items():
    results.append(evaluate_estimator(name, est))


# ### Training and Evaluating Neural Network Models (MLPs)
# 
# After testing classical machine learning models, we moved to Multi-Layer Perceptrons (MLPs) — a type of feedforward neural network — to explore whether deeper architectures could improve accuracy.
# We experimented with multiple configurations, varying:
# 
# - Number of hidden layers (from 1 to 3)
# 
# - Number of neurons per layer (128, 256, etc.)
# 
# - Activation functions (relu for faster convergence, tanh for smoother decision boundaries)
# 
# - Training duration (120–220 epochs, with early stopping to prevent overfitting)
# 
# Each MLP was trained on the same scaled training data and evaluated on the same test data as the classical models.
# For each configuration, we recorded:
# 
# - Accuracy on the test set
# 
# - Training time
# 
# - Inference time
# 
# - Ease of interpretation and practicality in a school setting
# 
# This helped us compare the benefits and trade-offs of deeper learning methods versus simpler, more interpretable models.

# In[8]:


# Neural Networks (In-depth) 
# Multiple MLP variants (layers, activations, epochs/early stopping)
mlp_cfgs = [
    {"name":"MLP_128_relu_ep120",       "hidden":(128,),          "act":"relu", "max_iter":120, "early":True},
    {"name":"MLP_128_64_relu_ep180",    "hidden":(128,64),        "act":"relu", "max_iter":180, "early":True},
    {"name":"MLP_256_128_64_relu_ep200","hidden":(256,128,64),    "act":"relu", "max_iter":200, "early":True},
    {"name":"MLP_128_tanh_ep200",       "hidden":(128,),          "act":"tanh", "max_iter":200, "early":True},
    {"name":"MLP_128_64_tanh_ep220",    "hidden":(128,64),        "act":"tanh", "max_iter":220, "early":True},
]

for cfg in mlp_cfgs:
    clf = MLPClassifier(
        hidden_layer_sizes=cfg["hidden"],
        activation=cfg["act"],
        solver="adam",
        alpha=1e-4,
        max_iter=cfg["max_iter"],
        random_state=RANDOM_STATE,
        early_stopping=cfg["early"],
        n_iter_no_change=10,
        validation_fraction=0.1,
        verbose=False
    )
    results.append(evaluate_estimator(cfg["name"], clf))


# ### Compiling and Visualizing Model Results
# 
# Once all classical and neural network models were trained and evaluated, we compiled the results into a single table for easy comparison. The table includes accuracy, training time, inference time, interpretability, and practical suitability for each model.
# 
# We then generated three bar plots to visually compare performance:
# 
# - Accuracy Comparison – highlights which models achieved the highest classification accuracy.
# 
# - Training Time Comparison – shows how long each model took to train.
# 
# - Inference Time Comparison – illustrates the prediction speed of each model, which is critical for real-time applications.
# 
# These visualizations help us quickly identify trade-offs between accuracy, speed, and interpretability, aiding in selecting the most practical model for deployment.

# In[7]:


# Results Table & Plots 
res_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

print("\n===== Model Comparison (Classic + Neural Nets) =====")
print(res_df.to_string(index=False))

csv_path = OUT_DIR / "full_results_table.csv"
res_df.to_csv(csv_path, index=False)
print(f"\nSaved table → {csv_path}")

barplot(res_df, "Accuracy", "Model Accuracy Comparison", "Accuracy", "accuracy.png")
barplot(res_df, "Training Time (s)", "Training Time Comparison", "Seconds", "training_time.png")
barplot(res_df, "Inference Time (s)", "Inference Time Comparison", "Seconds", "inference_time.png")

print("\nDone. Include the CSV and PNGs in your submission.")


# ### Results
# 
# The evaluation results for all classical and neural network models are summarized in Table 1 (full_results_table.csv). This table includes each model’s accuracy, training time, inference time, ease of interpretation, and practical suitability for a school deployment scenario.
# 
# To aid in interpretation, we created three visual summaries:
# 
# - Figure 1 – Model Accuracy Comparison (accuracy.png):
# Displays the accuracy of all models side by side. The Random Forest (n=200) achieved the highest accuracy (70.08%), closely followed by MLP-based neural networks, which scored between 68–69%. Logistic Regression showed the lowest accuracy (57.24%).
# 
# - Figure 2 – Training Time Comparison (training_time.png):
# Shows the time taken to train each model. Logistic Regression trained fastest (1.75s), followed by KNN. SVM and deeper MLP models took significantly longer to train, with MLP_128_64_tanh_ep220 requiring the most time.
# 
# - Figure 3 – Inference Time Comparison (inference_time.png):
# Highlights how quickly each model generates predictions. Logistic Regression and MLP models had near-instantaneous prediction times, while SVM had the slowest inference speed (14.70s), making it less practical for real-time use.
# 
# From these results, Random Forest offers the best balance between accuracy, interpretability, and practicality for deployment, while Logistic Regression can be considered for rapid, low-computation screening tasks despite its lower accuracy.

# In[ ]:




