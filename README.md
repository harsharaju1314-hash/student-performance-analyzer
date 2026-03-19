# 🎓 Student Performance Analyzer

> **End-to-end Data Science & Machine Learning pipeline** that predicts student academic outcomes using behavioral, demographic, and academic features.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.0-purple?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

Academic institutions generate large volumes of student data but rarely leverage it proactively. This project builds a complete data science pipeline to:

- Perform **Exploratory Data Analysis (EDA)** on 1,000 student records across 12 features
- Engineer a **feature matrix** from behavioral, demographic and academic attributes
- Train and compare **3 ML classifiers** (Logistic Regression, Random Forest, Gradient Boosting)
- Evaluate models with **Accuracy, ROC-AUC, and 5-Fold Cross Validation**
- Surface the most **predictive features** of academic success
- Provide a **real-time prediction API** for individual student profiles

---

## 📊 Dataset

The dataset contains **1,000 synthetic but statistically realistic** student records with the following features:

| Feature | Description |
|---|---|
| `study_hours_day` | Average daily study hours |
| `attendance_pct` | Percentage of classes attended |
| `prev_gpa` | Previous semester GPA (0–10) |
| `sleep_hours` | Average sleep per night |
| `assignments_done` | % of assignments submitted |
| `stress_level` | Self-reported stress (1–10) |
| `internet_hours_day` | Recreational internet hours/day |
| `part_time_job` | Has a part-time job (0/1) |
| `tutoring` | Receives tutoring support (0/1) |
| `scholarship` | Scholarship holder (0/1) |
| `gender` | Gender identity |
| `department` | Academic department |

**Target variable:** `pass_fail` — binary classification (1 = Pass, 0 = Fail)

---

## 🏗️ Project Structure

```
student-performance-analyzer/
├── data/
│   └── students.csv           # Generated dataset (1000 rows)
├── src/
│   ├── generate_data.py       # Synthetic data generation
│   └── analyze.py             # Full ML pipeline
├── outputs/
│   ├── 1_feature_distributions.png
│   ├── 2_correlation_heatmap.png
│   ├── 3_dept_gender_analysis.png
│   ├── 4_scatter_analysis.png
│   ├── 5_model_comparison.png
│   ├── 6_confusion_matrices.png
│   ├── 7_feature_importance.png
│   └── best_model.pkl
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/harsharaju1314-hash/student-performance-analyzer.git
cd student-performance-analyzer
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the dataset
```bash
python src/generate_data.py
```

### 4. Run the full pipeline
```bash
python src/analyze.py
```

All charts will be saved to `outputs/`.

---

## 📈 Model Performance

| Model | Accuracy | ROC-AUC | 5-Fold CV |
|---|---|---|---|
| Logistic Regression | 97.5% | **98.8%** | 97.2% ± 0.5% |
| Random Forest | 97.0% | 96.0% | 97.1% ± 0.3% |
| Gradient Boosting | 97.5% | 94.8% | 96.4% ± 0.7% |

**Best model:** Logistic Regression (ROC-AUC = 0.988)

---

## 🔮 Real-Time Prediction

Use the built-in `predict_student()` function:

```python
from src.analyze import predict_student

# High-performing student
predict_student(
    study_h=7, attendance=85, gpa=7.5,
    sleep=7, assignments=90, stress=4,
    tutoring_=1, scholarship_=1
)
# → Pass Probability: 99.8% | Prediction: PASS ✓

# At-risk student
predict_student(
    study_h=2, attendance=45, gpa=4.0,
    sleep=5, stress=9, part_time=1
)
# → Pass Probability: 27.3% | Prediction: FAIL ✗
```

---

## 🔑 Key Findings

1. **Previous GPA** is the strongest predictor of academic outcome
2. **Study hours** and **attendance** show strong positive correlation with grades
3. **Stress level** and **internet usage** are the most significant negative predictors
4. **Tutoring and scholarships** provide a measurable positive grade boost (~5–8 points)
5. **Part-time employment** negatively impacts performance on average

---

## 🛠 Tech Stack

- **Python 3.10+**
- **Pandas / NumPy** — Data manipulation & feature engineering
- **Scikit-learn** — Model training, evaluation, pipelines
- **Matplotlib / Seaborn** — Visualization
- **Joblib** — Model serialization

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author

**Harshavardhan Varma**  
B.Tech Computer Science (DevOps) — Presidency University, Bangalore  
GitHub: [@harsharaju1314-hash](https://github.com/harsharaju1314-hash)
