# Employee Attrition Prediction System
### WSB University — Team Project AI · 2026

## Team
| Name | Role |
|------|------|
| [Your Name] | Technical Development (Code + App) |
| Zaka Bayli | Project Management + GitHub + Presentation |
| Kahraman | Technical Documentation + Reports |

---

## Project Overview
An AI system that predicts **employee attrition** — whether an employee is likely to leave a company — using the IBM HR Analytics dataset.

**Why it matters:**  
Replacing an employee costs 50–200% of their annual salary. Early prediction allows HR teams to intervene before valuable employees leave.

---

## Models
- **Logistic Regression** — Baseline linear classifier
- **Random Forest** — Ensemble tree-based classifier

---

## Dataset
IBM HR Analytics Employee Attrition & Performance  
- 1,470 employee records | 35 features  
- Source: [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)  
- Place the CSV at: `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`

---

## How to Run

### 1. Clone the repo
```bash
git clone https://github.com/zakabayli/Employee-Attrition-Prediction-System.git
cd Employee-Attrition-Prediction-System
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the dataset
Download from Kaggle and place at: `data/WA_Fn-UseC_-HR-Employee-Attrition.csv`

### 4. Train the models
```bash
python train.py
```

### 5. Launch the app
```bash
streamlit run app.py
```

---

## Project Structure
```
Employee-Attrition-Prediction-System/
├── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
├── models/                    ← created after running train.py
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   ├── label_encoders.pkl
│   └── feature_names.pkl
├── data_preprocessing.py      ← cleans & prepares data
├── model_training.py          ← trains both ML models
├── model_evaluation.py        ← calculates metrics & plots
├── train.py                   ← RUN THIS FIRST
├── app.py                     ← Streamlit web app
├── requirements.txt
└── README.md
```
