# 📧 Email Spam Detection using Machine Learning

A comparative machine learning study for classifying SMS/email messages as **spam or ham** using classical NLP techniques.

---

## 📌 Project Overview

This project evaluates multiple machine learning models for spam detection using TF-IDF-based feature representations. It compares:
- Logistic Regression
- Multinomial Naive Bayes
- Random Forest (tuned)

It also analyzes the impact of:
- Unigram vs Bi-gram features
- Model hyperparameter tuning
- Cross-validation performance

---

## 📊 Dataset

- SMS Spam Collection Dataset (UCI Machine Learning Repository)
- Labeled messages: spam / ham

---

## ⚙️ Techniques Used

### Feature Engineering
- TF-IDF Vectorization
- Unigram (1,1)
- Bi-gram (1,2)

### Models
- Logistic Regression
- Multinomial Naive Bayes
- Random Forest (Grid Search tuned)

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- 5-Fold Cross Validation

---

## 📈 Results Summary

| Model | Accuracy | F1 Score | CV Accuracy |
|------|---------|----------|-------------|
| Logistic Regression | 0.970 | 0.871 | 0.944 |
| Naive Bayes | 0.978 | 0.912 | 0.964 |
| Random Forest | **0.982** | **0.928** | **0.974** |

---

## 📉 Key Findings

- Random Forest achieved the best overall performance
- Naive Bayes provides strong results with low computational cost
- Unigram features outperform bi-grams
- ROC-AUC for best model: **0.99**

---

## 📊 Visual Results

### Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

### ROC Curve
![ROC Curve](roc_curve.png)

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

---

## 📁 Project Structure

```
spam-detection/
│── main.py
│── data/
│── models/
│── confusion_matrix.png
│── roc_curve.png
│── README.md
```

---

## 📌 Future Work

- Transformer-based models (BERT, DistilBERT)
- Larger multilingual datasets
- Real-time spam filtering API

---

## ⭐ Acknowledgements

- UCI Machine Learning Repository
- Scikit-learn library
