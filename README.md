# Tweet Relevance Classification App

This project implements a machine learning system for predicting the relevance of tweets based on pre-extracted numerical features.  
The solution includes model training, evaluation, explainability, and deployment as an interactive web service.

---
## Project Overview

The goal of the project is to classify tweets into two categories:

- **Relevant**
- **Not Relevant**

Several machine learning models were evaluated, including Logistic Regression, Support Vector Machine, Random Forest, Gradient Boosting, Artificial Neural Networks (ANN), and XGBoost.  
The final model was selected based on **F1-score**, which provides a balanced trade-off between precision and recall for imbalanced data.

---

## Model & Methodology

- **Final model:** XGBoost (best-performing)
- **Evaluation metrics:** F1-score (primary), Accuracy, ROC-AUC
- **Techniques used:**
  - Feature scaling with `RobustScaler`
  - Hyperparameter tuning using `GridSearchCV`
  - Threshold tuning based on validation set (F1 optimization)
  - Stratified K-Fold cross-validation
  - Confusion matrix analysis
  - Feature importance analysis (XGBoost)

The final decision threshold was optimized on a validation set to improve F1-score without degrading overall accuracy.

---

## Explainability

Feature importance analysis was performed for the XGBoost model to identify the most influential features contributing to relevance prediction.  
This improves transparency and helps validate that the model relies on meaningful signals rather than noise.

---

## Deployment (Streamlit + Docker)

The trained model and preprocessing steps were packaged into a **Streamlit web application** and containerized using **Docker**.

### Application features:
- CSV upload with feature validation
- Adjustable decision threshold
- Probability-based predictions
- Downloadable prediction results
- Fully reproducible inference environment

---

##  How to Run (Docker)

### 1. Build the Docker image
```bash
docker build -t tweet-relevance-app .
docker run -p 8501:8501 tweet-relevance-app
Open in browser http://localhost:8501
