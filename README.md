# DATA_PREPROCESSING

<p align="center">
  <img src="https://github.com/user-attachments/assets/e35a80c7-931f-47d3-aaa2-d5d31c06c56d" width="500" />
</p>

##  1. Missing Value Handling (VERY IMPORTANT)

Missing values **must always** be handled before model training.

### **Numerical Missing Value Techniques**
- Mean / Median Imputation  
- KNN Imputer  
- Model-Based Imputation  
- Constant Imputation (0, -1, special flag)

### **Categorical Missing Value Techniques**
- Mode Imputation  
- Adding an `"Unknown"` category  
- Frequency-Based Imputation  

---

##  2. Outlier Handling

Outliers can break many ML models (LR, SVM, SVR, KNN).

### **Techniques**
- Winsorizing  
- Clipping  
- IQR Rule (1.5 × IQR)  
- Z-score Rule (|z| > 3)  
- Isolation Forest (advanced)  

---

##  3. Feature Encoding (Categorical → Numerical)

Different models require different encoders.

### **Simple Encoders**
- Label Encoding  
- One-Hot Encoding  

### **Advanced Encoders**
- Target Encoding  
- Leave-One-Out Encoding  
- CatBoost Encoding  
- Frequency Encoding  

---

##  4. Scaling & Normalization

Required for:

- KNN  
- SVM  
- Logistic Regression  
- Neural Networks  
- PCA  

### **Scalers**
- StandardScaler  
- MinMaxScaler  
- RobustScaler  
- Normalizer  

---

##  5. Feature Engineering

Widely used in practical ML systems.

### **Examples**
- Interaction features  
- Binning  
- Polynomial features  
- Date & Time feature extraction  
- Text feature extraction  
- Aggregations (groupby)  
- Domain-specific transformations  

---

##  6. Feature Selection

Beyond ANOVA & Chi-Square.

### **Filter Methods**
- Pearson  
- Spearman  
- Mutual Information  
- Variance Threshold  

### **Wrapper Methods**
- RFE (Recursive Feature Elimination)

### **Embedded Methods**
- Lasso (L1)  
- Tree-based Importance  
- Boruta  

---

##  7. Handling Imbalanced Data

Critical for classification (fraud, churn, medical data).

### **Techniques**
- SMOTE  
- ADASYN  
- Random Oversampling  
- Random Undersampling  
- Class Weights  

---

##  8. Data Splitting (Train/Validation/Test)

### **Best Practices**
- Stratified Split (for classification)  
- Time-Series Split (for temporal data)  
- Always split BEFORE preprocessing  
- Check for data leakage  

---

##  9. Data Leakage Prevention

Common leakage sources:
- Target accidentally included in features  
- Using future data in training  
- Duplicate rows with different labels  
- Applying preprocessing before splitting  

---

##  10. Pipelines (Sklearn)

Ensures clean, reproducible transformations.

```python
Pipeline([
    ('imputer', SimpleImputer()),
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier())
])
```
---

##  11. Data Validation & Quality Rules

Ensure that your data follows strict quality standards before training any model.

### **Tools**
- **Great Expectations** – Automated data testing & validation
- **Pandera** – Dataframes schema validation for Python

### **What to Validate**
- **Invalid Ranges**  
  (e.g., negative ages, impossible temperatures)
- **Broken Categories**  
  (unknown labels, typos, inconsistent categories)
- **Type Mismatches**  
  (string values in numerical columns, wrong formats)
- **Rule Violations**  
  (business rules such as GPA ≤ 4.0, date ≤ today, etc.)

---

##  12. Data Versioning & Experiment Tracking (ML Ops)

Essential for production-grade machine learning workflows.

### **Tools**
- **DVC (Data Version Control)**  
  Version datasets and models like Git for code.
- **MLflow**  
  Track experiments, parameters, metrics, and model artifacts.
- **Git LFS**  
  Store large datasets/models efficiently with Git.

### **Why Use These Tools?**
- **Model Tracking**  
  Compare experiments, hyperparameters, and results.
- **Dataset Versioning**  
  Reproduce past experiments with exact data used.
- **Reproducible ML Workflows**  
  End-to-end consistency from data → preprocessing → model → deployment.

---



