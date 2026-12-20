# Breast Cancer Classification (Wisconsin Diagnostic Dataset)

Final project for **ITGN 430 Artificial Intelligence** (University of Dubai, Spring 2025–2026). The notebook builds a complete machine-learning framework that classifies breast tumours as **malignant** or **benign** from 30 measurements of cell nuclei in fine-needle aspirate biopsy images. Because a missed cancer is the costliest error, **recall** on the malignant class is the priority metric.

## Data

`brca.csv` (included): 569 samples, 30 numerical features (mean, standard error and worst value of 10 nucleus properties), 2 classes.

## Pipeline

1. **Exploration:** class balance, summary statistics
2. **Pre-processing:** missing-value and duplicate checks, label encoding, stratified 80/20 split, `StandardScaler` fitted on training data only
3. **Feature analysis:** correlation matrix, ANOVA F-scores, recursive feature elimination, PCA (the final model uses all 30 features)
4. **Model comparison:** Naïve Bayes, KNN, Decision Tree, SVM, Random Forest and MLP with stratified 10-fold cross-validation
5. **Tuning:** `GridSearchCV` on Random Forest (48 settings, scored on AUC)
6. **Evaluation:** confusion matrix, classification report, ROC curves, feature importance

## Results

10-fold cross-validation (training set):

| Model | Accuracy | AUC |
|---|---|---|
| MLP | 97.37% | 99.31% |
| SVM | 96.92% | 99.38% |
| Random Forest | 96.48% | 98.90% |
| KNN | 96.47% | 98.77% |
| Decision Tree | 93.62% | 93.37% |
| Naïve Bayes | 93.61% | 98.59% |

Final tuned Random Forest on the held-out test set (114 samples): **accuracy 97.37%, precision 100%, recall 92.86%, F1 96.30%, AUC-ROC 99.74%** (3 of 42 malignant cases missed, no false alarms). Random Forest was chosen over the slightly stronger MLP and SVM for its feature importance and interpretability.

Top predictors: worst perimeter, worst area, worst concave points, mean concave points.

## How to run

```bash
git clone https://github.com/Worku-Chemeda/Breast-cancer-classification.git
cd Breast-cancer-classification
pip install pandas numpy scikit-learn matplotlib seaborn
jupyter notebook breast_cancer_classification.ipynb
```

During the course the model was also deployed as a Flask web app on PythonAnywhere; that free-tier app is currently offline.

*This is a course project, not a clinical tool.*
