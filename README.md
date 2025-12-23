# Titanic Dataset Classification Analysis

## 📊 Project Overview

This project implements a comprehensive machine learning analysis on the Titanic dataset using three different classification algorithms:

1. **Naïve Bayes** (Gaussian)
2. **K-Nearest Neighbors (K-NN)** with K=5
3. **Decision Trees** with max_depth=5

The analysis includes complete data exploration, visualization, preprocessing, model training, 10-fold cross-validation, and detailed performance evaluation.

---

## 📁 Project Structure

```
AI JECT/
│
├── titanic_classification_analysis.py    # Main analysis script
├── Titanic-Dataset.csv                   # Dataset
├── README.md                             # This file
│
├── Naive_Bayes_Results/                  # Naïve Bayes outputs
│   ├── Naive_Bayes_confusion_matrices.png
│   ├── Naive_Bayes_cv_scores.png
│   └── Naive_Bayes_metrics_comparison.png
│
├── KNN_Results/                          # K-NN outputs
│   ├── K-NN_confusion_matrices.png
│   ├── K-NN_cv_scores.png
│   └── K-NN_metrics_comparison.png
│
├── Decision_Tree_Results/                # Decision Tree outputs
│   ├── Decision_Tree_confusion_matrices.png
│   ├── Decision_Tree_cv_scores.png
│   ├── Decision_Tree_metrics_comparison.png
│   └── Decision_Tree_tree_visualization.png
│
└── General_Analysis/                     # Overall analysis
    ├── 01_survival_analysis.png
    ├── 02_correlation_heatmap.png
    ├── 03_additional_analysis.png
    ├── 04_algorithms_comparison.png
    ├── 05_radar_comparison.png
    ├── ANALYSIS_REPORT.txt
    └── performance_comparison.csv
```

---

## 🎯 Implementation Steps

### Step 1: Load the Dataset
- Loaded the Titanic dataset from CSV file
- Total Records: **891**
- Total Features: **12**

### Step 2: Create DataFrame
- Created pandas DataFrame for data manipulation
- Columns: PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked

### Step 3: Explore and Visualize Data
Generated comprehensive visualizations:
- **Survival Distribution**: Overall survival statistics
- **Survival by Gender**: Gender-based survival analysis
- **Survival by Passenger Class**: Class-based survival patterns
- **Age Distribution**: Age demographics
- **Correlation Heatmap**: Feature correlations
- **Fare Distribution**: Ticket fare analysis
- **Embarkation Port Distribution**: Port statistics
- **Family Size vs Survival**: Family size impact
- **Age vs Fare Scatter Plot**: Multi-dimensional analysis

### Step 4: Data Perspective
The Titanic dataset reveals:
- **Gender Impact**: Females had significantly higher survival rates (~74%)
- **Class Impact**: First-class passengers had better survival chances (~63%)
- **Age Impact**: Children had higher survival rates
- **Family Size**: Small families (2-4 members) had optimal survival rates
- **Fare Correlation**: Higher fares correlated with better survival

### Step 5: Create Classification Models
Implemented three classifiers:

#### 1. Naïve Bayes (Gaussian)
- **Algorithm**: Probabilistic classifier based on Bayes' theorem
- **Assumptions**: Features are independent and normally distributed
- **Use Case**: Fast, efficient for small datasets

#### 2. K-Nearest Neighbors (K=5)
- **Algorithm**: Instance-based learning
- **Parameters**: K=5 neighbors, Euclidean distance
- **Preprocessing**: StandardScaler applied for feature scaling

#### 3. Decision Tree (max_depth=5)
- **Algorithm**: Tree-based classifier
- **Parameters**: max_depth=5 to prevent overfitting
- **Advantage**: Highly interpretable with visualization

### Step 6: Perform 10-Fold Cross-Validation
- Applied stratified 10-fold cross-validation
- Ensures robust performance estimation
- Reduces variance from single train-test split

### Step 7: Create Confusion Matrices
Generated confusion matrices for:
- Test set predictions
- Cross-validation predictions

### Step 8: Calculate Performance Metrics
Computed four key metrics:
- **Accuracy**: Overall correctness
- **Precision**: Positive prediction accuracy
- **Recall**: True positive detection rate
- **F1-Score**: Harmonic mean of precision and recall

---

## 📈 Results Summary

### Performance Comparison Table

#### Test Set Performance:
| Algorithm      | Accuracy | Precision | Recall | F1-Score |
|---------------|----------|-----------|--------|----------|
| Naive Bayes   | 0.7933   | 0.7162    | 0.7681 | 0.7413   |
| K-NN          | 0.8268   | 0.7969    | 0.7391 | 0.7669   |
| Decision Tree | 0.7598   | 0.7407    | 0.5797 | 0.6504   |

#### 10-Fold Cross-Validation Performance:
| Algorithm      | CV Accuracy | CV Precision | CV Recall | CV F1-Score |
|---------------|-------------|--------------|-----------|-------------|
| Naive Bayes   | 0.7969      | 0.7182       | 0.7749    | 0.7454      |
| **K-NN**      | **0.8137**  | **0.7750**   | **0.7251**| **0.7492**  |
| Decision Tree | 0.8036      | 0.7909       | 0.6637    | 0.7218      |

### 🏆 Best Performing Algorithm: **K-NN**
- **CV F1-Score**: 0.7492
- **CV Accuracy**: 0.8137
- **Reason**: Best balance of precision and recall with consistent cross-validation performance

---

## 🔍 Algorithm Performance Explanation

### Naïve Bayes
**Strengths:**
- ✅ Fast training and prediction
- ✅ Works well with small datasets
- ✅ Handles probabilistic predictions naturally
- ✅ Less prone to overfitting

**Weaknesses:**
- ❌ Assumes feature independence (often violated)
- ❌ May not capture complex feature interactions
- ❌ Performance depends on distribution assumptions

**Performance**: Good baseline with 79.69% CV accuracy

---

### K-Nearest Neighbors (K-NN)
**Strengths:**
- ✅ Simple and intuitive algorithm
- ✅ No training phase (lazy learning)
- ✅ Can capture non-linear decision boundaries
- ✅ Effective for local pattern recognition

**Weaknesses:**
- ❌ Sensitive to feature scaling (addressed with StandardScaler)
- ❌ Computationally expensive for large datasets
- ❌ Performance depends on choice of K
- ❌ Sensitive to irrelevant features

**Performance**: **Best overall** with 81.37% CV accuracy and 74.92% CV F1-score

---

### Decision Tree
**Strengths:**
- ✅ Highly interpretable (can visualize decision rules)
- ✅ Handles both numerical and categorical data
- ✅ Captures non-linear relationships
- ✅ No need for feature scaling
- ✅ Provides feature importance rankings

**Weaknesses:**
- ❌ Prone to overfitting (mitigated with max_depth=5)
- ❌ Can create biased trees with imbalanced data
- ❌ Small variations in data can lead to different trees
- ❌ May not generalize well without pruning

**Performance**: Good interpretability with 80.36% CV accuracy, lower recall (66.37%)

---

## 🛠️ Technologies Used

- **Python 3.11**
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computations
- **matplotlib**: Data visualization
- **seaborn**: Statistical visualizations
- **scikit-learn**: Machine learning algorithms and metrics

---

## 🚀 How to Run

1. **Install Dependencies:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

2. **Run the Analysis:**
```bash
python titanic_classification_analysis.py
```

3. **View Results:**
- Check the respective folders for PNG visualizations
- Read `General_Analysis/ANALYSIS_REPORT.txt` for detailed report
- View `General_Analysis/performance_comparison.csv` for metrics table

---

## 📊 Key Visualizations

### For Each Algorithm (3 folders):
1. **Confusion Matrices**: Test set and CV confusion matrices
2. **Metrics Comparison**: Bar charts comparing test vs CV performance
3. **CV Scores Distribution**: Line plot showing 10-fold CV scores
4. **Tree Visualization** (Decision Tree only): Visual representation of the tree

### General Analysis:
1. **Survival Analysis**: Distribution and demographic breakdowns
2. **Correlation Heatmap**: Feature correlation matrix
3. **Additional Analysis**: Fare, embarkation, family size, age vs fare
4. **Algorithms Comparison**: Side-by-side metric comparisons
5. **Radar Chart**: Multi-dimensional performance comparison

---

## 📝 Data Preprocessing

1. **Missing Value Handling:**
   - Age: Filled with median (28 years)
   - Embarked: Filled with mode ('S')
   - Fare: Filled with median

2. **Feature Engineering:**
   - **FamilySize**: SibSp + Parch + 1
   - **IsAlone**: Binary feature (1 if traveling alone)
   - **Title**: Extracted from Name (Mr, Mrs, Miss, Master, Rare)

3. **Encoding:**
   - Sex: Label encoded (female=0, male=1)
   - Embarked: Label encoded
   - Title: Label encoded

4. **Scaling:**
   - StandardScaler applied for K-NN and Naïve Bayes
   - Original features used for Decision Tree

5. **Train-Test Split:**
   - Training: 712 samples (80%)
   - Testing: 179 samples (20%)
   - Stratified split to maintain class distribution

---

## 🎓 Conclusion

This comprehensive analysis demonstrates that:

1. **K-NN performs best** overall with proper feature scaling
2. **All algorithms achieve >75% accuracy**, showing the dataset is well-suited for classification
3. **10-fold cross-validation** provides more reliable performance estimates than single splits
4. **Feature engineering** (FamilySize, Title) significantly improves model performance
5. **Gender and Passenger Class** are the strongest predictors of survival

The choice of algorithm depends on specific requirements:
- **For interpretability**: Decision Tree
- **For speed**: Naïve Bayes
- **For balanced performance**: K-NN

---

## 👨‍💻 Author

Created as part of AI Lab semester project demonstrating machine learning classification techniques.

---

## 📄 License

This project is for educational purposes.

---

## 🙏 Acknowledgments

- Dataset: Titanic - Machine Learning from Disaster (Kaggle)
- Libraries: scikit-learn, pandas, matplotlib, seaborn
