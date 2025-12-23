# ALI RAZA KHAN
# 55592

import sys
import io
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from pathlib import Path

# Set UTF-8 encoding for Windows console
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Machine Learning Libraries
from sklearn.model_selection import cross_val_score, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, 
                             recall_score, f1_score, classification_report)

warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class TitanicClassificationAnalysis:
    """
    Complete Titanic dataset analysis and classification using multiple algorithms
    """
    
    def __init__(self, dataset_path):
        """Initialize with dataset path"""
        self.dataset_path = dataset_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        
        # Create output directories
        self.create_output_directories()
        
        # Initialize classifiers
        self.classifiers = {
            'Naive_Bayes': GaussianNB(),
            'K-NN': KNeighborsClassifier(n_neighbors=5),
            'Decision_Tree': DecisionTreeClassifier(random_state=42, max_depth=5)
        }
        
        self.results = {}
        
    def create_output_directories(self):
        """Create separate folders for each algorithm's outputs"""
        base_path = Path(self.dataset_path).parent
        
        self.output_dirs = {
            'Naive_Bayes': base_path / 'Naive_Bayes_Results',
            'K-NN': base_path / 'KNN_Results',
            'Decision_Tree': base_path / 'Decision_Tree_Results',
            'General': base_path / 'General_Analysis'
        }
        
        for dir_path in self.output_dirs.values():
            dir_path.mkdir(exist_ok=True)
            
        print("✓ Output directories created successfully!")
        
    def load_dataset(self):
        """Step 1 & 2: Load the dataset and create dataframe"""
        print("\n" + "="*80)
        print("STEP 1 & 2: LOADING DATASET AND CREATING DATAFRAME")
        print("="*80)
        
        self.df = pd.read_csv(self.dataset_path)
        
        print(f"\n✓ Dataset loaded successfully!")
        print(f"  - Total Records: {len(self.df)}")
        print(f"  - Total Features: {len(self.df.columns)}")
        print(f"\n  Columns: {list(self.df.columns)}")
        
        return self.df
    
    def explore_and_visualize(self):
        """Step 3: Explore and visualize the data"""
        print("\n" + "="*80)
        print("STEP 3: DATA EXPLORATION AND VISUALIZATION")
        print("="*80)
        
        # Basic Information
        print("\n1. DATASET OVERVIEW:")
        print("-" * 80)
        print(self.df.info())
        
        print("\n2. STATISTICAL SUMMARY:")
        print("-" * 80)
        print(self.df.describe())
        
        print("\n3. MISSING VALUES:")
        print("-" * 80)
        missing_data = self.df.isnull().sum()
        missing_percent = (missing_data / len(self.df)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing_data,
            'Percentage': missing_percent
        })
        print(missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False))
        
        print("\n4. SURVIVAL STATISTICS:")
        print("-" * 80)
        survival_counts = self.df['Survived'].value_counts()
        print(f"  Survived: {survival_counts.get(1, 0)} ({survival_counts.get(1, 0)/len(self.df)*100:.2f}%)")
        print(f"  Not Survived: {survival_counts.get(0, 0)} ({survival_counts.get(0, 0)/len(self.df)*100:.2f}%)")
        
        # Create visualizations
        self._create_exploratory_visualizations()
        
    def _create_exploratory_visualizations(self):
        """Create comprehensive exploratory visualizations"""
        
        # 1. Survival Distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Survival Count
        survival_counts = self.df['Survived'].value_counts()
        axes[0, 0].bar(['Not Survived', 'Survived'], survival_counts.values, 
                       color=['#e74c3c', '#2ecc71'], edgecolor='black', linewidth=1.5)
        axes[0, 0].set_title('Survival Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Count', fontsize=12)
        axes[0, 0].grid(axis='y', alpha=0.3)
        for i, v in enumerate(survival_counts.values):
            axes[0, 0].text(i, v + 10, str(v), ha='center', fontweight='bold')
        
        # Survival by Gender
        survival_gender = pd.crosstab(self.df['Sex'], self.df['Survived'])
        survival_gender.plot(kind='bar', ax=axes[0, 1], color=['#e74c3c', '#2ecc71'], 
                            edgecolor='black', linewidth=1.5)
        axes[0, 1].set_title('Survival by Gender', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Gender', fontsize=12)
        axes[0, 1].set_ylabel('Count', fontsize=12)
        axes[0, 1].legend(['Not Survived', 'Survived'], loc='upper right')
        axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=0)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Survival by Passenger Class
        survival_class = pd.crosstab(self.df['Pclass'], self.df['Survived'])
        survival_class.plot(kind='bar', ax=axes[1, 0], color=['#e74c3c', '#2ecc71'],
                           edgecolor='black', linewidth=1.5)
        axes[1, 0].set_title('Survival by Passenger Class', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Passenger Class', fontsize=12)
        axes[1, 0].set_ylabel('Count', fontsize=12)
        axes[1, 0].legend(['Not Survived', 'Survived'], loc='upper right')
        axes[1, 0].set_xticklabels(['1st Class', '2nd Class', '3rd Class'], rotation=0)
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        # Age Distribution
        axes[1, 1].hist(self.df['Age'].dropna(), bins=30, color='#3498db', 
                       edgecolor='black', linewidth=1.2, alpha=0.7)
        axes[1, 1].set_title('Age Distribution', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Age', fontsize=12)
        axes[1, 1].set_ylabel('Frequency', fontsize=12)
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dirs['General'] / '01_survival_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Correlation Heatmap
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Select numeric columns for correlation
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numeric_cols].corr()
        
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   ax=ax)
        ax.set_title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(self.output_dirs['General'] / '02_correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Additional Analysis
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Fare Distribution
        axes[0, 0].hist(self.df['Fare'].dropna(), bins=50, color='#9b59b6', 
                       edgecolor='black', linewidth=1, alpha=0.7)
        axes[0, 0].set_title('Fare Distribution', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Fare', fontsize=12)
        axes[0, 0].set_ylabel('Frequency', fontsize=12)
        axes[0, 0].grid(axis='y', alpha=0.3)
        
        # Embarked Distribution
        embarked_counts = self.df['Embarked'].value_counts()
        axes[0, 1].bar(embarked_counts.index, embarked_counts.values, 
                      color=['#e67e22', '#16a085', '#c0392b'], edgecolor='black', linewidth=1.5)
        axes[0, 1].set_title('Embarkation Port Distribution', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Port', fontsize=12)
        axes[0, 1].set_ylabel('Count', fontsize=12)
        axes[0, 1].grid(axis='y', alpha=0.3)
        
        # Family Size (SibSp + Parch)
        self.df['FamilySize'] = self.df['SibSp'] + self.df['Parch'] + 1
        family_survival = self.df.groupby('FamilySize')['Survived'].mean()
        axes[1, 0].plot(family_survival.index, family_survival.values, marker='o', 
                       linewidth=2, markersize=8, color='#e74c3c')
        axes[1, 0].set_title('Survival Rate by Family Size', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Family Size', fontsize=12)
        axes[1, 0].set_ylabel('Survival Rate', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Age vs Fare (Survival)
        survived = self.df[self.df['Survived'] == 1]
        not_survived = self.df[self.df['Survived'] == 0]
        axes[1, 1].scatter(not_survived['Age'], not_survived['Fare'], 
                          alpha=0.5, c='#e74c3c', label='Not Survived', s=30)
        axes[1, 1].scatter(survived['Age'], survived['Fare'], 
                          alpha=0.5, c='#2ecc71', label='Survived', s=30)
        axes[1, 1].set_title('Age vs Fare (Survival)', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Age', fontsize=12)
        axes[1, 1].set_ylabel('Fare', fontsize=12)
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dirs['General'] / '03_additional_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\n✓ Exploratory visualizations saved successfully!")
        
    def preprocess_data(self):
        """Step 4: Data preprocessing and feature engineering"""
        print("\n" + "="*80)
        print("STEP 4: DATA PREPROCESSING")
        print("="*80)
        
        # Create a copy for preprocessing
        df_processed = self.df.copy()
        
        # Handle missing values
        print("\n1. Handling Missing Values:")
        df_processed['Age'].fillna(df_processed['Age'].median(), inplace=True)
        df_processed['Embarked'].fillna(df_processed['Embarked'].mode()[0], inplace=True)
        df_processed['Fare'].fillna(df_processed['Fare'].median(), inplace=True)
        print("  ✓ Age: Filled with median")
        print("  ✓ Embarked: Filled with mode")
        print("  ✓ Fare: Filled with median")
        
        # Feature Engineering
        print("\n2. Feature Engineering:")
        df_processed['FamilySize'] = df_processed['SibSp'] + df_processed['Parch'] + 1
        df_processed['IsAlone'] = (df_processed['FamilySize'] == 1).astype(int)
        df_processed['Title'] = df_processed['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
        
        # Simplify titles
        df_processed['Title'] = df_processed['Title'].replace(['Lady', 'Countess', 'Capt', 'Col',
                                                                'Don', 'Dr', 'Major', 'Rev', 'Sir', 
                                                                'Jonkheer', 'Dona'], 'Rare')
        df_processed['Title'] = df_processed['Title'].replace('Mlle', 'Miss')
        df_processed['Title'] = df_processed['Title'].replace('Ms', 'Miss')
        df_processed['Title'] = df_processed['Title'].replace('Mme', 'Mrs')
        
        print("  ✓ FamilySize: Created from SibSp + Parch + 1")
        print("  ✓ IsAlone: Binary feature for solo travelers")
        print("  ✓ Title: Extracted from Name")
        
        # Encode categorical variables
        print("\n3. Encoding Categorical Variables:")
        le_sex = LabelEncoder()
        le_embarked = LabelEncoder()
        le_title = LabelEncoder()
        
        df_processed['Sex'] = le_sex.fit_transform(df_processed['Sex'])
        df_processed['Embarked'] = le_embarked.fit_transform(df_processed['Embarked'])
        df_processed['Title'] = le_title.fit_transform(df_processed['Title'])
        
        print("  ✓ Sex: Encoded (female=0, male=1)")
        print("  ✓ Embarked: Encoded")
        print("  ✓ Title: Encoded")
        
        # Select features for modeling
        features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 
                   'Embarked', 'FamilySize', 'IsAlone', 'Title']
        
        X = df_processed[features]
        y = df_processed['Survived']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"\n4. Data Split:")
        print(f"   Training Set: {len(self.X_train)} samples")
        print(f"   Testing Set: {len(self.X_test)} samples")
        print(f"   Features Used: {len(features)}")
        print(f"   Feature Scaling: Applied StandardScaler")
        
        return X, y
    
    def train_and_evaluate_classifiers(self):
        """Steps 5-8: Train classifiers, perform cross-validation, create confusion matrices, calculate metrics"""
        print("\n" + "="*80)
        print("STEP 5-8: TRAINING CLASSIFIERS AND EVALUATION")
        print("="*80)
        
        for clf_name, clf in self.classifiers.items():
            print(f"\n{'='*80}")
            print(f"CLASSIFIER: {clf_name.replace('_', ' ').upper()}")
            print(f"{'='*80}")
            
            # Use scaled data for K-NN and Naive Bayes, original for Decision Tree
            if clf_name in ['K-NN', 'Naive_Bayes']:
                X_train_use = self.X_train_scaled
                X_test_use = self.X_test_scaled
                X_full = self.scaler.transform(pd.concat([self.X_train, self.X_test]))
            else:
                X_train_use = self.X_train
                X_test_use = self.X_test
                X_full = pd.concat([self.X_train, self.X_test])
            
            y_full = pd.concat([self.y_train, self.y_test])
            
            # Train the model
            print("\n1. Training the model...")
            clf.fit(X_train_use, self.y_train)
            print("  ✓ Model trained successfully!")
            
            # Make predictions
            y_pred = clf.predict(X_test_use)
            
            # 10-Fold Cross Validation
            print("\n2. Performing 10-Fold Cross-Validation...")
            cv_scores = cross_val_score(clf, X_full, y_full, cv=10, scoring='accuracy')
            cv_predictions = cross_val_predict(clf, X_full, y_full, cv=10)
            
            print(f"  ✓ Cross-Validation Scores: {cv_scores}")
            print(f"  ✓ Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            
            # Confusion Matrix
            print("\n3. Creating Confusion Matrix...")
            cm = confusion_matrix(self.y_test, y_pred)
            cm_cv = confusion_matrix(y_full, cv_predictions)
            
            # Calculate Metrics
            print("\n4. Calculating Performance Metrics...")
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='binary')
            recall = recall_score(self.y_test, y_pred, average='binary')
            f1 = f1_score(self.y_test, y_pred, average='binary')
            
            # Cross-validation metrics
            cv_accuracy = accuracy_score(y_full, cv_predictions)
            cv_precision = precision_score(y_full, cv_predictions, average='binary')
            cv_recall = recall_score(y_full, cv_predictions, average='binary')
            cv_f1 = f1_score(y_full, cv_predictions, average='binary')
            
            # Store results
            self.results[clf_name] = {
                'model': clf,
                'predictions': y_pred,
                'cv_predictions': cv_predictions,
                'confusion_matrix': cm,
                'cv_confusion_matrix': cm_cv,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'cv_accuracy': cv_accuracy,
                'cv_precision': cv_precision,
                'cv_recall': cv_recall,
                'cv_f1_score': cv_f1,
                'cv_scores': cv_scores
            }
            
            # Print metrics
            print(f"\n  Test Set Metrics:")
            print(f"    • Accuracy:  {accuracy:.4f}")
            print(f"    • Precision: {precision:.4f}")
            print(f"    • Recall:    {recall:.4f}")
            print(f"    • F1-Score:  {f1:.4f}")
            
            print(f"\n  10-Fold CV Metrics:")
            print(f"    • Accuracy:  {cv_accuracy:.4f}")
            print(f"    • Precision: {cv_precision:.4f}")
            print(f"    • Recall:    {cv_recall:.4f}")
            print(f"    • F1-Score:  {cv_f1:.4f}")
            
            # Create visualizations for this classifier
            self._create_classifier_visualizations(clf_name)
            
        print("\n" + "="*80)
        print("✓ ALL CLASSIFIERS TRAINED AND EVALUATED SUCCESSFULLY!")
        print("="*80)
    
    def _create_classifier_visualizations(self, clf_name):
        """Create visualizations for each classifier"""
        
        result = self.results[clf_name]
        output_dir = self.output_dirs[clf_name]
        
        # 1. Confusion Matrix (Test Set)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Test Set Confusion Matrix
        sns.heatmap(result['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                   cbar_kws={'label': 'Count'}, ax=axes[0], linewidths=2, linecolor='black')
        axes[0].set_title(f'{clf_name.replace("_", " ")} - Test Set Confusion Matrix', 
                         fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Actual', fontsize=12)
        axes[0].set_xlabel('Predicted', fontsize=12)
        axes[0].set_xticklabels(['Not Survived', 'Survived'])
        axes[0].set_yticklabels(['Not Survived', 'Survived'])
        
        # Cross-Validation Confusion Matrix
        sns.heatmap(result['cv_confusion_matrix'], annot=True, fmt='d', cmap='Greens',
                   cbar_kws={'label': 'Count'}, ax=axes[1], linewidths=2, linecolor='black')
        axes[1].set_title(f'{clf_name.replace("_", " ")} - 10-Fold CV Confusion Matrix', 
                         fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Actual', fontsize=12)
        axes[1].set_xlabel('Predicted', fontsize=12)
        axes[1].set_xticklabels(['Not Survived', 'Survived'])
        axes[1].set_yticklabels(['Not Survived', 'Survived'])
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{clf_name}_confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Performance Metrics Comparison
        fig, ax = plt.subplots(figsize=(12, 7))
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        test_scores = [result['accuracy'], result['precision'], result['recall'], result['f1_score']]
        cv_scores = [result['cv_accuracy'], result['cv_precision'], result['cv_recall'], result['cv_f1_score']]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, test_scores, width, label='Test Set', 
                      color='#3498db', edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, cv_scores, width, label='10-Fold CV', 
                      color='#2ecc71', edgecolor='black', linewidth=1.5)
        
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title(f'{clf_name.replace("_", " ")} - Performance Metrics Comparison', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.1])
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{clf_name}_metrics_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Cross-Validation Scores Distribution
        fig, ax = plt.subplots(figsize=(12, 7))
        
        cv_scores = result['cv_scores']
        folds = range(1, 11)
        
        ax.plot(folds, cv_scores, marker='o', linewidth=2.5, markersize=10, 
               color='#e74c3c', label='CV Scores')
        ax.axhline(y=cv_scores.mean(), color='#2ecc71', linestyle='--', 
                  linewidth=2, label=f'Mean: {cv_scores.mean():.4f}')
        ax.fill_between(folds, cv_scores.mean() - cv_scores.std(), 
                       cv_scores.mean() + cv_scores.std(), alpha=0.2, color='#2ecc71')
        
        ax.set_xlabel('Fold Number', fontsize=12, fontweight='bold')
        ax.set_ylabel('Accuracy Score', fontsize=12, fontweight='bold')
        ax.set_title(f'{clf_name.replace("_", " ")} - 10-Fold Cross-Validation Scores', 
                    fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(folds)
        ax.set_ylim([0, 1.0])
        
        plt.tight_layout()
        plt.savefig(output_dir / f'{clf_name}_cv_scores.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Decision Tree Visualization (only for Decision Tree)
        if clf_name == 'Decision_Tree':
            fig, ax = plt.subplots(figsize=(20, 12))
            
            plot_tree(result['model'], filled=True, feature_names=self.X_train.columns,
                     class_names=['Not Survived', 'Survived'], rounded=True, 
                     fontsize=10, ax=ax)
            
            ax.set_title('Decision Tree Visualization', fontsize=16, fontweight='bold', pad=20)
            
            plt.tight_layout()
            plt.savefig(output_dir / f'{clf_name}_tree_visualization.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"  ✓ Visualizations saved to {output_dir}")
    
    def compare_algorithms(self):
        """Step 9: Compare performance of all algorithms"""
        print("\n" + "="*80)
        print("STEP 9: ALGORITHM PERFORMANCE COMPARISON")
        print("="*80)
        
        # Create comparison table
        comparison_data = []
        
        for clf_name, result in self.results.items():
            comparison_data.append({
                'Algorithm': clf_name.replace('_', ' '),
                'Accuracy': f"{result['accuracy']:.4f}",
                'Precision': f"{result['precision']:.4f}",
                'Recall': f"{result['recall']:.4f}",
                'F1-Score': f"{result['f1_score']:.4f}",
                'CV Accuracy': f"{result['cv_accuracy']:.4f}",
                'CV Precision': f"{result['cv_precision']:.4f}",
                'CV Recall': f"{result['cv_recall']:.4f}",
                'CV F1-Score': f"{result['cv_f1_score']:.4f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        print("\n" + "="*80)
        print("PERFORMANCE COMPARISON TABLE")
        print("="*80)
        print("\nTest Set Performance:")
        print(comparison_df[['Algorithm', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].to_string(index=False))
        
        print("\n10-Fold Cross-Validation Performance:")
        print(comparison_df[['Algorithm', 'CV Accuracy', 'CV Precision', 'CV Recall', 'CV F1-Score']].to_string(index=False))
        
        # Save comparison table
        comparison_df.to_csv(self.output_dirs['General'] / 'performance_comparison.csv', index=False)
        
        # Create comparison visualizations
        self._create_comparison_visualizations(comparison_df)
        
        # Determine best algorithm
        best_algo = max(self.results.items(), key=lambda x: x[1]['cv_f1_score'])
        print("\n" + "="*80)
        print(f"BEST PERFORMING ALGORITHM: {best_algo[0].replace('_', ' ').upper()}")
        print(f"  • CV F1-Score: {best_algo[1]['cv_f1_score']:.4f}")
        print(f"  • CV Accuracy: {best_algo[1]['cv_accuracy']:.4f}")
        print("="*80)
        
        return comparison_df
    
    def _create_comparison_visualizations(self, comparison_df):
        """Create comprehensive comparison visualizations"""
        
        # 1. Overall Metrics Comparison
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        algorithms = comparison_df['Algorithm'].values
        metrics_to_plot = [
            ('Accuracy', 'CV Accuracy'),
            ('Precision', 'CV Precision'),
            ('Recall', 'CV Recall'),
            ('F1-Score', 'CV F1-Score')
        ]
        
        colors = ['#3498db', '#e74c3c', '#2ecc71']
        
        for idx, (test_metric, cv_metric) in enumerate(metrics_to_plot):
            ax = axes[idx // 2, idx % 2]
            
            test_values = comparison_df[test_metric].astype(float).values
            cv_values = comparison_df[cv_metric].astype(float).values
            
            x = np.arange(len(algorithms))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, test_values, width, label='Test Set',
                          color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)
            bars2 = ax.bar(x + width/2, cv_values, width, label='10-Fold CV',
                          color=colors, edgecolor='black', linewidth=1.5, alpha=0.5, hatch='//')
            
            ax.set_ylabel('Score', fontsize=12, fontweight='bold')
            ax.set_title(f'{test_metric.split()[0]} Comparison', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(algorithms, fontsize=10)
            ax.legend(fontsize=10)
            ax.grid(axis='y', alpha=0.3)
            ax.set_ylim([0, 1.1])
            
            # Add value labels
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.3f}', ha='center', va='bottom', 
                           fontsize=8, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.output_dirs['General'] / '04_algorithms_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Radar Chart Comparison
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        N = len(categories)
        
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
        
        colors_radar = ['#3498db', '#e74c3c', '#2ecc71']
        
        for idx, algo in enumerate(algorithms):
            values = comparison_df[comparison_df['Algorithm'] == algo][
                ['CV Accuracy', 'CV Precision', 'CV Recall', 'CV F1-Score']
            ].values[0].astype(float).tolist()
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=algo, 
                   color=colors_radar[idx], markersize=8)
            ax.fill(angles, values, alpha=0.15, color=colors_radar[idx])
        
        ax.set_ylim(0, 1)
        ax.set_title('Algorithm Performance Radar Chart (10-Fold CV)', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dirs['General'] / '05_radar_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\n✓ Comparison visualizations saved successfully!")
    
    def generate_report(self):
        """Step 10: Generate comprehensive analysis report"""
        print("\n" + "="*80)
        print("STEP 10: GENERATING COMPREHENSIVE REPORT")
        print("="*80)
        
        report_path = self.output_dirs['General'] / 'ANALYSIS_REPORT.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("TITANIC DATASET CLASSIFICATION ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            
            # Dataset Overview
            f.write("1. DATASET OVERVIEW\n")
            f.write("-" * 80 + "\n")
            f.write(f"Total Records: {len(self.df)}\n")
            f.write(f"Total Features: {len(self.df.columns)}\n")
            f.write(f"Target Variable: Survived (0 = Not Survived, 1 = Survived)\n\n")
            
            survival_counts = self.df['Survived'].value_counts()
            f.write(f"Survival Distribution:\n")
            f.write(f"  - Survived: {survival_counts.get(1, 0)} ({survival_counts.get(1, 0)/len(self.df)*100:.2f}%)\n")
            f.write(f"  - Not Survived: {survival_counts.get(0, 0)} ({survival_counts.get(0, 0)/len(self.df)*100:.2f}%)\n\n")
            
            # Data Insights
            f.write("2. KEY DATA INSIGHTS\n")
            f.write("-" * 80 + "\n")
            f.write("The Titanic dataset provides information about passengers aboard the RMS Titanic,\n")
            f.write("which sank on April 15, 1912. This dataset is valuable for:\n\n")
            f.write("  • Understanding survival patterns based on passenger characteristics\n")
            f.write("  • Analyzing the impact of socio-economic status (Pclass) on survival\n")
            f.write("  • Examining gender and age-based survival rates\n")
            f.write("  • Studying family relationships and their effect on survival\n\n")
            
            f.write("Key Findings from Exploratory Analysis:\n")
            f.write(f"  • Gender Impact: Females had significantly higher survival rates\n")
            f.write(f"  • Class Impact: First-class passengers had better survival chances\n")
            f.write(f"  • Age Impact: Children had higher survival rates\n")
            f.write(f"  • Family Size: Small families (2-4 members) had better survival rates\n\n")
            
            # Methodology
            f.write("3. METHODOLOGY\n")
            f.write("-" * 80 + "\n")
            f.write("Data Preprocessing:\n")
            f.write("  • Missing value imputation (Age: median, Embarked: mode, Fare: median)\n")
            f.write("  • Feature engineering (FamilySize, IsAlone, Title extraction)\n")
            f.write("  • Categorical encoding (Sex, Embarked, Title)\n")
            f.write("  • Feature scaling (StandardScaler for K-NN and Naive Bayes)\n\n")
            
            f.write("Classification Algorithms:\n")
            f.write("  1. Naïve Bayes (Gaussian): Probabilistic classifier based on Bayes' theorem\n")
            f.write("  2. K-Nearest Neighbors (K=5): Instance-based learning algorithm\n")
            f.write("  3. Decision Tree (max_depth=5): Tree-based classifier with interpretable rules\n\n")
            
            f.write("Evaluation:\n")
            f.write("  • 10-Fold Cross-Validation for robust performance estimation\n")
            f.write("  • Train-Test Split (80-20) for final evaluation\n")
            f.write("  • Metrics: Accuracy, Precision, Recall, F1-Score\n\n")
            
            # Performance Results
            f.write("4. PERFORMANCE RESULTS\n")
            f.write("-" * 80 + "\n\n")
            
            for clf_name, result in self.results.items():
                f.write(f"{clf_name.replace('_', ' ').upper()}\n")
                f.write("-" * 40 + "\n")
                f.write(f"Test Set Performance:\n")
                f.write(f"  • Accuracy:  {result['accuracy']:.4f}\n")
                f.write(f"  • Precision: {result['precision']:.4f}\n")
                f.write(f"  • Recall:    {result['recall']:.4f}\n")
                f.write(f"  • F1-Score:  {result['f1_score']:.4f}\n\n")
                
                f.write(f"10-Fold Cross-Validation Performance:\n")
                f.write(f"  • Accuracy:  {result['cv_accuracy']:.4f} (+/- {result['cv_scores'].std() * 2:.4f})\n")
                f.write(f"  • Precision: {result['cv_precision']:.4f}\n")
                f.write(f"  • Recall:    {result['cv_recall']:.4f}\n")
                f.write(f"  • F1-Score:  {result['cv_f1_score']:.4f}\n\n")
                
                f.write(f"Confusion Matrix (Test Set):\n")
                f.write(f"  {result['confusion_matrix']}\n\n")
            
            # Algorithm Comparison
            f.write("5. ALGORITHM PERFORMANCE EXPLANATION\n")
            f.write("-" * 80 + "\n\n")
            
            f.write("NAÏVE BAYES:\n")
            f.write("Strengths:\n")
            f.write("  • Fast training and prediction\n")
            f.write("  • Works well with small datasets\n")
            f.write("  • Handles probabilistic predictions naturally\n")
            f.write("  • Less prone to overfitting\n\n")
            f.write("Weaknesses:\n")
            f.write("  • Assumes feature independence (often violated in real data)\n")
            f.write("  • May not capture complex feature interactions\n")
            f.write("  • Performance depends on distribution assumptions\n\n")
            
            f.write("K-NEAREST NEIGHBORS (K-NN):\n")
            f.write("Strengths:\n")
            f.write("  • Simple and intuitive algorithm\n")
            f.write("  • No training phase (lazy learning)\n")
            f.write("  • Can capture non-linear decision boundaries\n")
            f.write("  • Effective for local pattern recognition\n\n")
            f.write("Weaknesses:\n")
            f.write("  • Sensitive to feature scaling (addressed with StandardScaler)\n")
            f.write("  • Computationally expensive for large datasets\n")
            f.write("  • Performance depends on choice of K\n")
            f.write("  • Sensitive to irrelevant features\n\n")
            
            f.write("DECISION TREE:\n")
            f.write("Strengths:\n")
            f.write("  • Highly interpretable (can visualize decision rules)\n")
            f.write("  • Handles both numerical and categorical data\n")
            f.write("  • Captures non-linear relationships\n")
            f.write("  • No need for feature scaling\n")
            f.write("  • Provides feature importance rankings\n\n")
            f.write("Weaknesses:\n")
            f.write("  • Prone to overfitting (mitigated with max_depth=5)\n")
            f.write("  • Can create biased trees with imbalanced data\n")
            f.write("  • Small variations in data can lead to different trees\n")
            f.write("  • May not generalize well without pruning\n\n")
            
            # Best Algorithm
            best_algo = max(self.results.items(), key=lambda x: x[1]['cv_f1_score'])
            f.write("6. CONCLUSION\n")
            f.write("-" * 80 + "\n")
            f.write(f"Best Performing Algorithm: {best_algo[0].replace('_', ' ').upper()}\n")
            f.write(f"  • Cross-Validation F1-Score: {best_algo[1]['cv_f1_score']:.4f}\n")
            f.write(f"  • Cross-Validation Accuracy: {best_algo[1]['cv_accuracy']:.4f}\n\n")
            
            f.write("Overall Assessment:\n")
            f.write("All three algorithms demonstrated reasonable performance on the Titanic dataset.\n")
            f.write("The choice of algorithm depends on specific requirements:\n")
            f.write("  • For interpretability: Decision Tree\n")
            f.write("  • For speed: Naïve Bayes\n")
            f.write("  • For balanced performance: K-NN (with proper scaling)\n\n")
            
            f.write("The 10-fold cross-validation results provide more reliable performance estimates\n")
            f.write("than single train-test splits, accounting for variance in data splitting.\n\n")
            
            f.write("="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"\n✓ Comprehensive report saved to: {report_path}")
        
    def run_complete_analysis(self):
        """Execute the complete analysis pipeline"""
        print("\n" + "█"*80)
        print("█" + " "*78 + "█")
        print("█" + " "*20 + "TITANIC CLASSIFICATION ANALYSIS" + " "*27 + "█")
        print("█" + " "*78 + "█")
        print("█"*80)
        
        # Execute all steps
        self.load_dataset()
        self.explore_and_visualize()
        self.preprocess_data()
        self.train_and_evaluate_classifiers()
        self.compare_algorithms()
        self.generate_report()
        
        print("\n" + "█"*80)
        print("█" + " "*78 + "█")
        print("█" + " "*25 + "ANALYSIS COMPLETE!" + " "*32 + "█")
        print("█" + " "*78 + "█")
        print("█"*80)
        
        print("\n📁 OUTPUT SUMMARY:")
        print("="*80)
        for folder_name, folder_path in self.output_dirs.items():
            print(f"  • {folder_name}: {folder_path}")
        print("="*80)
        
        print("\n✓ All visualizations, metrics, and reports have been generated successfully!")
        print("✓ Check the respective folders for detailed results.\n")


# Main execution
if __name__ == "__main__":
    # Path to the Titanic dataset
    dataset_path = r"e:\SEMESTERS\100 CR\AI\LABS\AI JECT\Titanic-Dataset.csv"
    
    # Create analysis object and run complete analysis
    analysis = TitanicClassificationAnalysis(dataset_path)
    analysis.run_complete_analysis()
