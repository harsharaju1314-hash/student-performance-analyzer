"""
analyze.py
End-to-end data science pipeline:
  1. Exploratory Data Analysis (EDA)
  2. Feature Engineering
  3. Model Training  — Logistic Regression, Random Forest, Gradient Boosting
  4. Evaluation      — Accuracy, ROC-AUC, Classification Report, Confusion Matrix
  5. Feature Importance
  6. Prediction function for new students
All plots are saved to outputs/
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing    import StandardScaler, LabelEncoder
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics          import (accuracy_score, roc_auc_score, classification_report,
                                       confusion_matrix, ConfusionMatrixDisplay)
from sklearn.pipeline         import Pipeline
import joblib

warnings.filterwarnings('ignore')
os.makedirs('outputs', exist_ok=True)

PALETTE = ['#185FA5', '#639922', '#BA7517', '#A32D2D', '#534AB7']
sns.set_theme(style='whitegrid', palette=PALETTE)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 150})

# ── 1. Load Data ─────────────────────────────────────────────────────────────
print("=" * 60)
print("  STUDENT PERFORMANCE ANALYZER — PIPELINE")
print("=" * 60)

df = pd.read_csv('data/students.csv')
print(f"\n[DATA]  Shape: {df.shape}")
print(df.dtypes)
print("\nFirst 5 rows:")
print(df.head())
print("\nBasic stats:")
print(df.describe().round(2))
print(f"\nMissing values: {df.isnull().sum().sum()}")

# ── 2. EDA — Distribution plots ──────────────────────────────────────────────
print("\n[EDA]  Generating distribution plots...")

fig, axes = plt.subplots(3, 3, figsize=(15, 11))
fig.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.01)
num_cols = ['study_hours_day','attendance_pct','prev_gpa',
            'sleep_hours','assignments_done','stress_level',
            'internet_hours_day','final_grade']
colors = PALETTE * 2
for ax, col, c in zip(axes.flat, num_cols, colors):
    ax.hist(df[col], bins=30, color=c, alpha=0.8, edgecolor='white', linewidth=0.5)
    ax.set_title(col.replace('_', ' ').title(), fontsize=11, fontweight='bold')
    ax.set_xlabel('Value'); ax.set_ylabel('Count')
axes.flat[-1].set_visible(False)
plt.tight_layout()
plt.savefig('outputs/1_feature_distributions.png', bbox_inches='tight')
plt.close()

# ── 3. EDA — Correlation heatmap ─────────────────────────────────────────────
print("[EDA]  Generating correlation heatmap...")
num_df = df[['study_hours_day','attendance_pct','prev_gpa','sleep_hours',
             'assignments_done','stress_level','internet_hours_day',
             'part_time_job','tutoring','scholarship','final_grade']].copy()
corr = num_df.corr()

fig, ax = plt.subplots(figsize=(11, 9))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, square=True, linewidths=0.5, ax=ax,
            cbar_kws={'shrink': .8})
ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold', pad=12)
plt.tight_layout()
plt.savefig('outputs/2_correlation_heatmap.png', bbox_inches='tight')
plt.close()

# ── 4. EDA — Grade by department & gender ────────────────────────────────────
print("[EDA]  Generating department/gender analysis plots...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

dept_avg = df.groupby('department')['final_grade'].mean().sort_values(ascending=False)
bars = axes[0].bar(dept_avg.index, dept_avg.values, color=PALETTE, edgecolor='white', linewidth=0.5)
axes[0].set_title('Average Final Grade by Department', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Average Grade')
axes[0].set_ylim(0, 100)
for bar in bars:
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9)
axes[0].tick_params(axis='x', rotation=15)

gender_grade = df.groupby('gender')['final_grade'].mean().sort_values(ascending=False)
axes[1].bar(gender_grade.index, gender_grade.values,
            color=[PALETTE[0], PALETTE[1], PALETTE[2]], edgecolor='white')
axes[1].set_title('Average Final Grade by Gender', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Average Grade')
axes[1].set_ylim(0, 100)
for i, (g, v) in enumerate(gender_grade.items()):
    axes[1].text(i, v + 0.5, f'{v:.1f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('outputs/3_dept_gender_analysis.png', bbox_inches='tight')
plt.close()

# ── 5. EDA — Study hours vs grade scatter ────────────────────────────────────
print("[EDA]  Generating scatter plots...")
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].scatter(df['study_hours_day'], df['final_grade'],
                alpha=0.4, color=PALETTE[0], s=18, edgecolors='none')
m, b = np.polyfit(df['study_hours_day'], df['final_grade'], 1)
x_line = np.linspace(df['study_hours_day'].min(), df['study_hours_day'].max(), 200)
axes[0].plot(x_line, m * x_line + b, color=PALETTE[3], linewidth=2, label=f'y={m:.1f}x+{b:.1f}')
axes[0].set_title('Study Hours vs Final Grade', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Study Hours / Day'); axes[0].set_ylabel('Final Grade')
axes[0].legend()

axes[1].scatter(df['attendance_pct'], df['final_grade'],
                alpha=0.4, color=PALETTE[2], s=18, edgecolors='none')
m2, b2 = np.polyfit(df['attendance_pct'], df['final_grade'], 1)
x2 = np.linspace(df['attendance_pct'].min(), df['attendance_pct'].max(), 200)
axes[1].plot(x2, m2 * x2 + b2, color=PALETTE[3], linewidth=2, label=f'y={m2:.2f}x+{b2:.1f}')
axes[1].set_title('Attendance % vs Final Grade', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Attendance (%)'); axes[1].set_ylabel('Final Grade')
axes[1].legend()

plt.tight_layout()
plt.savefig('outputs/4_scatter_analysis.png', bbox_inches='tight')
plt.close()

# ── 6. Feature Engineering ───────────────────────────────────────────────────
print("\n[FEATURE ENGINEERING]  Building feature matrix...")
df_enc = df.copy()
le = LabelEncoder()
df_enc['gender_enc']     = le.fit_transform(df_enc['gender'])
df_enc['dept_enc']       = le.fit_transform(df_enc['department'])

feature_cols = [
    'study_hours_day', 'attendance_pct', 'prev_gpa', 'sleep_hours',
    'assignments_done', 'stress_level', 'internet_hours_day',
    'part_time_job', 'tutoring', 'scholarship',
    'gender_enc', 'dept_enc'
]
X = df_enc[feature_cols]
y = df_enc['pass_fail']

print(f"  Features: {X.shape[1]}   |   Samples: {X.shape[0]}")
print(f"  Class balance — Pass: {y.mean()*100:.1f}%  |  Fail: {(1-y.mean())*100:.1f}%")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"  Train: {len(X_train)}   Test: {len(X_test)}")

# ── 7. Train Models ──────────────────────────────────────────────────────────
print("\n[MODELS]  Training 3 classifiers...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ]),
    'Random Forest': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(n_estimators=200, max_depth=10,
                                        random_state=42, n_jobs=-1))
    ]),
    'Gradient Boosting': Pipeline([
        ('scaler', StandardScaler()),
        ('clf', GradientBoostingClassifier(n_estimators=150, learning_rate=0.08,
                                            max_depth=4, random_state=42))
    ]),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    results[name] = {
        'model':    model,
        'accuracy': accuracy_score(y_test, y_pred),
        'roc_auc':  roc_auc_score(y_test, y_proba),
        'cv_mean':  cv_scores.mean(),
        'cv_std':   cv_scores.std(),
        'y_pred':   y_pred,
        'y_proba':  y_proba,
    }
    print(f"  {name:<25}  Acc={results[name]['accuracy']:.3f}  "
          f"ROC-AUC={results[name]['roc_auc']:.3f}  "
          f"CV={results[name]['cv_mean']:.3f}±{results[name]['cv_std']:.3f}")

best_name = max(results, key=lambda k: results[k]['roc_auc'])
best      = results[best_name]
print(f"\n  Best model: {best_name}  (ROC-AUC={best['roc_auc']:.3f})")

# ── 8. Model Comparison Plot ─────────────────────────────────────────────────
print("\n[PLOTS]  Generating model comparison chart...")
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle('Model Performance Comparison', fontsize=14, fontweight='bold')

names  = list(results.keys())
colors = [PALETTE[0], PALETTE[1], PALETTE[2]]

accs   = [results[n]['accuracy'] for n in names]
aucs   = [results[n]['roc_auc']  for n in names]
cv_m   = [results[n]['cv_mean']  for n in names]
cv_s   = [results[n]['cv_std']   for n in names]

for ax, vals, errs, title, ylabel in [
    (axes[0], accs,  [0]*3,  'Test Accuracy', 'Accuracy'),
    (axes[1], aucs,  [0]*3,  'ROC-AUC Score', 'AUC'),
    (axes[2], cv_m,  cv_s,   '5-Fold CV Accuracy', 'CV Accuracy'),
]:
    bars = ax.bar(names, vals, color=colors, edgecolor='white',
                  yerr=errs, capsize=5, error_kw={'linewidth':1.5})
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylabel(ylabel); ax.set_ylim(0.5, 1.05)
    ax.tick_params(axis='x', rotation=12)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{v:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/5_model_comparison.png', bbox_inches='tight')
plt.close()

# ── 9. Confusion Matrix ──────────────────────────────────────────────────────
print("[PLOTS]  Generating confusion matrix...")
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
fig.suptitle('Confusion Matrices (Test Set)', fontsize=13, fontweight='bold')
for ax, name in zip(axes, names):
    cm = confusion_matrix(y_test, results[name]['y_pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['Fail', 'Pass'])
    disp.plot(ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(name, fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/6_confusion_matrices.png', bbox_inches='tight')
plt.close()

# ── 10. Feature Importance ───────────────────────────────────────────────────
print("[PLOTS]  Generating feature importance chart...")
rf_clf = results['Random Forest']['model'].named_steps['clf']
importances = pd.Series(rf_clf.feature_importances_, index=feature_cols).sort_values()

fig, ax = plt.subplots(figsize=(9, 6))
colors_fi = [PALETTE[0] if v > importances.median() else PALETTE[2] for v in importances]
bars = ax.barh(importances.index, importances.values, color=colors_fi,
               edgecolor='white', linewidth=0.5)
ax.set_title('Feature Importance (Random Forest)', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
for bar in bars:
    w = bar.get_width()
    ax.text(w + 0.002, bar.get_y() + bar.get_height()/2,
            f'{w:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('outputs/7_feature_importance.png', bbox_inches='tight')
plt.close()

# ── 11. Classification Report ────────────────────────────────────────────────
print(f"\n[REPORT]  Best Model: {best_name}")
print("-" * 40)
print(classification_report(y_test, best['y_pred'], target_names=['Fail', 'Pass']))

# ── 12. Save Best Model ──────────────────────────────────────────────────────
joblib.dump(best['model'], 'outputs/best_model.pkl')
print("\n[SAVED]  Best model → outputs/best_model.pkl")

# ── 13. Predict new student ──────────────────────────────────────────────────
def predict_student(study_h=6, attendance=80, gpa=7.0, sleep=7,
                    assignments=80, stress=5, internet=2,
                    part_time=0, tutoring_=1, scholarship_=0,
                    gender='Male', dept='Computer Science'):
    model = joblib.load('outputs/best_model.pkl')
    g_map = {'Male': 0, 'Female': 1, 'Other': 2}
    d_map = {'Arts': 0, 'Business': 1, 'Computer Science': 2, 'Engineering': 3, 'Sciences': 4}
    inp = pd.DataFrame([{
        'study_hours_day': study_h, 'attendance_pct': attendance,
        'prev_gpa': gpa, 'sleep_hours': sleep,
        'assignments_done': assignments, 'stress_level': stress,
        'internet_hours_day': internet, 'part_time_job': part_time,
        'tutoring': tutoring_, 'scholarship': scholarship_,
        'gender_enc': g_map.get(gender, 0), 'dept_enc': d_map.get(dept, 2)
    }])
    prob = model.predict_proba(inp)[0][1]
    pred = model.predict(inp)[0]
    print(f"\n  Student Profile → Pass Probability: {prob*100:.1f}%  |  Prediction: {'PASS ✓' if pred else 'FAIL ✗'}")
    return prob, pred

print("\n[DEMO]  Predicting for a sample student...")
predict_student(study_h=7, attendance=85, gpa=7.5, stress=4, tutoring_=1)
predict_student(study_h=2, attendance=45, gpa=4.0, stress=9, part_time=1)

print("\n" + "=" * 60)
print("  Pipeline complete! All charts saved to outputs/")
print("=" * 60)
