import pandas as pd, joblib, os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

IN = 'ml/train_data_enriched.csv'  # 你生成的新数据，含下列列
# 必需列: day, slot_index, student_free_rate, lecturer_free_rate, success_count, student_pref_morning, lecturer_pref_morning, label

if not os.path.exists(IN):
    raise SystemExit("Need enriched data file: " + IN)

df = pd.read_csv(IN)

feature_cols = [
    'slot_index',
    'student_free_rate','lecturer_free_rate',
    'success_count',
    'student_pref_morning','lecturer_pref_morning'
]
# day one-hot
X = pd.concat([pd.get_dummies(df['day'], prefix='day'), df[feature_cols]], axis=1)
y = df['label']

X_train,X_val,y_train,y_val = train_test_split(X,y,test_size=0.2,random_state=42)

model = LogisticRegression(max_iter=400)
model.fit(X_train,y_train)
val_prob = model.predict_proba(X_val)[:,1]
auc = roc_auc_score(y_val,val_prob)
print("AUC:", auc)

joblib.dump({'model':model,'columns':X.columns.tolist()}, 'ml/model.joblib')
print("Saved model with columns:", X.columns.tolist())