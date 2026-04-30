# 라이브러리 및 데이터 불러오기

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.datasets import load_wine

from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt

wine = load_wine()

# feature로 사용할 데이터에서는 'target' 컬럼을 drop합니다.
# target은 'target' 컬럼만을 대상으로 합니다.
# X, y 데이터를 test size는 0.2, random_state 값은 42로 하여 train 데이터와 test 데이터로 분할합니다.

''' 코드 작성 바랍니다 '''

X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = pd.Series(wine.target)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(random_state=42)

param_grid_dt = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2,3,4,5],
    'min_samples_split': [2,5,10],
    'min_samples_leaf': [1, 2, 4]
}

grid_dt = GridSearchCV(dt, param_grid_dt, cv=5, scoring='accuracy')
grid_dt.fit(X_train, y_train)

best_dt = grid_dt.best_estimator_

print("Best Hyper-parameter", grid_dt.best_params_)
print("Best Score", grid_dt.best_score_)

importances = best_dt.feature_importances_
features = X.columns

plt.figure(figsize=(12,6))
plt.bar(features, importances)
plt.xticks(rotation=30, ha='right')
plt.title("Feature Importance")
plt.xlabel("Feature")
plt.ylabel("importances")
plt.show()

from xgboost import XGBClassifier

xgb = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss')

param_grid_xgb = {
    'max_depth': [3, 5, 7, 9, 15],
    'learning_rate': [0.1, 0.01, 0.001],
    'n_estimators': [50, 100, 200, 300]
}

grid_xgb = GridSearchCV(xgb, param_grid_xgb, cv=5, scoring='accuracy')
grid_xgb.fit(X_train, y_train)

best_xgb = grid_xgb.best_estimator_

print("Best parameters:", grid_xgb.best_params_)
print("Best accuracy:", grid_xgb.best_score_)

# feature importance
importances = best_xgb.feature_importances_
features = X.columns

plt.figure(figsize=(12,6))
plt.bar(features, importances)
plt.xticks(rotation=30, ha='right')
plt.title("Feature Importance")
plt.xlabel("Feature")
plt.ylabel("importance")
plt.show()
