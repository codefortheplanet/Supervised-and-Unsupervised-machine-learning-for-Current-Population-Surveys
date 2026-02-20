# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 15:57:58 2026

@author: Feng
"""
import os
import pickle
from sklearn.model_selection import RandomizedSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, roc_auc_score
from scipy.stats import randint, uniform
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt

def xgboostmodel(X_train_filtered, X_test_filtered, y_train, y_test, w_train, w_test, path):    
    param_dist = {
        'max_depth': randint(3, 10),
        'n_estimators': randint(100, 500),
        'learning_rate': uniform(0.01, 0.3),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'min_child_weight': randint(1, 10),
        'scale_pos_weight': [len(y_train[y_train==0]) / len(y_train[y_train==1])]
    }
    
    model_xgb = xgb.XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        tree_method='hist'          # fastest method
    )
    
    search = RandomizedSearchCV(
        model_xgb,
        param_distributions=param_dist,
        n_iter=20,                  # try 20 random combinations
        scoring='roc_auc',
        cv=3,                       # 3-fold CV (faster than 5)
        random_state=42,
        n_jobs=-1,                  # use all CPU cores
        verbose=1
    )
    
    search.fit(X_train_filtered, y_train, sample_weight=w_train)
    
    # Use best model directly
    best_model = search.best_estimator_
    
    calibrated_xgb = CalibratedClassifierCV(best_model, cv=3, method='isotonic')
    calibrated_xgb.fit(X_train_filtered, y_train, sample_weight=w_train)
    
    pickle.dump(calibrated_xgb, open(os.path.join(path, 'model_xgboost.pkl'), 'wb'))
    
    y_pred_prob = calibrated_xgb.predict_proba(X_test_filtered)[:, 1]
    
    # Binary cross-entropy (log loss)
    bce = log_loss(y_test, y_pred_prob, sample_weight=w_test)
    print(f"Binary Cross-Entropy (Log Loss) for LASSO regression: {bce:.4f}")
    
    # For context, compare with other metrics
    auc = roc_auc_score(y_test, y_pred_prob, sample_weight=w_test)
    print(f"AUC for LASSO regression: {auc:.4f}")
    
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X_test_filtered)
    
    # Get top 20 feature names
    importance = pd.DataFrame({
        'feature': X_train_filtered.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    importance.to_csv(os.path.join(path, 'xgboost_shap_importance.csv'))
    
    plt.figure(figsize=(12, 10))
    shap.summary_plot(shap_values, X_test_filtered, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(path, 'SHAP Importance.png'), bbox_inches='tight', dpi=150) 
    plt.close()