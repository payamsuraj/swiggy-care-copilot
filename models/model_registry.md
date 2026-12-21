# Model Registry

## Refund risk model v1

- Training date: 2026-12-21
- Algorithm: Logistic Regression
- Training dataset: data/processed/orders_model.csv
- Training rows: 3200
- Test rows: 800
- Feature count: 40
- Random seed: 42
- Threshold: 0.50
- CV ROC-AUC: 0.7624
- CV standard deviation: 0.0248
- Test accuracy: 0.9137
- Test precision: 0.9000
- Test recall: 0.2118
- Test F1: 0.3429
- Test ROC-AUC: 0.7912
- Artifact: models/model_v1.pkl
- Status: Untuned baseline

### Model parameters

```text
{'memory': None, 'steps': [('scaler', StandardScaler()), ('classifier', LogisticRegression(max_iter=2000, penalty='l2', random_state=42))], 'transform_input': None, 'verbose': False, 'scaler': StandardScaler(), 'classifier': LogisticRegression(max_iter=2000, penalty='l2', random_state=42), 'scaler__copy': True, 'scaler__with_mean': True, 'scaler__with_std': True, 'classifier__C': 1.0, 'classifier__class_weight': None, 'classifier__dual': False, 'classifier__fit_intercept': True, 'classifier__intercept_scaling': 1, 'classifier__l1_ratio': 0.0, 'classifier__max_iter': 2000, 'classifier__n_jobs': None, 'classifier__penalty': 'l2', 'classifier__random_state': 42, 'classifier__solver': 'lbfgs', 'classifier__tol': 0.0001, 'classifier__verbose': 0, 'classifier__warm_start': False}
```

<!-- VERSION_2_START -->
## Refund risk model v2

- Training date: 2026-12-21
- Algorithm: XGBoost (tuned)
- Dataset: data/processed/orders_model.csv
- Training rows: 3200
- Test rows: 800
- Feature count: 40
- Random seed: 42
- Threshold: 0.2
- CV ROC-AUC: 0.7663
- CV standard deviation: 0.0294
- Test cost: INR 6540
- Artifact: models/model_v2.pkl
- Status: Selected champion

### Test metrics

- Accuracy: 0.88375
- Precision: 0.45
- Recall: 0.4235294117647059
- F1: 0.43636363636363634
- ROC_AUC: 0.7878733031674208
- TN: 671
- FP: 44
- FN: 49
- TP: 36

### Model parameters

```text
{'objective': 'binary:logistic', 'base_score': None, 'booster': None, 'callbacks': None, 'colsample_bylevel': None, 'colsample_bynode': None, 'colsample_bytree': 0.7, 'device': None, 'early_stopping_rounds': None, 'enable_categorical': False, 'eval_metric': 'logloss', 'feature_types': None, 'feature_weights': None, 'gamma': None, 'grow_policy': None, 'importance_type': None, 'interaction_constraints': None, 'learning_rate': 0.01, 'max_bin': None, 'max_cat_threshold': None, 'max_cat_to_onehot': None, 'max_delta_step': None, 'max_depth': 4, 'max_leaves': None, 'min_child_weight': 3, 'missing': nan, 'monotone_constraints': None, 'multi_strategy': None, 'n_estimators': 150, 'n_jobs': 2, 'num_parallel_tree': None, 'random_state': 42, 'reg_alpha': None, 'reg_lambda': None, 'sampling_method': None, 'scale_pos_weight': None, 'subsample': 0.7, 'tree_method': 'hist', 'validate_parameters': None, 'verbosity': 0}
```

<!-- VERSION_2_END -->
