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
