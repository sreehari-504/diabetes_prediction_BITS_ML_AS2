from xgboost import XGBClassifier

xgb_classifier_model = XGBClassifier(use_label_encoder=False,
                              eval_metric='logloss',
                              random_state=42)