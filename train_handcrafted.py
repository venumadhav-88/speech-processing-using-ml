import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from extract_handcrafted import extract_handcrafted

def load_split(path):
    X, y = [], []
    for label, cls in [(0, "Control"), (1, "Dysarthric")]:
        cls_path = os.path.join(path, cls)
        if not os.path.exists(cls_path):
            continue
        for f in os.listdir(cls_path):
            if f.endswith(".wav"):
                feats = extract_handcrafted(os.path.join(cls_path, f))
                X.append(feats)
                y.append(label)
    return np.array(X), np.array(y)

def train_one_fold(task, fold):
    base = f"data/{task}/fold{fold}"

    X_train, y_train = load_split(f"{base}/train")
    X_test, y_test = load_split(f"{base}/test")

    if len(X_train) == 0 or len(X_test) == 0:
        return None

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Control", "Dysarthric"],
        output_dict=True,
        zero_division=0
    )

    if "Dysarthric" not in report:
        return None

    return {
        "accuracy": report["accuracy"],
        "recall": report["Dysarthric"]["recall"],
        "f1": report["Dysarthric"]["f1-score"],
        "roc_auc": roc_auc_score(y_test, y_prob)
    }
