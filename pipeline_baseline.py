
import os
import glob
import numpy as np
import librosa

from collections import defaultdict
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier


# ============================================================
# SETTINGS
# ============================================================

START_TIME = 1.5
END_TIME = 11.5

# Outer segmentation
WINDOW = 0.5
HOP = 0.25

# Inner framing
FRAME_LENGTH = 2048
FRAME_HOP = 512

FEATURE_NAMES = ["RMS", "Peak-to-Peak", "Variance"]

N_FRAMES = 1 + int(np.floor(WINDOW * 48000 / FRAME_HOP))
EXPECTED_FEATURE_DIM = N_FRAMES * len(FEATURE_NAMES)

RANDOM_STATE = 42
N_SPLITS = 5


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_windows(file_path):
    y, sr = librosa.load(file_path, sr=None, mono=True)

    start_sample = int(START_TIME * sr)
    end_sample = int(END_TIME * sr)
    y = y[start_sample:end_sample]

    win_len = int(WINDOW * sr)
    hop_len = int(HOP * sr)

    feature_vectors = []

    for i in range(0, len(y) - win_len + 1, hop_len):
        seg = y[i:i + win_len]

        # Zero-padding to match center=True framing
        pad = FRAME_LENGTH // 2
        seg_padded = np.pad(
            seg, (pad, pad), mode="constant"
        )

        features = []

        for j in range(
            0,
            len(seg_padded) - FRAME_LENGTH + 1,
            FRAME_HOP
        ):
            frame = seg_padded[j:j + FRAME_LENGTH]

            rms = np.sqrt(np.mean(frame ** 2))
            peak_to_peak = np.ptp(frame)
            variance = np.var(frame)

            features.extend([rms, peak_to_peak, variance])

        feature_vectors.append(features)

    return np.asarray(feature_vectors, dtype=float)


# ============================================================
# FILE PARSING
# ============================================================

def parse_filename(fp):
    name = os.path.basename(fp).replace(".wav", "")
    parts = name.split("_")

    needle = parts[3]
    material = parts[4]
    speed = int(parts[5])

    return needle, material, speed


# ============================================================
# FILE-LEVEL TRAIN / TEST SPLIT (4/1)
# ============================================================

files = glob.glob("*.wav")
groups = defaultdict(list)

for f in files:
    needle, material, speed = parse_filename(f)
    groups[(material, speed, needle)].append(f)

train_files = []
test_files = []

rng = np.random.RandomState(RANDOM_STATE)

for key, f_list in groups.items():
    f_list = np.array(f_list)
    rng.shuffle(f_list)

    # 5 files -> 4 train / 1 test
    train_files.extend(f_list[:4])
    test_files.extend(f_list[4:5])

print(f"\nTrain files: {len(train_files)}")
print(f"Test files: {len(test_files)}")


# ============================================================
# BUILD DATASET
# Each window retains its source filename as its CV group
# ============================================================

X_train_list, y_train_list, train_group_list = [], [], []
X_test_list, y_test_list = [], []

for f in train_files:
    needle, material, speed = parse_filename(f)
    label = 1 if needle == "blunt" else 0

    windows = extract_windows(f)

    X_train_list.append(windows)
    y_train_list.extend([label] * len(windows))
    train_group_list.extend([f] * len(windows))

for f in test_files:
    needle, material, speed = parse_filename(f)
    label = 1 if needle == "blunt" else 0

    windows = extract_windows(f)

    X_test_list.append(windows)
    y_test_list.extend([label] * len(windows))

X_train = np.vstack(X_train_list)
X_test = np.vstack(X_test_list)

y_train = np.asarray(y_train_list)
y_test = np.asarray(y_test_list)

train_groups = np.asarray(train_group_list)

print("\nDataset summary")
print(f"Train files: {len(train_files)}")
print(f"Test files: {len(test_files)}")
print(f"Train windows: {len(X_train)}")
print(f"Test windows: {len(X_test)}")
print(f"Feature vector dimension: {X_train.shape[1]}")

assert X_train.shape[1] == EXPECTED_FEATURE_DIM, (
    f"Expected {EXPECTED_FEATURE_DIM} features, "
    f"got {X_train.shape[1]}. Check sample rate and framing."
)



# ============================================================
# HYPERPARAMETER CANDIDATES
# ============================================================

models = {}

# -------------------------
# SVM: 6 candidates
# -------------------------
for C in [0.01, 0.1, 1, 10, 100, 1000]:
    models[f"SVM_C{C}"] = Pipeline([
        #("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=C))
    ])

# -------------------------
# KNN: 6 candidates
# -------------------------
for k in [1, 3, 5, 7, 9, 11]:
    models[f"KNN_{k}"] = Pipeline([
        #("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=k))
    ])

# -------------------------
# Random Forest: 20 candidates
# -------------------------
for n_estimators in [100, 200, 300, 500, 800]:
    for max_depth in [None, 10, 20, 30]:
        depth_name = "NONE" if max_depth is None else str(max_depth)

        name = f"RF_{n_estimators}_{depth_name}"

        models[name] = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )

# -------------------------
# XGBoost: 27 candidates
# -------------------------
for learning_rate in [0.1, 0.2, 0.3]:
    for n_estimators in [100, 200, 300]:
        for max_depth in [3, 6, 10]:

            name = (
                f"XGB_{learning_rate}_"
                f"{n_estimators}_{max_depth}"
            )

            models[name] = XGBClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=0.8,
                random_state=42,
                eval_metric="logloss",
                n_jobs=-1
            )


# ============================================================
# 5-FOLD FILE-LEVEL CROSS-VALIDATION
# ============================================================

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# All candidates use the same fold assignments
cv_splits = list(
    cv.split(X_train, y_train, groups=train_groups)
)

# Check fold sizes and file-level separation
print("\nCV fold information")

for fold_idx, (train_idx, val_idx) in enumerate(cv_splits, start=1):
    fold_train_files = set(train_groups[train_idx])
    fold_val_files = set(train_groups[val_idx])

    assert fold_train_files.isdisjoint(fold_val_files)

    print(
        f"Fold {fold_idx}: "
        f"Train files = {len(fold_train_files)}, "
        f"Validation files = {len(fold_val_files)}, "
        f"Train windows = {len(train_idx)}, "
        f"Validation windows = {len(val_idx)}"
    )


# ============================================================
# EVALUATE ALL HYPERPARAMETER CANDIDATES
# ============================================================

cv_results = {}

print("\nHyperparameter tuning")

for name, model in models.items():
    fold_accuracies = []

    for train_idx, val_idx in cv_splits:
        X_fold_train = X_train[train_idx]
        y_fold_train = y_train[train_idx]

        X_fold_val = X_train[val_idx]
        y_fold_val = y_train[val_idx]

        model.fit(X_fold_train, y_fold_train)

        val_pred = model.predict(X_fold_val)
        fold_acc = accuracy_score(y_fold_val, val_pred)

        fold_accuracies.append(fold_acc)

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies, ddof=1)

    cv_results[name] = {
        "model": model,
        "mean_acc": mean_acc,
        "std_acc": std_acc,
        "fold_acc": fold_accuracies
    }

    print(
        f"{name:20s} "
        f"CV Accuracy = {mean_acc:.4f} "
        f"+/- {std_acc:.4f}"
    )


# ============================================================
# SELECT BEST HYPERPARAMETER FOR EACH CLASSIFIER
# ============================================================

best_by_family = {}

for family in ["SVM", "KNN", "RF", "XGB"]:
    family_candidates = {
        name: result
        for name, result in cv_results.items()
        if name.startswith(family)
    }

    best_name = max(
        family_candidates,
        key=lambda name: family_candidates[name]["mean_acc"]
    )

    best_by_family[family] = best_name

print("\nBest hyperparameters by classifier")

for family, name in best_by_family.items():
    result = cv_results[name]

    print(
        f"{family}: {name} | "
        f"Mean CV Accuracy = {result['mean_acc']:.4f} "
        f"+/- {result['std_acc']:.4f}"
    )


# ============================================================
# FINAL TRAINING AND HELD-OUT TEST EVALUATION
# ============================================================

print("\nFinal test evaluation")

for family, best_name in best_by_family.items():
    model = cv_results[best_name]["model"]

    # Retrain on all training windows
    model.fit(X_train, y_train)

    # Evaluate once on held-out test files
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)

    print(
        f"{family:5s} | "
        f"Best = {best_name:20s} | "
        f"CV Accuracy = "
        f"{cv_results[best_name]['mean_acc']:.4f} | "
        f"Test Accuracy = {test_acc:.4f}"
    )
