"""
train_models.py
Trains RandomForestClassifier and IsolationForest on KDD Cup 1999 data.
Saves models, scaler, encoders, and feature list for use in the pipeline.
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────
# KDD Cup 1999 Column Names
# ─────────────────────────────────────────────────────────
KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label"
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

TOP_FEATURES = [
    "src_bytes", "dst_bytes", "duration", "count", "srv_count",
    "serror_rate", "rerror_rate", "same_srv_rate", "diff_srv_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_serror_rate", "dst_host_rerror_rate", "logged_in",
    "hot", "num_compromised", "protocol_type", "service", "flag"
]

ATTACK_CATEGORIES = {
    "normal": "normal",
    "back": "dos", "land": "dos", "neptune": "dos", "pod": "dos",
    "smurf": "dos", "teardrop": "dos", "mailbomb": "dos",
    "apache2": "dos", "processtable": "dos", "udpstorm": "dos",
    "ipsweep": "probe", "nmap": "probe", "portsweep": "probe",
    "satan": "probe", "mscan": "probe", "saint": "probe",
    "ftp_write": "r2l", "guess_passwd": "r2l", "imap": "r2l",
    "multihop": "r2l", "phf": "r2l", "spy": "r2l", "warezclient": "r2l",
    "warezmaster": "r2l", "sendmail": "r2l", "named": "r2l",
    "snmpgetattack": "r2l", "snmpguess": "r2l", "xlock": "r2l",
    "xsnoop": "r2l", "httptunnel": "r2l",
    "buffer_overflow": "u2r", "loadmodule": "u2r", "perl": "u2r",
    "rootkit": "u2r", "ps": "u2r", "sqlattack": "u2r",
    "xterm": "u2r", "worm": "u2r",
}


def generate_synthetic_kdd_data(n_samples=50000):
    """Generate synthetic KDD-like data for demo (avoids needing real download)."""
    print("[train_models] Generating synthetic KDD-style dataset...")
    np.random.seed(42)
    n = n_samples

    data = {}
    # Numeric features
    data["duration"] = np.abs(np.random.exponential(5, n)).astype(int)
    data["src_bytes"] = np.abs(np.random.exponential(5000, n)).astype(int)
    data["dst_bytes"] = np.abs(np.random.exponential(3000, n)).astype(int)
    data["land"] = np.random.choice([0, 1], n, p=[0.99, 0.01])
    data["wrong_fragment"] = np.random.choice([0, 1, 2, 3], n, p=[0.97, 0.01, 0.01, 0.01])
    data["urgent"] = np.zeros(n, dtype=int)
    data["hot"] = np.abs(np.random.poisson(0.5, n)).astype(int)
    data["num_failed_logins"] = np.random.choice([0, 1, 2], n, p=[0.97, 0.02, 0.01])
    data["logged_in"] = np.random.choice([0, 1], n, p=[0.4, 0.6])
    data["num_compromised"] = np.abs(np.random.poisson(0.1, n)).astype(int)
    data["root_shell"] = np.random.choice([0, 1], n, p=[0.99, 0.01])
    data["su_attempted"] = np.random.choice([0, 1], n, p=[0.99, 0.01])
    data["num_root"] = np.abs(np.random.poisson(0.1, n)).astype(int)
    data["num_file_creations"] = np.abs(np.random.poisson(0.1, n)).astype(int)
    data["num_shells"] = np.zeros(n, dtype=int)
    data["num_access_files"] = np.abs(np.random.poisson(0.1, n)).astype(int)
    data["num_outbound_cmds"] = np.zeros(n, dtype=int)
    data["is_host_login"] = np.zeros(n, dtype=int)
    data["is_guest_login"] = np.random.choice([0, 1], n, p=[0.98, 0.02])
    data["count"] = np.random.randint(1, 512, n)
    data["srv_count"] = np.random.randint(1, 512, n)
    data["serror_rate"] = np.random.beta(0.5, 5, n)
    data["srv_serror_rate"] = np.random.beta(0.5, 5, n)
    data["rerror_rate"] = np.random.beta(0.5, 5, n)
    data["srv_rerror_rate"] = np.random.beta(0.5, 5, n)
    data["same_srv_rate"] = np.random.beta(5, 0.5, n)
    data["diff_srv_rate"] = np.random.beta(0.5, 5, n)
    data["srv_diff_host_rate"] = np.random.beta(0.5, 5, n)
    data["dst_host_count"] = np.random.randint(1, 256, n)
    data["dst_host_srv_count"] = np.random.randint(1, 256, n)
    data["dst_host_same_srv_rate"] = np.random.beta(5, 0.5, n)
    data["dst_host_diff_srv_rate"] = np.random.beta(0.5, 5, n)
    data["dst_host_same_src_port_rate"] = np.random.beta(0.5, 5, n)
    data["dst_host_srv_diff_host_rate"] = np.random.beta(0.5, 5, n)
    data["dst_host_serror_rate"] = np.random.beta(0.5, 5, n)
    data["dst_host_srv_serror_rate"] = np.random.beta(0.5, 5, n)
    data["dst_host_rerror_rate"] = np.random.beta(0.5, 5, n)
    data["dst_host_srv_rerror_rate"] = np.random.beta(0.5, 5, n)

    # Categorical
    data["protocol_type"] = np.random.choice(["tcp", "udp", "icmp"], n, p=[0.6, 0.3, 0.1])
    data["service"] = np.random.choice(
        ["http", "ftp", "smtp", "ssh", "dns", "ftp_data", "other"], n,
        p=[0.35, 0.1, 0.1, 0.1, 0.1, 0.1, 0.15]
    )
    data["flag"] = np.random.choice(
        ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"], n,
        p=[0.6, 0.15, 0.1, 0.05, 0.05, 0.05]
    )

    # Labels: 70% normal, rest attacks
    attack_types = ["normal"] * 70 + ["neptune"] * 12 + ["smurf"] * 5 + \
                   ["portsweep"] * 4 + ["ipsweep"] * 3 + ["satan"] * 2 + \
                   ["back"] * 2 + ["buffer_overflow"] * 1 + ["rootkit"] * 1
    data["label"] = np.random.choice(attack_types, n)

    # Make attack traffic look different
    attack_mask = np.array(data["label"]) != "normal"
    data["src_bytes"] = np.array(data["src_bytes"], dtype=float)
    data["serror_rate"] = np.array(data["serror_rate"], dtype=float)
    data["count"] = np.array(data["count"], dtype=float)
    data["src_bytes"][attack_mask] *= np.random.uniform(10, 100, attack_mask.sum())
    data["serror_rate"][attack_mask] = np.random.beta(5, 1, attack_mask.sum())
    data["count"][attack_mask] = np.random.randint(200, 512, attack_mask.sum())

    df = pd.DataFrame(data)
    return df


def load_or_generate_data():
    """Try to load real KDD data, fallback to synthetic."""
    kdd_files = [
        "kddcup.data_10_percent.gz",
        "kddcup.data_10_percent",
        "kddcup.data.gz",
        "kddcup.data",
    ]
    for f in kdd_files:
        if os.path.exists(f):
            print(f"[train_models] Loading real KDD data from {f}")
            df = pd.read_csv(f, names=KDD_COLUMNS, header=None)
            df["label"] = df["label"].str.replace(".", "", regex=False)
            return df
    return generate_synthetic_kdd_data()


def preprocess(df, encoders=None, scaler=None, fit=True):
    """Label encode categoricals, scale numerics, select top features."""
    df = df.copy()

    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = df[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0
            )

    # Select features available in our TOP_FEATURES list
    available = [f for f in TOP_FEATURES if f in df.columns]
    X = df[available].astype(float)

    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    return X_scaled, encoders, scaler, available


def binary_label(label):
    cat = ATTACK_CATEGORIES.get(label.lower(), "attack")
    return 0 if cat == "normal" else 1


def train():
    os.makedirs("models", exist_ok=True)

    df = load_or_generate_data()
    print(f"[train_models] Dataset shape: {df.shape}")
    print(f"[train_models] Label distribution:\n{df['label'].value_counts().head(10)}")

    # Save a sample for streaming demo
    demo_sample = df.sample(min(5000, len(df)), random_state=42)
    demo_sample.to_csv("models/demo_data.csv", index=False)
    print("[train_models] Saved demo_data.csv (5000 rows)")

    # Encode and scale
    X_scaled, encoders, scaler, feature_names = preprocess(df.drop("label", axis=1), fit=True)
    y_binary = df["label"].apply(binary_label).values
    y_labels = df["label"].values

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    # ── Random Forest (supervised) ──────────────────────────────────
    print("[train_models] Training RandomForestClassifier...")
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=20, n_jobs=-1,
        class_weight="balanced", random_state=42
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    print(f"[train_models] RF Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Attack"]))

    # ── Isolation Forest (unsupervised) ────────────────────────────
    print("[train_models] Training IsolationForest...")
    # Train only on normal traffic for better anomaly detection
    normal_mask = y_binary == 0
    X_normal = X_scaled[normal_mask]
    iso = IsolationForest(
        n_estimators=200, contamination=0.1,
        random_state=42, n_jobs=-1
    )
    iso.fit(X_normal)

    # Save everything
    joblib.dump(rf, "models/random_forest.pkl")
    joblib.dump(iso, "models/isolation_forest.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoders, "models/encoders.pkl")
    joblib.dump(feature_names, "models/feature_names.pkl")
    joblib.dump(ATTACK_CATEGORIES, "models/attack_categories.pkl")

    print("\n[train_models] ✅ All models and artifacts saved to ./models/")
    return rf, iso, scaler, encoders, feature_names


if __name__ == "__main__":
    train()
