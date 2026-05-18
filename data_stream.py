"""
data_stream.py
Simulates real-time network traffic using KDD Cup 1999 dataset.
Streams row-by-row like live packets with simulated IP addresses.
"""

import time
import random
import numpy as np
import pandas as pd
from typing import Generator, Dict, Any


# ─────────────────────────────────────────────────────────
# IP Pool (simulated source/destination IPs)
# ─────────────────────────────────────────────────────────
INTERNAL_IPS = [f"192.168.1.{i}" for i in range(10, 50)]
EXTERNAL_IPS = [f"10.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}" for _ in range(100)]
SUSPICIOUS_IPS = [f"172.16.{random.randint(0,50)}.{random.randint(1,254)}" for _ in range(20)]

ALL_SOURCE_IPS = EXTERNAL_IPS + SUSPICIOUS_IPS * 3  # suspicious IPs appear more often
ALL_DEST_IPS = INTERNAL_IPS


def _assign_ips(row: pd.Series, ip_registry: Dict[str, str]) -> tuple:
    """Deterministically assign IPs based on row index to simulate repeat attackers."""
    # Use a hash of certain fields so same traffic pattern → same IP
    fingerprint = hash((
        str(row.get("protocol_type", "")),
        int(row.get("src_bytes", 0)) // 10000,
        int(row.get("count", 0)) // 50,
    )) % len(ALL_SOURCE_IPS)

    src_ip = ALL_SOURCE_IPS[fingerprint]
    dst_ip = random.choice(ALL_DEST_IPS)
    return src_ip, dst_ip


def stream_from_csv(
    csv_path: str,
    delay: float = 0.05,
    loop: bool = True,
    inject_attacks: bool = True,
) -> Generator[Dict[str, Any], None, None]:
    """
    Stream rows from saved demo CSV, yielding one 'packet' at a time.
    Adds simulated source/destination IPs and timestamp.
    """
    ip_registry = {}

    while True:
        df = pd.read_csv(csv_path)

        # Optionally inject burst attacks mid-stream for dramatic demo
        if inject_attacks:
            df = _inject_attack_bursts(df)

        df = df.sample(frac=1, random_state=random.randint(0, 9999)).reset_index(drop=True)

        for idx, row in df.iterrows():
            src_ip, dst_ip = _assign_ips(row, ip_registry)
            packet = row.to_dict()
            packet["src_ip"] = src_ip
            packet["dst_ip"] = dst_ip
            packet["timestamp"] = time.time()
            packet["packet_id"] = f"PKT-{int(time.time()*1000) % 1_000_000:06d}"

            yield packet

            if delay > 0:
                time.sleep(delay)

        if not loop:
            break


def stream_synthetic(
    delay: float = 0.05,
    burst_mode: bool = False,
) -> Generator[Dict[str, Any], None, None]:
    """
    Generate fully synthetic packets when no CSV is available.
    Useful as a pure fallback.
    """
    protocols = ["tcp", "udp", "icmp"]
    services = ["http", "ftp", "smtp", "ssh", "dns", "ftp_data", "other"]
    flags = ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"]
    attack_types = [
        "normal", "normal", "normal", "normal", "normal",  # 5x normal
        "neptune", "smurf", "portsweep", "ipsweep", "back",
        "buffer_overflow", "rootkit", "guess_passwd",
    ]

    packet_count = 0
    attack_burst_ip = None
    burst_counter = 0

    while True:
        packet_count += 1

        # Occasionally trigger an attack burst from one IP
        if packet_count % 50 == 0:
            attack_burst_ip = random.choice(SUSPICIOUS_IPS)
            burst_counter = random.randint(5, 15)

        if burst_counter > 0 and attack_burst_ip:
            label = random.choice(["neptune", "smurf", "portsweep"])
            src_ip = attack_burst_ip
            burst_counter -= 1
        else:
            label = random.choice(attack_types)
            src_ip = random.choice(ALL_SOURCE_IPS)

        is_attack = label != "normal"

        packet = {
            "packet_id": f"PKT-{packet_count:06d}",
            "timestamp": time.time(),
            "src_ip": src_ip,
            "dst_ip": random.choice(ALL_DEST_IPS),
            "label": label,
            "protocol_type": random.choice(protocols),
            "service": random.choice(services),
            "flag": "S0" if is_attack else random.choice(flags),
            "duration": int(abs(np.random.exponential(1))) if is_attack else int(abs(np.random.exponential(5))),
            "src_bytes": int(abs(np.random.exponential(50000))) if is_attack else int(abs(np.random.exponential(3000))),
            "dst_bytes": int(abs(np.random.exponential(1000))) if is_attack else int(abs(np.random.exponential(3000))),
            "land": 0,
            "wrong_fragment": random.choice([0, 0, 0, 1]) if is_attack else 0,
            "urgent": 0,
            "hot": random.randint(5, 30) if is_attack else random.randint(0, 5),
            "num_failed_logins": random.randint(0, 5) if is_attack else 0,
            "logged_in": 0 if is_attack else random.choice([0, 1]),
            "num_compromised": random.randint(0, 10) if is_attack else 0,
            "root_shell": random.choice([0, 1]) if is_attack and label in ["rootkit", "buffer_overflow"] else 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
            "count": random.randint(300, 511) if is_attack else random.randint(1, 100),
            "srv_count": random.randint(300, 511) if is_attack else random.randint(1, 100),
            "serror_rate": round(random.uniform(0.8, 1.0), 2) if is_attack else round(random.uniform(0.0, 0.1), 2),
            "srv_serror_rate": round(random.uniform(0.8, 1.0), 2) if is_attack else round(random.uniform(0.0, 0.1), 2),
            "rerror_rate": round(random.uniform(0.0, 0.2), 2),
            "srv_rerror_rate": round(random.uniform(0.0, 0.2), 2),
            "same_srv_rate": round(random.uniform(0.0, 0.2), 2) if is_attack else round(random.uniform(0.8, 1.0), 2),
            "diff_srv_rate": round(random.uniform(0.8, 1.0), 2) if is_attack else round(random.uniform(0.0, 0.2), 2),
            "srv_diff_host_rate": round(random.uniform(0.0, 1.0), 2),
            "dst_host_count": random.randint(200, 255) if is_attack else random.randint(10, 150),
            "dst_host_srv_count": random.randint(200, 255) if is_attack else random.randint(10, 150),
            "dst_host_same_srv_rate": round(random.uniform(0.0, 0.2), 2) if is_attack else round(random.uniform(0.7, 1.0), 2),
            "dst_host_diff_srv_rate": round(random.uniform(0.0, 1.0), 2),
            "dst_host_same_src_port_rate": round(random.uniform(0.0, 1.0), 2),
            "dst_host_srv_diff_host_rate": round(random.uniform(0.0, 1.0), 2),
            "dst_host_serror_rate": round(random.uniform(0.8, 1.0), 2) if is_attack else round(random.uniform(0.0, 0.1), 2),
            "dst_host_srv_serror_rate": round(random.uniform(0.8, 1.0), 2) if is_attack else round(random.uniform(0.0, 0.1), 2),
            "dst_host_rerror_rate": round(random.uniform(0.0, 0.2), 2),
            "dst_host_srv_rerror_rate": round(random.uniform(0.0, 0.2), 2),
        }

        yield packet

        if delay > 0:
            time.sleep(delay)


def get_stream(delay: float = 0.05, csv_path: str = "models/demo_data.csv") -> Generator:
    """Factory: returns best available stream."""
    import os
    if os.path.exists(csv_path):
        return stream_from_csv(csv_path, delay=delay)
    else:
        print("[data_stream] CSV not found, using synthetic stream")
        return stream_synthetic(delay=delay)


def _inject_attack_bursts(df: pd.DataFrame) -> pd.DataFrame:
    """Inject small bursts of attack rows to ensure dramatic demo events."""
    attack_rows = df[df["label"] != "normal"].sample(
        min(50, len(df[df["label"] != "normal"])), replace=True
    )
    # Insert them at random positions
    insert_positions = sorted(random.sample(range(len(df)), min(50, len(df))))
    parts = []
    prev = 0
    for i, pos in enumerate(insert_positions):
        parts.append(df.iloc[prev:pos])
        parts.append(attack_rows.iloc[[i % len(attack_rows)]])
        prev = pos
    parts.append(df.iloc[prev:])
    return pd.concat(parts, ignore_index=True)
