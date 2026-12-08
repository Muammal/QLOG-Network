"""Creates packets.csv: 2,000 synthetic (rule-generated) network packets.

Author: Mustafa L. Saiwan

Each attack gets its own fingerprint, so the model cannot tell attacks apart by
speed alone (fast port scans and fast brute force exist too):
  dos          floods a web or DNS service: very many small packets, long-lived
  port_scan    tiny SYN probes that end almost at once, to any port, at any speed
  brute_force  repeated logins to a login port (FTP, SSH, Telnet, RDP)
"""
import os
import random

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(HERE, "packets.csv")
LOGIN_PORTS = [21, 22, 23, 3389]


def make_packet(label):
    # Start with a normal-looking packet
    p = {
        "packet_size": random.randint(200, 1500),
        "protocol": random.choice(["TCP", "TCP", "UDP", "ICMP"]),
        "src_port": random.randint(1024, 65535),
        "dst_port": random.choice([80, 443, 53, 22, 25, 8080]),
        "packets_per_sec": random.randint(1, 90),
        "duration_ms": random.randint(50, 5000),
        "syn_flag": int(random.random() < 0.15),
    }
    if label == "dos":            # flood: very many small packets to a web or DNS service
        p.update(packet_size=random.randint(40, 600),
                 dst_port=random.choice([80, 443, 53]),
                 packets_per_sec=random.randint(500, 5000),
                 duration_ms=random.randint(100, 5000),
                 syn_flag=int(random.random() < 0.85))
    elif label == "port_scan":    # tiny SYN probes that end almost at once, to any port
        p.update(packet_size=random.randint(40, 100),
                 protocol="TCP",
                 dst_port=random.randint(1, 65535),
                 packets_per_sec=random.randint(20, 5000),
                 duration_ms=random.randint(1, 80),
                 syn_flag=int(random.random() < 0.95))
    elif label == "brute_force":  # repeated login attempts
        p.update(packet_size=random.randint(80, 400),
                 protocol="TCP",
                 dst_port=random.choice(LOGIN_PORTS),
                 packets_per_sec=random.randint(60, 1000),
                 duration_ms=random.randint(500, 8000),
                 syn_flag=int(random.random() < 0.60))
    p["label"] = label
    p["is_attack"] = int(label != "normal")
    return p


def make_dataset(csv_file=DATASET_FILE):
    random.seed(42)  # same "random" data on every computer
    counts = {"normal": 1200, "dos": 300, "port_scan": 300, "brute_force": 200}
    rows = [make_packet(label) for label, n in counts.items() for _ in range(n)]
    random.shuffle(rows)
    pd.DataFrame(rows).to_csv(csv_file, index=False)
    print(f"Saved {csv_file} with {len(rows)} packets")


if __name__ == "__main__":  # runs only with: python make_dataset.py
    make_dataset()
