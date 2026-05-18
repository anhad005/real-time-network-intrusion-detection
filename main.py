"""
main.py  v2.0
Driver script for the Real-Time NIDS — Enhanced Edition.

Usage:
  python main.py                    # Train if needed, then run terminal pipeline
  python main.py --train            # Train models only
  python main.py --demo             # Full terminal demo with all features
  python main.py --demo --ws        # Terminal demo + WebSocket server
  python main.py --backend          # Also start FastAPI mock backend
  streamlit run dashboard.py        # Full live dashboard (preferred)
"""

import argparse
import sys
import os
import time
import threading

sys.path.insert(0, os.path.dirname(__file__))

from train_models import train
from preprocessing import StreamPreprocessor
from model_inference import ModelInference
from decision_engine import DecisionEngine
from actions import ActionExecutor, shared_state, file_logger
from data_stream import get_stream
from adaptive_threshold import adaptive_engine
from explainability import ExplainabilityEngine

BANNER = """
╔══════════════════════════════════════════════════════════════════════╗
║  🛡️  Real-Time Network Anomaly Detection & Response System  v2.0   ║
║                                                                      ║
║  Models      : RandomForest (supervised) + IsolationForest (unsup.) ║
║  Dataset     : KDD Cup 1999 (synthetic fallback if not present)     ║
║  Decision    : Adaptive Hybrid Blocking + Escalation                ║
║  Explainability: Feature-level MITRE ATT&CK attribution            ║
║  Streaming   : WebSocket broadcast to connected clients             ║
╚══════════════════════════════════════════════════════════════════════╝
"""


def run_terminal_pipeline(models_dir="models", delay=0.1, max_packets=None,
                           enable_ws=False, verbose=True):
    print("\n" + "═" * 70)
    print("  🛡️  NIDS TERMINAL PIPELINE  —  Aggressive Adaptive Blocking")
    print("═" * 70 + "\n")

    preprocessor = StreamPreprocessor(models_dir)
    inference = ModelInference(models_dir)

    if not preprocessor.load() or not inference.load():
        print("❌ Models not found. Run:  python main.py --train")
        return

    explainer = ExplainabilityEngine.from_model(
        feature_names=preprocessor.feature_names,
        rf_model=inference.rf,
    )
    engine = DecisionEngine()
    blocked_ips = []

    if enable_ws:
        try:
            from websocket_server import start_ws_server
            start_ws_server()
            print("🔗 WebSocket server started at ws://localhost:8765")
        except Exception as e:
            print(f"[ws] Could not start: {e}")

    stream = get_stream(delay=delay, csv_path=os.path.join(models_dir, "demo_data.csv"))
    shared_state.set_stream_active(True)
    packet_count = 0
    print(f"🟢 Stream started. Processing packets (delay={delay}s)...\n")

    for packet in stream:
        if max_packets and packet_count >= max_packets:
            break
        packet_count += 1
        src_ip = packet.get("src_ip", "")

        if src_ip in blocked_ips:
            if packet_count % 200 == 0 and verbose:
                print(f"  🔴 DROPPED (blocked IP: {src_ip})")
            continue

        try:
            X_scaled, meta = preprocessor.transform(packet)
            result = inference.predict(X_scaled, feature_names=meta["feature_names"])
            result.attack_category = preprocessor.get_attack_category(meta.get("true_label", "unknown"))
            decision = engine.decide(result, src_ip)
            blocked_ips = engine.get_blocked_ips()

            # Feed adaptive engine
            adaptive_engine.record(src_ip, result.rf_confidence, result.if_score, decision.action)

            event = ActionExecutor.execute(decision, meta, result, blocked_ips)
            file_logger.log(event)

            # Optional WebSocket broadcast
            if enable_ws:
                try:
                    from websocket_server import ws_hub
                    ws_hub.broadcast(event)
                except Exception:
                    pass

            # Print adaptive stats every 50 packets
            if packet_count % 50 == 0:
                stats = adaptive_engine.get_stream_stats()
                print(f"  📊 [{packet_count} pkts] "
                      f"RF-thresh={stats['current_rf_block']:.3f} "
                      f"IF-thresh={stats['current_if_block']:.3f} "
                      f"hostile={stats['hostile_ips']} IPs "
                      f"burst={'🚨YES' if stats['burst_active'] else 'NO'}")

            # Detailed explanation for critical BLOCK events
            if decision.action == "BLOCK" and decision.severity in ("CRITICAL", "HIGH"):
                try:
                    exp = explainer.explain(X_scaled, meta, decision, result)
                    print(f"\n  📋 EXPLANATION: {exp.narrative[:200]}")
                    if exp.indicators_matched:
                        print(f"  🔎 Indicators: {' | '.join(exp.indicators_matched[:2])}")
                    if exp.mitre_technique:
                        print(f"  🎯 MITRE: {exp.mitre_technique}")
                except Exception:
                    pass

        except KeyboardInterrupt:
            print("\n\n⛔ Stopped by user.")
            break
        except Exception as e:
            print(f"[pipeline] Error on packet {packet_count}: {e}")

    print(f"\n✅ Processed {packet_count} packets.")
    print(f"📊 Final Stats: {shared_state.get_metrics()}")
    blocked = engine.get_blocked_ips()
    print(f"🚫 Blocked IPs ({len(blocked)}): {blocked[:10]}{'...' if len(blocked) > 10 else ''}")
    print(f"\nAdaptive Engine Stats: {adaptive_engine.get_stream_stats()}")
    print(f"Threshold changes made: {len(adaptive_engine.get_threshold_history())}")


def start_backend_server():
    """Start FastAPI mock backend in background thread."""
    try:
        import uvicorn
        import mock_backend
        t = threading.Thread(
            target=uvicorn.run,
            kwargs={"app": mock_backend.app, "host": "0.0.0.0", "port": 8001, "log_level": "error"},
            daemon=True,
        )
        t.start()
        time.sleep(0.5)
        print("🚀 Mock backend started at http://localhost:8001")
        ActionExecutor.BACKEND_URL = "http://localhost:8001"
        return t
    except Exception as e:
        print(f"[backend] Could not start: {e}")
        return None


def main():
    print(BANNER)

    parser = argparse.ArgumentParser(description="NIDS v2.0")
    parser.add_argument("--train",       action="store_true", help="Train models only")
    parser.add_argument("--demo",        action="store_true", help="Run terminal pipeline demo")
    parser.add_argument("--ws",          action="store_true", help="Enable WebSocket server")
    parser.add_argument("--backend",     action="store_true", help="Start FastAPI mock backend")
    parser.add_argument("--delay",       type=float, default=0.08, help="Packet delay (seconds)")
    parser.add_argument("--models-dir",  default="models",    help="Path to models dir")
    parser.add_argument("--max-packets", type=int,  default=None)
    args = parser.parse_args()

    models_dir = args.models_dir
    rf_path = os.path.join(models_dir, "random_forest.pkl")

    if not os.path.exists(rf_path) or args.train:
        print("🔧 Training models...\n")
        train()
        print("\n✅ Training complete!\n")
        if args.train:
            return

    if args.backend:
        start_backend_server()

    if args.demo:
        run_terminal_pipeline(
            models_dir=models_dir,
            delay=args.delay,
            max_packets=args.max_packets,
            enable_ws=args.ws,
        )
        return

    print("📊 For the live dashboard, open a second terminal and run:")
    print("   streamlit run dashboard.py\n")
    print("🔗 Optional: start the mock backend with:")
    print("   python main.py --backend\n")
    print("🖥️  Starting terminal pipeline...\n")
    try:
        run_terminal_pipeline(
            models_dir=models_dir,
            delay=args.delay,
            max_packets=args.max_packets,
            enable_ws=args.ws,
        )
    except KeyboardInterrupt:
        print("\n⛔ Interrupted.")


if __name__ == "__main__":
    main()
