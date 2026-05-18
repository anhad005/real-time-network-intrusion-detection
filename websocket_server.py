"""
websocket_server.py  v2.0
Lightweight WebSocket broadcast hub.

Broadcasts NIDS events (JSON) to all connected clients in real time.
Clients (dashboard, external tools) can connect to ws://localhost:8765.

Design:
  - asyncio event loop runs in a daemon thread
  - Thread-safe bridge: _event_queue feeds from sync pipeline into async broadcast
  - Graceful fallback if websockets package is not installed
"""

import json
import time
import asyncio
import threading
import queue
import logging
from typing import Set, Optional

log = logging.getLogger("websocket_server")

try:
    import websockets
    _WS_AVAILABLE = True
except ImportError:
    _WS_AVAILABLE = False
    log.warning("[ws] 'websockets' package not installed. WebSocket server disabled.")


# ─────────────────────────────────────────────────────────
# Broadcast Hub
# ─────────────────────────────────────────────────────────
class WebSocketHub:
    """
    Thread-safe hub that bridges the synchronous pipeline with
    an asyncio WebSocket server.
    """

    def __init__(self, host: str = "localhost", port: int = 8765):
        self.host = host
        self.port = port
        self._clients: Set = set()
        self._queue: queue.Queue = queue.Queue(maxsize=500)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._server = None
        self._started = False
        self.client_count: int = 0
        self.total_sent: int = 0

    def start(self):
        """Start the WebSocket server in a background daemon thread."""
        if not _WS_AVAILABLE:
            log.warning("[ws] Cannot start — websockets package missing.")
            return
        if self._started:
            return
        self._started = True
        t = threading.Thread(target=self._run_loop, daemon=True)
        t.start()
        log.info(f"[ws] Hub starting on ws://{self.host}:{self.port}")

    def broadcast(self, event: dict):
        """
        Non-blocking broadcast from the synchronous pipeline.
        Drops the event silently if the queue is full.
        """
        if not self._started:
            return
        try:
            self._queue.put_nowait(event)
        except queue.Full:
            pass

    # ── Async internals ───────────────────────────────────

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        except Exception as e:
            log.error(f"[ws] Server error: {e}")

    async def _serve(self):
        if not _WS_AVAILABLE:
            return
        async with websockets.serve(
            self._handler,
            self.host,
            self.port,
            ping_interval=20,
            ping_timeout=10,
        ):
            log.info(f"[ws] Listening on ws://{self.host}:{self.port}")
            # Drain queue and broadcast in background
            asyncio.ensure_future(self._broadcaster())
            await asyncio.Future()  # run forever

    async def _handler(self, websocket, path="/"):
        """Handle a new client connection."""
        self._clients.add(websocket)
        self.client_count = len(self._clients)
        try:
            # Send a welcome handshake
            await websocket.send(json.dumps({
                "type": "welcome",
                "message": "Connected to NIDS WebSocket hub",
                "timestamp": time.time(),
            }))
            # Keep connection alive until client disconnects
            async for _ in websocket:
                pass
        except Exception:
            pass
        finally:
            self._clients.discard(websocket)
            self.client_count = len(self._clients)

    async def _broadcaster(self):
        """Continuously drain the sync queue and broadcast to all clients."""
        while True:
            try:
                # Non-blocking check
                try:
                    event = self._queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.05)
                    continue

                if not self._clients:
                    await asyncio.sleep(0.01)
                    continue

                payload = json.dumps({
                    "type":      "nids_event",
                    "timestamp": event.get("timestamp", time.time()),
                    "src_ip":    event.get("src_ip", ""),
                    "action":    event.get("action", ""),
                    "severity":  event.get("severity", ""),
                    "category":  event.get("attack_category", ""),
                    "rf":        event.get("rf_confidence", 0),
                    "if_score":  event.get("if_score", 0),
                    "escalated": event.get("escalated", False),
                })

                # Broadcast to all; remove dead clients
                dead = set()
                for ws in list(self._clients):
                    try:
                        await ws.send(payload)
                        self.total_sent += 1
                    except Exception:
                        dead.add(ws)
                self._clients -= dead
                self.client_count = len(self._clients)

            except Exception as e:
                log.debug(f"[ws] Broadcaster error: {e}")
                await asyncio.sleep(0.1)


# ─────────────────────────────────────────────────────────
# Singleton + convenience start function
# ─────────────────────────────────────────────────────────
ws_hub = WebSocketHub(host="0.0.0.0", port=8765)


def start_ws_server():
    """Start the WebSocket hub (idempotent)."""
    ws_hub.start()
