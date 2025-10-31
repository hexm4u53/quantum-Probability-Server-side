import socket
import threading
import json
import tkinter as tk
from tkinter.scrolledtext import ScrolledText
import numpy as np
from collections import Counter
import queue
import time
from typing import Dict, Any, Tuple

# --- Quantum simulation ---
def run_sim(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Simple simulator: accepts task with "state" and optional "shots".
    Returns probs and sampled counts. Validates inputs and returns
    clear error payload on failure.
    """
    try:
        state = str(task.get("state", "00"))
        nshots = int(task.get("shots", 1024))
        if nshots <= 0:
            raise ValueError("shots must be positive")
    except Exception as ex:
        return {"error": f"invalid task parameters: {ex}"}

    if state == "00":
        probs = {"00": 1.0}
    elif state == "01":
        probs = {"01": 1.0}
    elif state.lower() == "bell":
        probs = {"00": 0.5, "11": 0.5}
    else:
        probs = {state: 1.0}

    labels = list(probs.keys())
    pvals = np.array(list(probs.values()), dtype=float)
    p_sum = float(np.sum(pvals))
    if not np.isclose(p_sum, 1.0):
        # normalize so probabilities are well-formed
        if p_sum <= 0:
            return {"error": "invalid probability distribution"}
        pvals = pvals / p_sum

    samples = dict(Counter(np.random.choice(labels, size=nshots, p=pvals)))
    return {"probs": probs, "samples": samples, "shots": nshots}

# --- Networking / Server Thread-safe Logging ---
class QuantumServer:
    def __init__(self, log_queue: "queue.Queue[str]"):
        self._sock = None
        self._clients: Dict[Tuple[str, int], socket.socket] = {}
        self._stop_event = threading.Event()
        self.log_queue = log_queue
        self._lock = threading.Lock()

    def _log(self, msg: str) -> None:
        # Always put logs through the queue so GUI thread can safely consume them.
        self.log_queue.put(msg)

    def start(self, host: str = "0.0.0.0", port: int = 5000) -> None:
        th = threading.Thread(target=self._serve, args=(host, port), daemon=True)
        th.start()

    def stop(self) -> None:
        self._stop_event.set()
        # Close listening socket to unblock accept
        if self._sock:
            try:
                self._sock.close()
            except Exception:
                pass
        # Close client sockets
        with self._lock:
            for sock in list(self._clients.values()):
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                    sock.close()
                except Exception:
                    pass
            self._clients.clear()
        self._log("Server stopped.\n")

    def _serve(self, host: str, port: int) -> None:
        self._log(f"Starting server on {host}:{port}\n")
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            s.listen()
            s.settimeout(1.0)  # allow periodic stop checks
            self._sock = s
            while not self._stop_event.is_set():
                try:
                    conn, addr = s.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with self._lock:
                    self._clients[addr] = conn
                t = threading.Thread(target=self._handle_client, args=(conn, addr), daemon=True)
                t.start()
                self._log(f"Client connected: {addr}\n")
        except Exception as ex:
            self._log(f"Server error: {ex}\n")
        finally:
            try:
                s.close()
            except Exception:
                pass
            self._sock = None

    def _handle_client(self, conn: socket.socket, addr: Tuple[str, int]) -> None:
        """
        Protocol: newline-delimited JSON messages. If a non-JSON single token is received,
        it is treated as the 'state' string.
        """
        try:
            # Use a text-mode file wrapper so we can read complete lines reliably.
            with conn.makefile("rwb") as fh:
                # fh is a buffered binary file: read lines and decode
                while not self._stop_event.is_set():
                    line = fh.readline()
                    if not line:
                        break
                    try:
                        text = line.decode().strip()
                    except Exception:
                        text = ""
                    if not text:
                        continue
                    try:
                        task = json.loads(text)
                    except Exception:
                        # fall back to interpret as state string
                        task = {"state": text}
                    res = run_sim(task)
                    resp = (json.dumps(res) + "\n").encode()
                    try:
                        fh.write(resp)
                        fh.flush()
                    except Exception:
                        break
                    self._log(f"Task from {addr}: {task}\nResult: {res}\n")
        finally:
            try:
                conn.close()
            except Exception:
                pass
            with self._lock:
                if addr in self._clients:
                    del self._clients[addr]
            self._log(f"Client disconnected: {addr}\n")

# --- GUI ---
def run_gui():
    root = tk.Tk()
    root.title("Quantum Server GUI")
    root.geometry("700x450")

    # Controls frame
    ctrl = tk.Frame(root)
    ctrl.pack(fill=tk.X, padx=6, pady=6)

    tk.Label(ctrl, text="Host:").pack(side=tk.LEFT)
    host_var = tk.StringVar(value="0.0.0.0")
    tk.Entry(ctrl, textvariable=host_var, width=15).pack(side=tk.LEFT, padx=(0, 8))

    tk.Label(ctrl, text="Port:").pack(side=tk.LEFT)
    port_var = tk.IntVar(value=5000)
    tk.Entry(ctrl, textvariable=port_var, width=7).pack(side=tk.LEFT, padx=(0, 8))

    start_btn = tk.Button(ctrl, text="Start")
    stop_btn = tk.Button(ctrl, text="Stop", state=tk.DISABLED)
    start_btn.pack(side=tk.LEFT)
    stop_btn.pack(side=tk.LEFT, padx=(6, 0))

    log = ScrolledText(root)
    log.pack(expand=True, fill=tk.BOTH, padx=6, pady=(0, 6))

    log_queue: "queue.Queue[str]" = queue.Queue()
    server = QuantumServer(log_queue=log_queue)

    def append_log_from_queue():
        try:
            while True:
                msg = log_queue.get_nowait()
                log.insert(tk.END, msg)
                log.see(tk.END)
        except queue.Empty:
            pass
        root.after(100, append_log_from_queue)

    def on_start():
        host = host_var.get()
        port = int(port_var.get())
        server.start(host, port)
        start_btn.config(state=tk.DISABLED)
        stop_btn.config(state=tk.NORMAL)

    def on_stop():
        stop_btn.config(state=tk.DISABLED)
        start_btn.config(state=tk.NORMAL)
        server.stop()

    start_btn.config(command=on_start)
    stop_btn.config(command=on_stop)

    # start polling the log queue
    root.after(100, append_log_from_queue)

    # Ensure server stops when GUI closes
    def on_close():
        server.stop()
        # give threads a moment to clean up
        time.sleep(0.1)
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()

if __name__ == "__main__":
    run_gui()
         
