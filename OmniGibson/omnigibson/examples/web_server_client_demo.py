"""
Demonstrates the OmniGibson Web API Server with an automated client.

Architecture (important for Isaac Sim compatibility):
  - MAIN THREAD:  OmniGibson environment init + simulation loop (required by Isaac Sim)
  - DAEMON THREAD: FastAPI/uvicorn HTTP server
  - DAEMON THREAD: Automated client that sends HTTP requests and saves observations

This script:
  1. Initializes the OmniGibson environment and starts the web server (main thread).
  2. Spawns a client thread that polls the server every second for camera images,
     robot state, and task status, saving them to a local output directory.
  3. The client thread submits a "grasp" action via HTTP, waits for completion,
     then signals the main thread to shut down.

Usage:
    OMNIGIBSON_HEADLESS=1 python -m omnigibson.examples.web_server_client_demo

The output directory (web_server_demo_output/) will contain:
    - camera snapshots as PNG files  (e.g. left_realsense_0003.png)
    - robot state JSON files          (e.g. state_0003.json)
    - task status JSON files          (e.g. task_0003.json)
"""

import base64
import json
import os
import sys
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

# Force headless mode before any OmniGibson imports.
os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")

# Isaac Sim's app.update() can segfault without *any* X display, even in
# headless mode.  If DISPLAY is unset, start a lightweight Xvfb virtual
# framebuffer so that Vulkan / the Omniverse viewport have something to
# bind to.
import subprocess, shutil
_xvfb_proc = None
if not os.environ.get("DISPLAY") and shutil.which("Xvfb"):
    _display = ":99"
    _xvfb_proc = subprocess.Popen(
        ["Xvfb", _display, "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    os.environ["DISPLAY"] = _display
    time.sleep(1)
    print(f"[init] Started Xvfb on {_display} (pid {_xvfb_proc.pid})")

import yaml

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

HOST = "127.0.0.1"
PORT = 8080
BASE_URL = f"http://{HOST}:{PORT}"
OUTPUT_DIR = Path("web_server_demo_output")
POLL_INTERVAL = 1.0
ACTION_TIMEOUT = 120


# ---------------------------------------------------------------------------
# HTTP helpers (stdlib only — no extra dependencies for the client side)
# ---------------------------------------------------------------------------


def http_get(path: str):
    """GET request, returns parsed JSON or raw bytes for images."""
    url = f"{BASE_URL}{path}"
    req = Request(url)
    with urlopen(req, timeout=10) as resp:
        content_type = resp.headers.get("Content-Type", "")
        data = resp.read()
        if "image/" in content_type:
            return data
        return json.loads(data)


def http_post(path: str, body: dict = None):
    """POST request with JSON body, returns parsed JSON."""
    url = f"{BASE_URL}{path}"
    payload = json.dumps(body or {}).encode("utf-8")
    req = Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


# ---------------------------------------------------------------------------
# Wait for the server to be ready
# ---------------------------------------------------------------------------


def wait_for_server(timeout: float = 300):
    """Block until the server responds or timeout is reached."""
    print(f"[client] Waiting for server at {BASE_URL} ...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            http_get("/obs/sensors")
            print("[client] Server is ready.")
            return True
        except (URLError, ConnectionError, OSError):
            time.sleep(2)
    print(f"[client] Server did not start within {timeout}s")
    return False


# ---------------------------------------------------------------------------
# Client thread — runs the automated demo scenario
# ---------------------------------------------------------------------------


def client_thread_fn(shutdown_event: threading.Event):
    """Automated client: monitor observations and execute an action."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not wait_for_server():
        shutdown_event.set()
        return

    tick = [0]
    task_id_holder = []
    monitor_stop = threading.Event()

    # --- Monitoring sub-thread: saves images/state every second ---
    def _monitor():
        while not monitor_stop.is_set():
            monitor_stop.wait(POLL_INTERVAL)
            if monitor_stop.is_set():
                break
            tick[0] += 1
            t = tick[0]

            try:
                images_resp = http_get("/obs/images")
                cameras = images_resp.get("cameras", {})
                for cam_name, b64_png in cameras.items():
                    img_path = OUTPUT_DIR / f"{cam_name}_{t:04d}.png"
                    img_path.write_bytes(base64.b64decode(b64_png))
                if cameras:
                    print(f"  [monitor tick {t}] Saved {len(cameras)} camera image(s)")
            except Exception as e:
                print(f"  [monitor tick {t}] Failed to fetch images: {e}")

            try:
                state = http_get("/obs/state")
                (OUTPUT_DIR / f"state_{t:04d}.json").write_text(json.dumps(state, indent=2))
            except Exception:
                pass

            if task_id_holder:
                try:
                    tid = task_id_holder[0]
                    status = http_get(f"/action/status/{tid}")
                    (OUTPUT_DIR / f"task_{t:04d}.json").write_text(json.dumps(status, indent=2))
                    print(f"  [monitor tick {t}] Task {tid}: {status.get('status')} ({status.get('steps')} steps)")
                except Exception:
                    pass

    monitor_thread = threading.Thread(target=_monitor, daemon=True)
    monitor_thread.start()

    try:
        # --- Step 1: List scene objects ---
        print("=" * 60)
        print("[client] Listing scene objects")
        print("=" * 60)
        try:
            objects = http_get("/scene/objects")
            for obj in objects:
                print(f"  - {obj.get('name')} ({obj.get('category')})")
        except Exception as e:
            print(f"  Failed: {e}")

        # --- Step 2: Submit a grasp action ---
        print("=" * 60)
        print("[client] Submitting GRASP action for 'garbage_0'")
        print("=" * 60)
        task_id = None
        try:
            resp = http_post("/action/grasp", {"object_name": "garbage_0"})
            task_id = resp["task_id"]
            task_id_holder.append(task_id)
            print(f"  Task submitted: {task_id} (status: {resp['status']})")
        except Exception as e:
            print(f"  Failed to submit action: {e}")

        # --- Step 3: Wait for the action to complete ---
        print("=" * 60)
        print(f"[client] Waiting for task to complete (timeout {ACTION_TIMEOUT}s)")
        print("=" * 60)
        if task_id:
            deadline = time.time() + ACTION_TIMEOUT
            final_status = "unknown"
            while time.time() < deadline:
                try:
                    status_resp = http_get(f"/action/status/{task_id}")
                    final_status = status_resp.get("status", "unknown")
                    if final_status in ("completed", "failed"):
                        print(f"  Task {task_id} finished: {final_status} ({status_resp.get('steps')} steps)")
                        if status_resp.get("error"):
                            print(f"  Error: {status_resp['error']}")
                        break
                except Exception:
                    pass
                time.sleep(2)
            else:
                print(f"  Task {task_id} timed out (last status: {final_status})")

        # --- Step 4: Final observation snapshot ---
        print("=" * 60)
        print("[client] Final observation snapshot")
        print("=" * 60)
        try:
            state = http_get("/obs/state")
            print(f"  Robot base position: {state.get('base_position')}")
            for key in state:
                if "grasping" in key:
                    print(f"  {key}: {state[key]}")
        except Exception as e:
            print(f"  Failed: {e}")

    finally:
        monitor_stop.set()
        monitor_thread.join(timeout=5)
        print(f"[client] Output saved to: {OUTPUT_DIR.resolve()}")
        print("[client] Requesting shutdown...")
        shutdown_event.set()


# ---------------------------------------------------------------------------
# Main — sim loop on main thread (required by Isaac Sim)
# ---------------------------------------------------------------------------


def main():
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "configs",
        "garbage_pickup_config.yaml",
    )
    if not os.path.exists(config_path):
        print(f"Config not found at {config_path}")
        sys.exit(1)

    # Late imports so OMNIGIBSON_HEADLESS is set before omnigibson loads
    import omnigibson as og
    from omnigibson.action_primitives.starter_semantic_action_primitives import StarterSemanticActionPrimitives
    from omnigibson.web_server import SimBridge, _execute_command, create_app, start_api_thread

    # --- 1. Create environment on main thread ---
    print("=" * 60)
    print("[main] Creating OmniGibson environment (this takes 1-5 min)...")
    print("=" * 60)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    env = og.Environment(configs=config)
    robot = env.robots[0]

    for _ in range(30):
        og.sim.step()

    print("[main] Initializing action primitives controller...")
    controller = StarterSemanticActionPrimitives(env, robot, enable_head_tracking=False)

    # --- 2. Start FastAPI in daemon thread ---
    bridge = SimBridge()
    app = create_app(bridge)
    start_api_thread(app, HOST, PORT)

    # --- 3. Start automated client in daemon thread ---
    shutdown_event = threading.Event()
    client = threading.Thread(target=client_thread_fn, args=(shutdown_event,), daemon=True)
    client.start()

    # --- 4. Run sim loop on main thread ---
    print("[main] Simulation loop started.")
    scene = env.scene
    bridge.update_scene_objects(scene)
    obs, _ = env.get_obs()
    bridge.update_obs(obs, robot)

    try:
        while not shutdown_event.is_set():
            cmd = bridge.next_command()
            if cmd is not None:
                _execute_command(cmd, env, controller, bridge, scene, robot)
            else:
                og.sim.step()
                obs, _ = env.get_obs()
                bridge.update_obs(obs, robot)
                time.sleep(0.01)
    except KeyboardInterrupt:
        print("[main] Interrupted by user.")

    print("[main] Shutting down...")
    client.join(timeout=5)
    og.shutdown()
    print("[main] Done.")


if __name__ == "__main__":
    main()
