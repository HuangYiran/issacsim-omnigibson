"""
OmniGibson Remote Control Web API Server.

Provides a FastAPI-based HTTP interface for controlling an OmniGibson simulation
remotely. Supports async action execution with task tracking, multimodal observation
retrieval (camera images, robot state), and scene inspection.

Usage:
    python -m omnigibson.web_server --config omnigibson/configs/garbage_pickup_config.yaml --port 8080
"""

import argparse
import base64
import logging
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import torch as th
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("omnigibson.web_server")

# ---------------------------------------------------------------------------
# Primitive name <-> enum mapping
# ---------------------------------------------------------------------------

PRIMITIVE_NAMES = {
    "grasp": "GRASP",
    "place_on_top": "PLACE_ON_TOP",
    "place_inside": "PLACE_INSIDE",
    "open": "OPEN",
    "close": "CLOSE",
    "navigate_to": "NAVIGATE_TO",
    "release": "RELEASE",
    "toggle_on": "TOGGLE_ON",
    "toggle_off": "TOGGLE_OFF",
}

NO_OBJECT_PRIMITIVES = {"release"}

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


class ActionRequest(BaseModel):
    object_name: Optional[str] = None


class ActionResponse(BaseModel):
    task_id: str
    status: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    steps: int
    error: Optional[str] = None


@dataclass
class ActionCommand:
    task_id: str
    primitive_name: str  # key in PRIMITIVE_NAMES
    object_name: Optional[str] = None


@dataclass
class TaskRecord:
    task_id: str
    status: str = "pending"  # pending | running | completed | failed
    steps: int = 0
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# SimBridge — thread-safe bridge between FastAPI and the sim main loop
# ---------------------------------------------------------------------------


class SimBridge:
    """Thread-safe communication layer between the FastAPI thread and the
    simulation main thread."""

    def __init__(self):
        self._action_queue: queue.Queue[ActionCommand] = queue.Queue()
        self._lock = threading.Lock()
        self._task_records: dict[str, TaskRecord] = {}

        # Latest raw observations dict (as returned by env.get_obs()[0])
        self._latest_obs: dict = {}
        # Pre-encoded camera images: {friendly_name: png_bytes}
        self._latest_images: dict[str, bytes] = {}
        # Latest robot state snapshot
        self._latest_robot_state: dict = {}
        # Scene object list cache
        self._scene_objects: list[dict] = []

    # ---- Actions ----

    def submit_action(self, primitive_name: str, object_name: Optional[str] = None) -> str:
        task_id = uuid.uuid4().hex[:12]
        cmd = ActionCommand(task_id=task_id, primitive_name=primitive_name, object_name=object_name)
        with self._lock:
            self._task_records[task_id] = TaskRecord(task_id=task_id)
        self._action_queue.put(cmd)
        return task_id

    def next_command(self) -> Optional[ActionCommand]:
        try:
            return self._action_queue.get_nowait()
        except queue.Empty:
            return None

    # ---- Task status ----

    def update_status(self, task_id: str, status: str, error: Optional[str] = None):
        with self._lock:
            rec = self._task_records.get(task_id)
            if rec:
                rec.status = status
                if error is not None:
                    rec.error = error

    def increment_steps(self, task_id: str):
        with self._lock:
            rec = self._task_records.get(task_id)
            if rec:
                rec.steps += 1

    def get_status(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            rec = self._task_records.get(task_id)
            if rec is None:
                return None
            return TaskRecord(
                task_id=rec.task_id,
                status=rec.status,
                steps=rec.steps,
                error=rec.error,
            )

    # ---- Observations ----

    def update_obs(self, obs: dict, robot):
        """Called from the sim main thread after each step."""
        images: dict[str, bytes] = {}
        robot_name = robot.name

        robot_obs = obs.get(robot_name, {})
        for sensor_key, sensor_data in robot_obs.items():
            if not isinstance(sensor_data, dict):
                continue
            if "rgb" not in sensor_data:
                continue
            friendly = self._friendly_sensor_name(sensor_key)
            rgb_tensor = sensor_data["rgb"]
            images[friendly] = _encode_image(rgb_tensor)

        robot_state = self._extract_robot_state(robot)

        with self._lock:
            self._latest_obs = obs
            self._latest_images = images
            self._latest_robot_state = robot_state

    def get_latest_images(self) -> dict[str, bytes]:
        with self._lock:
            return dict(self._latest_images)

    def get_image(self, sensor_name: str) -> Optional[bytes]:
        with self._lock:
            return self._latest_images.get(sensor_name)

    def get_robot_state(self) -> dict:
        with self._lock:
            return dict(self._latest_robot_state)

    def get_sensor_names(self) -> list[str]:
        with self._lock:
            return list(self._latest_images.keys())

    # ---- Scene ----

    def update_scene_objects(self, scene):
        objects_list = []
        for obj in scene.objects:
            try:
                pos, ori = obj.get_position_orientation()
                objects_list.append({
                    "name": obj.name,
                    "category": obj.category,
                    "position": pos.cpu().tolist(),
                    "orientation": ori.cpu().tolist(),
                })
            except Exception:
                objects_list.append({"name": obj.name, "category": getattr(obj, "category", "unknown")})
        with self._lock:
            self._scene_objects = objects_list

    def get_scene_objects(self) -> list[dict]:
        with self._lock:
            return list(self._scene_objects)

    # ---- Helpers ----

    @staticmethod
    def _friendly_sensor_name(raw_key: str) -> str:
        """Convert e.g. 'robot_r1::robot_r1:left_realsense_link:Camera:0' to 'left_realsense'."""
        parts = raw_key.replace("::", ":").split(":")
        for p in parts:
            if "realsense" in p or "zed" in p or "camera" in p.lower():
                return p.replace("_link", "")
        return raw_key.split(":")[-2] if len(parts) >= 2 else raw_key

    @staticmethod
    def _extract_robot_state(robot) -> dict:
        state: dict = {}
        try:
            pos, ori = robot.get_position_orientation()
            state["base_position"] = pos.cpu().tolist()
            state["base_orientation"] = ori.cpu().tolist()
        except Exception:
            pass
        try:
            state["joint_positions"] = robot.get_joint_positions().cpu().tolist()
        except Exception:
            pass
        try:
            for arm in getattr(robot, "arm_names", []):
                grasp_val = robot.is_grasping(arm=arm)
                state[f"is_grasping_{arm}"] = int(grasp_val)
        except Exception:
            pass
        return state


# ---------------------------------------------------------------------------
# Image encoding helper
# ---------------------------------------------------------------------------


def _encode_image(rgb_tensor: th.Tensor) -> bytes:
    """Convert an RGBA torch tensor (H, W, 4) uint8 to PNG bytes."""
    img_np = rgb_tensor[:, :, :3].cpu().numpy().astype(np.uint8)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".png", img_bgr)
    return buf.tobytes()


# ---------------------------------------------------------------------------
# FastAPI application factory
# ---------------------------------------------------------------------------


def create_app(bridge: SimBridge) -> FastAPI:
    app = FastAPI(title="OmniGibson Remote API", version="1.0.0")

    # ---- Action endpoints ----

    @app.post("/action/{primitive_name}", response_model=ActionResponse)
    def post_action(primitive_name: str, req: ActionRequest = ActionRequest()):
        if primitive_name not in PRIMITIVE_NAMES:
            raise HTTPException(status_code=400, detail=f"Unknown primitive '{primitive_name}'. Available: {list(PRIMITIVE_NAMES.keys())}")
        if primitive_name not in NO_OBJECT_PRIMITIVES and not req.object_name:
            raise HTTPException(status_code=400, detail=f"Primitive '{primitive_name}' requires 'object_name' in the request body.")
        task_id = bridge.submit_action(primitive_name, req.object_name)
        return ActionResponse(task_id=task_id, status="pending")

    @app.get("/action/status/{task_id}", response_model=TaskStatusResponse)
    def get_action_status(task_id: str):
        rec = bridge.get_status(task_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return TaskStatusResponse(task_id=rec.task_id, status=rec.status, steps=rec.steps, error=rec.error)

    # ---- Observation endpoints ----

    @app.get("/obs/images")
    def get_all_images():
        images = bridge.get_latest_images()
        if not images:
            return {"cameras": {}}
        return {
            "cameras": {name: base64.b64encode(png).decode("ascii") for name, png in images.items()},
        }

    @app.get("/obs/image/{sensor_name}")
    def get_single_image(sensor_name: str):
        png = bridge.get_image(sensor_name)
        if png is None:
            available = bridge.get_sensor_names()
            raise HTTPException(status_code=404, detail=f"Sensor '{sensor_name}' not found. Available: {available}")
        return Response(content=png, media_type="image/png")

    @app.get("/obs/state")
    def get_robot_state():
        return bridge.get_robot_state()

    # ---- Scene / env endpoints ----

    @app.get("/scene/objects")
    def list_scene_objects():
        return bridge.get_scene_objects()

    @app.get("/obs/sensors")
    def list_sensors():
        return {"sensors": bridge.get_sensor_names()}

    return app


# ---------------------------------------------------------------------------
# Main simulation loop
# ---------------------------------------------------------------------------


def sim_loop(env, controller, bridge: SimBridge):
    """Run in the main thread. Processes action commands and keeps obs updated."""
    import omnigibson as og

    scene = env.scene
    robot = env.robots[0]

    bridge.update_scene_objects(scene)

    # Initial obs
    obs, _ = env.get_obs()
    bridge.update_obs(obs, robot)

    log.info("Simulation loop started. Waiting for commands...")

    while True:
        cmd = bridge.next_command()
        if cmd is not None:
            _execute_command(cmd, env, controller, bridge, scene, robot)
        else:
            og.sim.step()
            obs, _ = env.get_obs()
            bridge.update_obs(obs, robot)
            time.sleep(0.01)


def _execute_command(cmd: ActionCommand, env, controller, bridge: SimBridge, scene, robot):
    """Execute a single action command using the action primitive controller."""
    from omnigibson.action_primitives.starter_semantic_action_primitives import StarterSemanticActionPrimitiveSet

    bridge.update_status(cmd.task_id, "running")
    log.info("Executing task %s: %s (object=%s)", cmd.task_id, cmd.primitive_name, cmd.object_name)

    enum_name = PRIMITIVE_NAMES[cmd.primitive_name]
    primitive = StarterSemanticActionPrimitiveSet[enum_name]

    try:
        if cmd.object_name:
            obj = scene.object_registry("name", cmd.object_name)
            if obj is None:
                raise ValueError(f"Object '{cmd.object_name}' not found in scene.")
            action_gen = controller.apply_ref(primitive, obj)
        else:
            action_gen = controller.apply_ref(primitive)

        for action in action_gen:
            obs, rew, term, trunc, info = env.step(action)
            bridge.update_obs(obs, robot)
            bridge.increment_steps(cmd.task_id)

        bridge.update_status(cmd.task_id, "completed")
        log.info("Task %s completed (%d steps).", cmd.task_id, bridge.get_status(cmd.task_id).steps)

    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        log.error("Task %s failed: %s", cmd.task_id, err_msg)
        log.debug(traceback.format_exc())
        bridge.update_status(cmd.task_id, "failed", error=err_msg)

    bridge.update_scene_objects(scene)


# ---------------------------------------------------------------------------
# Server startup
# ---------------------------------------------------------------------------


def start_api_thread(app: FastAPI, host: str, port: int):
    """Start uvicorn in a daemon thread."""
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level="info", ws="none")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    log.info("FastAPI server started on http://%s:%d", host, port)
    return thread


def _ensure_display():
    """Start Xvfb if no DISPLAY is set (needed even in headless mode)."""
    import os, shutil, subprocess
    if os.environ.get("DISPLAY"):
        return None
    if not shutil.which("Xvfb"):
        log.warning("No DISPLAY set and Xvfb not found — app.update() may segfault.")
        return None
    display = ":99"
    proc = subprocess.Popen(
        ["Xvfb", display, "-screen", "0", "1024x768x24", "-nolisten", "tcp"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    os.environ["DISPLAY"] = display
    time.sleep(1)
    log.info("Started Xvfb on %s (pid %d)", display, proc.pid)
    return proc


def run_server(config_path: str, host: str = "0.0.0.0", port: int = 8080):
    """Main entry point: load env, init controller, start API, run sim loop."""
    _ensure_display()

    import omnigibson as og
    from omnigibson.action_primitives.starter_semantic_action_primitives import (
        StarterSemanticActionPrimitives,
    )

    log.info("Loading config from %s", config_path)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    log.info("Creating OmniGibson environment...")
    env = og.Environment(configs=config)
    robot = env.robots[0]

    # Let physics settle
    for _ in range(30):
        og.sim.step()

    log.info("Initializing action primitives controller...")
    controller = StarterSemanticActionPrimitives(env, robot, enable_head_tracking=False)

    bridge = SimBridge()
    app = create_app(bridge)

    start_api_thread(app, host, port)

    try:
        sim_loop(env, controller, bridge)
    except KeyboardInterrupt:
        log.info("Shutting down...")
    finally:
        og.shutdown()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description="OmniGibson Remote Control Web API Server")
    parser.add_argument("--config", type=str, required=True, help="Path to the OmniGibson environment YAML config file.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind the API server to (default: 0.0.0.0).")
    parser.add_argument("--port", type=int, default=8080, help="Port to bind the API server to (default: 8080).")
    args = parser.parse_args()
    run_server(config_path=args.config, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
