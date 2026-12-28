"""Deterministic FakeSupervisor implementing `human_walker`'s protocol + fault injection.

Runs completely offline (no Webots launch, no external service, no robot commands).
Can be used directly in-process via `SupervisorTransport` or over loopback TCP via
`FakeSupervisorTcpServer`.
"""

from __future__ import annotations

import copy
import json
import math
import socket
import threading
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .poses import UPRIGHT_ROOT_Z, WORLD_FURNITURE
from .protocol import SupervisorTransport
from .visibility import ObstacleAABB

# Mirrors `human_walker.py` constants.
BODY_COMMANDS = (
    "walk", "turn", "velocity", "goto", "follow", "face",
    "stop", "teleport", "sit", "lie", "stand", "pull", "restore",
)
SIT_DURATION_MS = 1500
LIE_DURATION_MS = 5500  # 1.5 s sitting on bed edge + 4.0 s lying back
SEAT_REACH_M = 1.0


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class FakeSupervisor(SupervisorTransport):
    """In-memory fake of `human_walker` + private-world Stage 1 supervisor extensions."""

    def __init__(
        self,
        *,
        initial_avatar_pose: Tuple[float, float, float, float] = (-7.2, 5.4, UPRIGHT_ROOT_Z, -1.471),
        initial_robot_pose: Tuple[float, float, float, float] = (-6.3177, 3.6860, 0.028, 2.5957),
        supports_fixture_commands: bool = True,
        obstacles: Sequence[ObstacleAABB] = (),
        base_epoch_ms: int = 1_767_000_000_000,
        base_mono_ms: int = 100_000,
    ) -> None:
        self._lock = threading.RLock()
        self.supports_fixture_commands = supports_fixture_commands

        # Virtual clocks (integer ms).
        self.sim_ms: int = 0
        self._mono_ms: int = int(base_mono_ms)
        self._epoch_ms: int = int(base_epoch_ms)
        self._epoch_offset_ms: int = 0

        # World nodes (copied from pinned threerooms geometry).
        self.nodes: Dict[str, dict] = {
            name: {
                "type": meta["type"],
                "pose": [meta["translation"][0], meta["translation"][1], meta["yaw"]],
                "position": None,
                "stand_point": meta.get("stand_point"),
            }
            for name, meta in WORLD_FURNITURE.items()
        }
        self.nodes.update(
            {
                "CHAIR_1": {"type": "Chair", "pose": [-1.2, 6.2, 0.0], "position": None},
                "CHAIR_2": {"type": "Chair", "pose": [-6.4, 3.1, 0.0], "position": None},
                "DOOR_0": {"type": "Door", "pose": [-3.58, 7.23, 0.0], "position": 1.57},
                "DOOR_1": {"type": "Door", "pose": [-4.77, 9.38, 0.0], "position": 1.57},
                "DOOR_2": {"type": "Door", "pose": [-1.705, 10.77, 0.0], "position": 1.57},
                "shadow": {
                    "type": "Shadow",
                    "pose": [initial_robot_pose[0], initial_robot_pose[1], initial_robot_pose[3]],
                    "position": None,
                },
            }
        )

        # Avatar state.
        self._initial_avatar = tuple(initial_avatar_pose)
        self.x, self.y, self.root_z, self.theta = initial_avatar_pose
        self.posture: str = "standing"
        self.support: str = "floor"
        self.avatar_visible: bool = True
        self.fixture_active: bool = False
        self.mode: str = "velocity"
        self.yielding: bool = False
        self.gait_phase: float = 0.0
        self.last_event: str = "initialised"
        self.command_count: int = 0
        self._moved_chairs: Dict[str, List[float]] = {}
        self._pending_transition: Optional[dict] = None

        # Stationary robot state.
        self._initial_robot = tuple(initial_robot_pose)
        self.robot_x, self.robot_y, self.robot_z, self.robot_yaw = initial_robot_pose

        # Scene obstacles for geometric visibility checks.
        self.obstacles: List[ObstacleAABB] = list(obstacles)

        # Fault-injection controls.
        self.paused: bool = False
        self.heartbeat_enabled: bool = True
        self.heartbeat_stall_at_sim_ms: Optional[int] = None
        self.heartbeat_stall_duration_ms: int = 0
        self._stall_triggered: bool = False
        self.external_interrupt_at_sim_ms: Optional[int] = None
        self._interrupt_triggered: bool = False
        self.clock_jump_at_sim_ms: Optional[int] = None
        self.clock_jump_ms: int = 0
        self._clock_jump_triggered: bool = False
        self.robot_drift_at_sim_ms: Optional[int] = None
        self.robot_drift_delta: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._robot_drift_triggered: bool = False
        self.step_hooks: List[Callable[["FakeSupervisor"], None]] = []

        # Audit counters for assertions.
        self.command_log: List[dict] = []
        self.stop_calls: int = 0
        self.restore_calls: int = 0
        self.fixture_restore_calls: int = 0
        self.closed: bool = False

    # -- fault injection helpers ---------------------------------------------
    def inject_external_command(self, reason: str = "external_client") -> int:
        """Simulate another client taking over the avatar (increments `command`)."""
        with self._lock:
            self.command_count += 1
            self.last_event = f"external:{reason}"
            self._pending_transition = None
            return self.command_count

    def schedule_external_interrupt(self, at_sim_ms: int) -> None:
        self.external_interrupt_at_sim_ms = int(at_sim_ms)
        self._interrupt_triggered = False

    def schedule_heartbeat_stall(self, at_sim_ms: int, duration_ms: int = 2500) -> None:
        self.heartbeat_stall_at_sim_ms = int(at_sim_ms)
        self.heartbeat_stall_duration_ms = int(duration_ms)
        self._stall_triggered = False

    def schedule_clock_jump(self, at_sim_ms: int, jump_ms: int = 250) -> None:
        self.clock_jump_at_sim_ms = int(at_sim_ms)
        self.clock_jump_ms = int(jump_ms)
        self._clock_jump_triggered = False

    def schedule_robot_drift(self, at_sim_ms: int, dx: float = 0.0, dy: float = 0.0, dyaw: float = 0.0) -> None:
        self.robot_drift_at_sim_ms = int(at_sim_ms)
        self.robot_drift_delta = (float(dx), float(dy), float(dyaw))
        self._robot_drift_triggered = False

    def remove_def(self, name: str) -> None:
        with self._lock:
            self.nodes.pop(name, None)

    def pull_chair_for_test(self, chair_def: str = "CHAIR_0", dx: float = 0.4) -> None:
        """Mark a chair as pulled so cleanup tests can verify `restore()` resets it."""
        with self._lock:
            node = self.nodes[chair_def]
            self._moved_chairs.setdefault(chair_def, list(node["pose"]))
            node["pose"] = [node["pose"][0] + dx, node["pose"][1], node["pose"][2]]

    # -- virtual clock -------------------------------------------------------
    def host_epoch_ms(self) -> int:
        with self._lock:
            return self._epoch_ms + self._epoch_offset_ms

    def host_mono_ms(self) -> int:
        with self._lock:
            return self._mono_ms

    def advance_time(self, delta_ms: int) -> None:
        with self._lock:
            step = max(0, int(delta_ms))
            self._mono_ms += step
            self._epoch_ms += step
            if not self.paused:
                self.sim_ms += step
                self._apply_scheduled_events()
                self._advance_transition()

    def _apply_scheduled_events(self) -> None:
        if (
            self.external_interrupt_at_sim_ms is not None
            and not self._interrupt_triggered
            and self.sim_ms >= self.external_interrupt_at_sim_ms
        ):
            self._interrupt_triggered = True
            self.inject_external_command("scheduled_external_interrupt")

        if (
            self.clock_jump_at_sim_ms is not None
            and not self._clock_jump_triggered
            and self.sim_ms >= self.clock_jump_at_sim_ms
        ):
            self._clock_jump_triggered = True
            self._epoch_offset_ms += self.clock_jump_ms

        if (
            self.robot_drift_at_sim_ms is not None
            and not self._robot_drift_triggered
            and self.sim_ms >= self.robot_drift_at_sim_ms
        ):
            self._robot_drift_triggered = True
            dx, dy, dyaw = self.robot_drift_delta
            self.robot_x += dx
            self.robot_y += dy
            self.robot_yaw = _wrap_angle(self.robot_yaw + dyaw)
            if "shadow" in self.nodes:
                self.nodes["shadow"]["pose"] = [self.robot_x, self.robot_y, self.robot_yaw]

        if (
            self.heartbeat_stall_at_sim_ms is not None
            and not self._stall_triggered
            and self.sim_ms >= self.heartbeat_stall_at_sim_ms
        ):
            self._stall_triggered = True
            # Wall monotonic & epoch advance by stall duration without any heartbeat.
            self._mono_ms += self.heartbeat_stall_duration_ms
            self._epoch_ms += self.heartbeat_stall_duration_ms

        for hook in list(self.step_hooks):
            hook(self)

    def _advance_transition(self) -> None:
        tr = self._pending_transition
        if tr is None:
            return
        if self.sim_ms >= tr["end_sim_ms"]:
            self.posture = tr["target_posture"]
            self.support = tr["target_support"]
            self.x, self.y, self.root_z, self.theta = tr["target_pose"]
            self.last_event = tr["done_event"]
            if self.posture == "standing":
                self.mode = "velocity"
            self._pending_transition = None

    # -- protocol dispatch ---------------------------------------------------
    def send(self, **command) -> dict:
        with self._lock:
            self.command_log.append(copy.deepcopy(command))
            cmd = str(command.get("cmd", "")).lower()

            if self.paused and cmd not in ("restore", "fixture_restore"):
                return {"ok": False, "cmd": cmd, "error": "simulation did not step"}

            if not self.heartbeat_enabled and cmd in ("ping", "state", "pose"):
                return {"ok": False, "cmd": cmd, "error": "heartbeat absent"}

            handler = getattr(self, f"_cmd_{cmd}", None)
            if handler is None:
                return {"ok": False, "cmd": cmd, "error": f"ValueError: unknown command {cmd!r}"}

            try:
                reply = handler(command) or {}
            except Exception as exc:
                return {"ok": False, "cmd": cmd, "error": f"{type(exc).__name__}: {exc}"}

            if cmd in BODY_COMMANDS:
                self.command_count += 1
                reply["command"] = self.command_count
            reply.setdefault("ok", True)
            reply.setdefault("cmd", cmd)
            return reply

    def _snapshot(self) -> dict:
        return {
            "ok": True,
            "time": self.sim_ms / 1000.0,
            "pose": [self.x, self.y, self.theta],
            "velocity": [0.0, 0.0],
            "mode": self.mode,
            "command": self.command_count,
            "posture": self.posture,
            "support": self.support,
            "visible": self.avatar_visible,
            "fixture_active": self.fixture_active,
            "yielding": self.yielding,
            "root_z": self.root_z,
            "event": self.last_event,
            "gait_phase": self.gait_phase,
            "rest_blend": 1.0,
            "hands": {"left": [self.x, self.y, self.root_z], "right": [self.x, self.y, self.root_z]},
            "arms": {"left": None, "right": None},
            "goal": None,
            "route_index": None,
        }

    def _cmd_ping(self, req: dict) -> dict:
        return {"time": self.sim_ms / 1000.0}

    def _cmd_state(self, req: dict) -> dict:
        return self._snapshot()

    _cmd_pose = _cmd_state

    def _cmd_stop(self, req: dict) -> dict:
        self.stop_calls += 1
        self._pending_transition = None
        if self.posture == "standing":
            self.mode = "velocity"
        self.last_event = "stop"
        return {"v": 0.0, "w": 0.0}

    def _cmd_teleport(self, req: dict) -> dict:
        self.x = float(req.get("x", self.x))
        self.y = float(req.get("y", self.y))
        if "theta" in req:
            self.theta = _wrap_angle(float(req["theta"]))
        self.root_z = UPRIGHT_ROOT_Z
        self.posture = "standing"
        self.support = "floor"
        self.avatar_visible = True
        self.fixture_active = False
        self.mode = "velocity"
        self._pending_transition = None
        self.last_event = "teleport"
        return {"pose": [self.x, self.y, self.theta]}

    def _cmd_face(self, req: dict) -> dict:
        if "theta" in req:
            self.theta = _wrap_angle(float(req["theta"]))
        else:
            tx = float(req["x"])
            ty = float(req["y"])
            self.theta = _wrap_angle(math.atan2(ty - self.y, tx - self.x))
        self.mode = "velocity"
        self.last_event = "face:aligned"
        return {"theta": self.theta, "error": 0.0}

    def _cmd_stand(self, req: dict) -> dict:
        self._pending_transition = None
        self.posture = "standing"
        self.support = "floor"
        self.root_z = UPRIGHT_ROOT_Z
        self.fixture_active = False
        self.mode = "velocity"
        self.last_event = "stand:done"
        return {"posture": self.posture}

    def _cmd_sit(self, req: dict) -> dict:
        name = str(req.get("seat") or "")
        if not name:
            raise ValueError("missing field 'seat': the DEF name of the seat")
        if self.posture != "standing":
            raise ValueError(f"the person is {self.posture}, not standing")
        node = self.nodes.get(name)
        if node is None:
            raise ValueError(f"no node with DEF {name!r} in the world")
        if node["type"] not in ("Sofa", "Chair"):
            raise ValueError(f"{name} is a {node['type']}, which is not a known seat (Chair, Sofa)")
        stand_pt = node.get("stand_point") or node["pose"][:2]
        dist = math.hypot(self.x - stand_pt[0], self.y - stand_pt[1])
        if dist > SEAT_REACH_M:
            raise ValueError(
                f"the person is not in front of {name}: {dist:.2f} m from standing point"
            )
        self.mode = "sit"
        self.posture = "sitting_down"
        target_x = node["pose"][0] + 0.22 * math.cos(node["pose"][2])
        target_y = node["pose"][1] + 0.22 * math.sin(node["pose"][2])
        self._pending_transition = {
            "end_sim_ms": self.sim_ms + SIT_DURATION_MS,
            "target_posture": "seated",
            "target_support": "furniture",
            "target_pose": (target_x, target_y, 0.84, node["pose"][2]),
            "done_event": "sit:seated",
        }
        self.last_event = "sit"
        return {"seat": name, "stand": list(stand_pt), "yaw": node["pose"][2]}

    def _cmd_lie(self, req: dict) -> dict:
        name = str(req.get("bed") or "")
        if not name:
            raise ValueError("missing field 'bed': the DEF name of the bed")
        if self.posture != "standing":
            raise ValueError(f"the person is {self.posture}, not standing")
        node = self.nodes.get(name)
        if node is None:
            raise ValueError(f"no node with DEF {name!r} in the world")
        if node["type"] != "Bed":
            raise ValueError(f"{name} is a {node['type']}, which is not a known bed (Bed)")
        stand_pt = node.get("stand_point") or node["pose"][:2]
        dist = math.hypot(self.x - stand_pt[0], self.y - stand_pt[1])
        if dist > SEAT_REACH_M:
            raise ValueError(
                f"the person is not beside {name}: {dist:.2f} m from standing point"
            )
        self.mode = "sit"
        self.posture = "lying_down"
        self._pending_transition = {
            "end_sim_ms": self.sim_ms + LIE_DURATION_MS,
            "target_posture": "lying",
            "target_support": "furniture",
            "target_pose": (-4.73, 12.44, 0.80, node["pose"][2]),
            "done_event": "lie:lying",
        }
        self.last_event = "lie"
        return {"bed": name, "stand": list(stand_pt)}

    def _cmd_restore(self, req: dict) -> dict:
        if self.posture != "standing":
            raise ValueError(f"the person is {self.posture}, not standing")
        self.restore_calls += 1
        restored = sorted(self._moved_chairs)
        for chair_def, orig_pose in self._moved_chairs.items():
            if chair_def in self.nodes:
                self.nodes[chair_def]["pose"] = list(orig_pose)
        self._moved_chairs.clear()
        self.last_event = "restore"
        return {"restored": restored}

    def _cmd_where(self, req: dict) -> dict:
        defs = req.get("defs", [])
        out = {}
        for name in defs:
            node = self.nodes.get(str(name))
            out[name] = (
                None
                if node is None
                else {"type": node["type"], "pose": list(node["pose"]), "position": node["position"]}
            )
        return {"nodes": out}

    # -- supervised fixture extensions ---------------------------------------
    def _cmd_fixture_pose(self, req: dict) -> dict:
        if not self.supports_fixture_commands:
            raise ValueError("unknown command 'fixture_pose'")
        pose = str(req.get("pose") or "")
        if not pose:
            raise ValueError("missing field 'pose'")
        self.x = float(req["x"])
        self.y = float(req["y"])
        self.root_z = float(req["z"])
        self.theta = _wrap_angle(float(req["yaw"]))
        self.posture = pose
        self.support = str(req.get("support", "floor"))
        self.avatar_visible = bool(req.get("visible", True))
        self.fixture_active = True
        self._pending_transition = None
        self.last_event = f"fixture:{pose}"
        return {
            "pose": [self.x, self.y, self.root_z, self.theta],
            "posture": self.posture,
            "support": self.support,
            "visible": self.avatar_visible,
            "fixture_placement": True,
            "time": self.sim_ms / 1000.0,
        }

    def _cmd_fixture_restore(self, req: dict) -> dict:
        if not self.supports_fixture_commands:
            raise ValueError("unknown command 'fixture_restore'")
        self.fixture_restore_calls += 1
        self.x, self.y, self.root_z, self.theta = self._initial_avatar
        self.posture = "standing"
        self.support = "floor"
        self.avatar_visible = True
        self.fixture_active = False
        self._pending_transition = None
        self.last_event = "fixture:restored"
        return {"restored": True, "pose": [self.x, self.y, self.root_z, self.theta]}

    def _cmd_robot_pose(self, req: dict) -> dict:
        return {"pose": [self.robot_x, self.robot_y, self.robot_z, self.robot_yaw]}

    def _cmd_set_robot_pose(self, req: dict) -> dict:
        if not self.supports_fixture_commands:
            raise ValueError("unknown command 'set_robot_pose'")
        self.robot_x = float(req["x"])
        self.robot_y = float(req["y"])
        self.robot_z = float(req.get("z", self.robot_z))
        self.robot_yaw = _wrap_angle(float(req["yaw"]))
        if "shadow" in self.nodes:
            self.nodes["shadow"]["pose"] = [self.robot_x, self.robot_y, self.robot_yaw]
        return {"pose": [self.robot_x, self.robot_y, self.robot_z, self.robot_yaw]}

    def close(self) -> None:
        self.closed = True


class FakeSupervisorTcpServer:
    """Loopback TCP server serving `FakeSupervisor` over newline-delimited JSON."""

    def __init__(self, supervisor: FakeSupervisor, host: str = "127.0.0.1", port: int = 0) -> None:
        self.supervisor = supervisor
        self.host = host
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, port))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(8)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)

    def start(self) -> "FakeSupervisorTcpServer":
        self._thread.start()
        return self

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except OSError:
                break
            threading.Thread(target=self._serve_client, args=(conn,), daemon=True).start()

    def _serve_client(self, conn: socket.socket) -> None:
        with conn, conn.makefile("rw", encoding="utf-8", newline="\n") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    if not isinstance(req, dict):
                        raise ValueError("command must be a JSON object")
                except ValueError as exc:
                    reply = {"ok": False, "error": f"bad JSON: {exc}"}
                else:
                    reply = self.supervisor.send(**req)
                try:
                    stream.write(json.dumps(reply) + "\n")
                    stream.flush()
                except OSError:
                    return

    def stop(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)

    def __enter__(self) -> "FakeSupervisorTcpServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
