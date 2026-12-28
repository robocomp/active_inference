"""Supervisor wire protocol, clock pairing, and heartbeat tracking for Stage 1 rig.

Compatible with `webots-shadow/worlds/avatar/controllers/human_walker/human_client.py`
(newline-delimited JSON over TCP) plus optional private-world supervisor fixture commands.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import socket
import time
from typing import Callable, List, Optional, Tuple


MAX_CLOCK_DISCONTINUITY_MS = 100
MAX_HEARTBEAT_GAP_MS = 2000
HEARTBEAT_INTERVAL_MS = 1000


class SupervisorError(RuntimeError):
    """Base error for supervisor communication or protocol failures."""


class SupervisorProtocolError(SupervisorError):
    """Malformed reply, closed socket, or rejected command."""


class InterruptedMissionError(SupervisorError):
    """Another client took over the avatar (`command` counter changed unexpectedly)."""


class HeartbeatError(SupervisorError):
    """Supervisor heartbeat was absent, stalled (>2000 ms), or simulation did not step."""


class ClockDiscontinuityError(SupervisorError):
    """Paired host epoch vs monotonic clocks jumped by >100 ms."""


@dataclass(frozen=True)
class ClockPair:
    sim_ms: int
    host_epoch_ms: int
    host_mono_ms: int
    trial_ms: int
    reason: str
    discontinuity_ms: int

    def to_dict(self) -> dict:
        return {
            "sim_ms": self.sim_ms,
            "host_epoch_ms": self.host_epoch_ms,
            "host_mono_ms": self.host_mono_ms,
            "trial_ms": self.trial_ms,
            "reason": self.reason,
            "discontinuity_ms": self.discontinuity_ms,
        }


class ClockPairer:
    """Pairs simulator time, host epoch time, and host monotonic time.

    Normalizes host epoch capture timestamps into trial monotonic time via linear
    interpolation between paired samples and rejects discontinuities > 100 ms.
    """

    def __init__(
        self,
        *,
        epoch_ms_fn: Optional[Callable[[], int]] = None,
        mono_ms_fn: Optional[Callable[[], int]] = None,
        max_discontinuity_ms: int = MAX_CLOCK_DISCONTINUITY_MS,
    ) -> None:
        self._epoch_ms_fn = epoch_ms_fn or (lambda: time.time_ns() // 1_000_000)
        self._mono_ms_fn = mono_ms_fn or (lambda: time.monotonic_ns() // 1_000_000)
        self.max_discontinuity_ms = max_discontinuity_ms
        self.t0_mono_ms: Optional[int] = None
        self.pairs: List[ClockPair] = []
        self.discontinuities: List[ClockPair] = []
        self.max_observed_discontinuity_ms: int = 0

    def set_time_zero(self, mono_ms: Optional[int] = None) -> int:
        self.t0_mono_ms = self._mono_ms_fn() if mono_ms is None else int(mono_ms)
        return self.t0_mono_ms

    def record(self, sim_time_s: float, reason: str) -> ClockPair:
        host_epoch_ms = int(self._epoch_ms_fn())
        host_mono_ms = int(self._mono_ms_fn())
        if self.t0_mono_ms is None:
            self.t0_mono_ms = host_mono_ms
        trial_ms = host_mono_ms - self.t0_mono_ms
        sim_ms = int(round(sim_time_s * 1000.0))

        discontinuity_ms = 0
        if self.pairs:
            prev = self.pairs[-1]
            d_mono = host_mono_ms - prev.host_mono_ms
            d_epoch = host_epoch_ms - prev.host_epoch_ms
            discontinuity_ms = abs(d_mono - d_epoch)
            if discontinuity_ms > self.max_observed_discontinuity_ms:
                self.max_observed_discontinuity_ms = discontinuity_ms

        pair = ClockPair(
            sim_ms=sim_ms,
            host_epoch_ms=host_epoch_ms,
            host_mono_ms=host_mono_ms,
            trial_ms=trial_ms,
            reason=reason,
            discontinuity_ms=discontinuity_ms,
        )
        self.pairs.append(pair)
        if discontinuity_ms > self.max_discontinuity_ms:
            self.discontinuities.append(pair)
        return pair

    def epoch_to_trial_ms(self, host_epoch_ms: int) -> int:
        """Interpolate a host epoch timestamp (ms) into trial monotonic time (ms).

        Raises ClockDiscontinuityError if the bracketing interval exceeds
        `max_discontinuity_ms` or if clock pairs are missing/non-monotonic.
        """
        if len(self.pairs) < 2:
            raise ClockDiscontinuityError("Need at least two clock pairs to interpolate")

        # Locate bracketing interval [p0, p1] (or extrapolate from nearest edge pair).
        p0, p1 = self.pairs[0], self.pairs[1]
        for idx in range(len(self.pairs) - 1):
            a, b = self.pairs[idx], self.pairs[idx + 1]
            if a.host_epoch_ms <= host_epoch_ms <= b.host_epoch_ms:
                p0, p1 = a, b
                break
            if host_epoch_ms > b.host_epoch_ms:
                p0, p1 = a, b

        if p1.discontinuity_ms > self.max_discontinuity_ms:
            raise ClockDiscontinuityError(
                f"Clock discontinuity {p1.discontinuity_ms} ms exceeds "
                f"{self.max_discontinuity_ms} ms limit"
            )
        span_epoch = p1.host_epoch_ms - p0.host_epoch_ms
        if span_epoch <= 0:
            raise ClockDiscontinuityError("Non-increasing host epoch clock pairs")
        span_trial = p1.trial_ms - p0.trial_ms
        frac = (host_epoch_ms - p0.host_epoch_ms) / float(span_epoch)
        return int(round(p0.trial_ms + frac * span_trial))


class SupervisorTransport:
    """Abstract transport matching `human_walker`'s JSON protocol + fixture hooks."""

    def send(self, **command) -> dict:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def fresh_reconnect(self) -> "SupervisorTransport":
        """Return a fresh transport for cancellation cleanup if the active one broke."""
        return self

    def advance_time(self, delta_ms: int) -> None:
        """Advance clock during polling: real transports sleep; fakes step deterministically."""
        if delta_ms > 0:
            time.sleep(delta_ms / 1000.0)

    def host_epoch_ms(self) -> int:
        return time.time_ns() // 1_000_000

    def host_mono_ms(self) -> int:
        return time.monotonic_ns() // 1_000_000

    # Convenience wrappers mirroring `HumanClient`
    def ping(self) -> dict:
        return self.send(cmd="ping")

    def state(self) -> dict:
        return self.send(cmd="state")

    def stop(self) -> dict:
        return self.send(cmd="stop")

    def stand(self) -> dict:
        return self.send(cmd="stand")

    def restore(self) -> dict:
        return self.send(cmd="restore")

    def teleport(self, x: float, y: float, theta: Optional[float] = None) -> dict:
        cmd = {"cmd": "teleport", "x": float(x), "y": float(y)}
        if theta is not None:
            cmd["theta"] = float(theta)
        return self.send(**cmd)

    def sit(self, seat: str) -> dict:
        return self.send(cmd="sit", seat=seat)

    def lie(self, bed: str) -> dict:
        return self.send(cmd="lie", bed=bed)

    def face(self, x: Optional[float] = None, y: Optional[float] = None, theta: Optional[float] = None) -> dict:
        if theta is not None:
            return self.send(cmd="face", theta=float(theta))
        return self.send(cmd="face", x=float(x), y=float(y))

    def where(self, *defs: str) -> dict:
        return self.send(cmd="where", defs=list(defs))

    # Optional private-world supervisor fixture commands
    def fixture_pose(
        self,
        *,
        pose: str,
        x: float,
        y: float,
        z: float,
        yaw: float,
        support: str,
        visible: bool = True,
    ) -> dict:
        return self.send(
            cmd="fixture_pose",
            pose=pose,
            x=float(x),
            y=float(y),
            z=float(z),
            yaw=float(yaw),
            support=support,
            visible=bool(visible),
        )

    def fixture_restore(self) -> dict:
        return self.send(cmd="fixture_restore")

    def robot_pose(self) -> dict:
        return self.send(cmd="robot_pose")

    def set_robot_pose(self, x: float, y: float, z: float, yaw: float) -> dict:
        return self.send(cmd="set_robot_pose", x=float(x), y=float(y), z=float(z), yaw=float(yaw))

    def __enter__(self) -> "SupervisorTransport":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class TcpSupervisorClient(SupervisorTransport):
    """Newline-delimited JSON TCP client compatible with `human_walker`."""

    def __init__(self, host: str = "127.0.0.1", port: int = 4321, timeout: float = 5.0) -> None:
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        try:
            self._socket = socket.create_connection((self.host, self.port), timeout=self.timeout)
            self._stream = self._socket.makefile("rw", encoding="utf-8", newline="\n")
        except OSError as exc:
            raise SupervisorProtocolError(
                f"Cannot connect to supervisor at {self.host}:{self.port}: {exc}"
            ) from exc

    def send(self, **command) -> dict:
        try:
            self._stream.write(json.dumps(command) + "\n")
            self._stream.flush()
            line = self._stream.readline()
        except OSError as exc:
            raise SupervisorProtocolError(f"Supervisor TCP I/O failed: {exc}") from exc
        if not line:
            raise SupervisorProtocolError("Supervisor closed the connection")
        try:
            reply = json.loads(line)
        except ValueError as exc:
            raise SupervisorProtocolError(f"Invalid JSON reply from supervisor: {exc}") from exc
        if not isinstance(reply, dict):
            raise SupervisorProtocolError("Supervisor reply must be a JSON object")
        return reply

    def fresh_reconnect(self) -> "TcpSupervisorClient":
        return TcpSupervisorClient(self.host, self.port, timeout=self.timeout)

    def close(self) -> None:
        try:
            self._stream.close()
        except OSError:
            pass
        try:
            self._socket.close()
        except OSError:
            pass
