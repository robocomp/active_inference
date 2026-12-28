# Stage 1 observer and private check-in

Run from the repository root. The offline exercise runs each plan entry in a fake supervisor and feeds synthetic sensor inputs through the geometry producer, episode detector and dialogue transport. The same canonical poses are reused across views. This checks integration and failure accounting. It cannot measure perception accuracy.

```bash
python3 -m unittest tools.attentive_robot.session.test_session
```

The test keeps observations and actions separate from the rig's original hashed artifacts. It injects a wrong target and missed detections. One miss is recorded but allowed under the frozen 17/18 gate. Two misses fail. The score remains in fixture mode.

## Fixed-camera pilot

The host-local test directory contains the Webots fixture, supervisor, DDS sender, tap, private stack launcher and run logs. It depends on this checkout and the existing simulator installation. The following commands inspect files only.

```bash
D="$HOME/avatar-tests/attentive-x8NoL7"
python3 -m tools.attentive_robot.session.preflight "$D"
python3 -m tools.attentive_robot.session.audit "$D"/p[1-4] "$D"/q[1-4]
```

The preflight fingerprints the current files. Check port 15592 and DDS domains 92–94 for exclusive use before launching. The graph must be disposable. Only the operator should run a pilot. In the private directory, use a unique new trial folder name per invocation. For example, with the simulator available, run

```bash
cd "$D"
bash pilot20 "supine-$(date +%s)" 2 supine_help-0
```

Use 1 with prone_ok-0 for face down or 3 with side_silent-0 for silence. For the raised control set RAISED=1 and use 2 with bed-0. The control is a box, with no semantic bed model. The fixed camera and room transforms are test fixtures. The 20 Hz sender takes every other Webots capture. Retina still requests auxiliary rotation at 10 Hz. The geometry tap requests 6 Hz. Do not mix a fresh trial with a previous trial's geometry or clock records.

The launcher invokes the check-in module on a private directory with growing readings.jsonl and geometry.jsonl. Trial zero is host monotonic milliseconds. The observer derives the question from sensor evidence only. The avatar script selects what to answer after delivery. A fresh surprise must be no more than 500 ms old. A reply is delivered after one second or silence closes after eight seconds. The private text exchange is logged locally. No language-agent mission or actuator command is sent.

The audit reads the supervisor's truth stream only after the pilot. It checks observed action consistency and evidence timing and reports gaps between Retina captures, including boundaries. It does not create a live score. For the full apartment trial use the [protocol](../../../docs/experiments/attentive-robot/stages/01-surprise-dialogue.md) and its separate live prerequisites.
