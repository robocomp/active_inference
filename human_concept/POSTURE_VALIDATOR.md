# Validating a posture against readings

The existing C++ recognizer remains the only publisher of posture and motion to WM and LTHM. With `HumanConcept.PostureShadow = true`, the worker can explain any named class or tag from [the repertoire](etc/postures.json). Set it to false and restart for current-only posture recognition. The separate `HumanConcept.Shadow` switch controls the experimental skeleton fitter. No LA changes are required.

## Capture and replay

From the repository root build with `cmake --build human_concept/build -j3`. Use a fresh private directory and start only one human worker on the live domain. Start WM and Retina as described in [SHADOW.md](SHADOW.md). This example runs the worker in the foreground. Stop it after the demonstration.

```bash
run=$(mktemp -d)
echo "$run"
cp human_concept/etc/postures.json "$run/original.json"
(
  cd human_concept
  export CORTEX_HUMAN_SHADOW_DIR="$run"
  export CORTEX_POSTURE_TARGET=prone_near_floor
  export CORTEX_POSTURE_RECORD="$run/readings.jsonl"
  exec bin/human_concept etc/config.toml
)
```

The two environment variables are independent. Omit `CORTEX_POSTURE_RECORD` for live explanations without a persistent recording. Omit `CORTEX_POSTURE_TARGET` to record for later analysis without per-feature explanations. Live output is in `posture_comparisons.json` in the shadow directory. Look at `rows[-1]` for the latest comparison.

The optional JSONL archive is created owner-only and refuses to overwrite an existing file. It grows throughout the run and contains sensitive skeletal data for every observed person. Keep it private and delete it when finished. It stores the fitted BODY_18 joints after visibility masking, optional confidence, threshold, per-joint posterior positional spread in mm (−1 unavailable), fit rejection, room validity, IDs, capture stamp, fit time and baseline comparison. Missing coordinates are null. No RGB or depth images are stored. Check `dropped` for queue loss. Entirely missed detections produce no reading.

Use a copy to [edit or add a definition](RECOGNITION.md#add-a-posture-without-rebuilding), then replay all frames in order to warm up the temporal filter. Substitute the new target name as needed.

```bash
cp "$run/original.json" "$run/trial.json"
human_concept/bin/posture_validate "$run/trial.json" prone_near_floor "$run/readings.jsonl" > "$run/reports.jsonl"
head -1 "$run/reports.jsonl" | python3 -m json.tool
```

The CLI runs offline without DDS. It ignores previously computed labels when evaluating the trial rules. It uses a fixed repertoire for the entire replay and maintains independent histories by node and tracker. For exact comparisons record one unchanged repertoire per run. Original `seconds` drive smoothing and hold time. Use `stamp` in capture milliseconds for annotations. Legacy JSONL output from `tests/replay_shadow.sh` uses reconstructed fits, synthetic timestamps and no original confidence masks. The CLI flags these rows as legacy.

## Read the evidence

Each report contains base class scores, tag scores, the winning label and a target verdict. Under `terms` inspect the target and its parent separately for each supported leg. For example, `terms.prone_near_floor.right.chest_z` gives the measurement, mean, width, energy and compatibility. Energy is half the squared standardized deviation. Compatibility is exp(−energy). The score uses the fitted point estimate. Confidence gates visibility. The reported joint spreads do not account for global alignment or floor uncertainty and are diagnostic only.

- **Compatible** means the base class won and any target tag met its score and hold conditions.
- **Incompatible** means another class won or the tag scored below 0.5.
- **Pending** means the tag currently matches but needs more time.
- **Undetermined** covers missing evidence, ambiguous classes, held fits or unavailable room fits. Check `reason` and null measurements. Legs with insufficient support are omitted.

For a signed chest constraint, `reversed_tag_score` tests the opposite chest direction at the same height and limb geometry. `orientation_sensitive` flags a change across the tag threshold. It does not resolve anatomical ordering, measure gaze or confirm ground contact. The verdict still describes the supplied ordering.

## Label episodes and measure performance

Create `$run/labels.json` with independently observed positive and negative intervals. Replace the example node string, tracker and capture stamps with values from the recording and synchronized mission log. Use disjoint half-open intervals per track.

```json
{
  "target": "prone_near_floor",
  "intervals": [
    {"node":"42","tracker":3,"start_ms":1000,"end_ms":3000,"positive":true},
    {"node":"42","tracker":3,"start_ms":4000,"end_ms":6000,"positive":false}
  ]
}
```

```bash
python3 human_concept/tools/posture_metrics.py "$run/reports.jsonl" "$run/labels.json"
```

Coverage is the fraction of labelled samples with a decision. Decided accuracy, precision and recall exclude pending and undetermined readings. Positive sample hit rate includes both in the denominator. The report lists episodes with no readings, false alarms, first match delay from interval onset and changes into or out of a match within an episode. Changes across gaps longer than 750 ms are excluded. Frame counts are correlated and do not estimate the number of independent trials. Check empty intervals and detector misses separately.

## Experiment on 2026-12-28

Six synthetic two-second holds at 10 Hz tested the supplied prone tag. The last two intervals deliberately exchange both sides of the skeleton.

| Ground truth and input | Matches / 20 | Other outcomes |
|---|---:|---|
| Prone near floor | 15 | 5 pending, first match at 500 ms |
| Supine near floor | 0 | 20 incompatible |
| Prone on a raised surface | 0 | 20 incompatible |
| Prone with one shoulder masked | 0 | 20 undetermined |
| Prone with swapped sides | 0 | 20 false negatives |
| Supine with swapped sides | 15 | 15 false positives and 5 pending |

All 30 matches were orientation-sensitive, including the 15 correct ones. Across this deliberately adversarial mix the engine made decisions on 90/120 samples, with 55/90 correct. The priority before using a directed posture as evidence for action is to resolve or marginalize left/right ambiguity. A newly added `lying_high` tag replayed on the very same archive identified the elevated hold after 200 ms, with 18 matches and no false positives.

The Webots turn dataset contains three upright avatars with simulator shoulder heights above 1.2 m and hip heights above 0.8 m. All 1,117 available reconstructed fits classified as standing and none triggered prone. The other 83 of 1,200 frames lack selected detections. No prone ground truth exists in this dataset. Live Webots floor poses and real-person accuracy remain untested.

### Reproduce from the repository root

```bash
python3 human_concept/tests/posture_validator.py
python3 human_concept/tests/smoke_recognition.py
python3 human_concept/tests/smoke_recognition.py --current-only
# Optional external Webots data under ~/avatar-tests/orientation-20261228/novel
out=$(mktemp -d)
bash human_concept/tests/replay_shadow.sh > "$out/poses.jsonl"
python3 human_concept/tests/posture_validator.py "$out/poses.jsonl"
bash human_concept/tests/test_postures.sh "$out/poses.jsonl"
```

The private-domain smoke test uses DDS domain 86 and checks replay equivalence, runtime rule replacement, invalid definition recovery and WM isolation. Current-only mode must create neither a comparison snapshot nor an archive.
