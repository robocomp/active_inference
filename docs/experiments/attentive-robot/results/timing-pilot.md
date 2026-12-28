# Earlier recording diagnostic · 2026-12-28

From the repository root on the recording host, run

```bash
python3 tools/attentive_robot/replay.py ~/avatar-tests/live-orientation-Ly1pUw/{warm_stack,run4}
```

Time from phase start to the first qualifying streak in milliseconds for the earlier three-second solo floor phases follows.

| Recording | Prone | Supine | Side |
|---|---:|---:|---:|
| warm_stack | 2298 | 1225 | missed |
| run4 | missed | 1198 | 2975 |

The diagnostic used real capture stamps, accepted room-frame fits and current lying scores. It assumed perfect support evidence, zero delivery delay and one continuous encounter across tracker changes. The two recordings used different warm-ups. No question was delivered. Four of six phases met the timing threshold, with one trigger just 25 ms before the scene changed. Inspect observation gaps and fit rejection in the pilot before adapting dwell time. These traces cannot measure false alarms, response quality or six-second check-in performance.
