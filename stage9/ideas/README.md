# Stage 9 ideas & derivations

Working area for parallel optimization investigations of EIGRN-Human (m5).
Each agent owns its own files (prefix by topic) to avoid conflicting edits.

## GPU tests: ALWAYS use the lock

The GPU is shared and currently also used by the user's training workload.
Never run a GPU command directly. Use:

```bash
python3 stage9/tools/gpu_lock.py status
python3 stage9/tools/gpu_lock.py run --min-free-gib 6 -- <cmd...>
```

This serializes agents (flock, auto-releases on crash) and waits for free VRAM.
If VRAM is insufficient, wait/timeout rather than forcing a run; prefer small
smoke tests (short sequence, tiny config, few steps) and keep runs short.
Do not modify the running training process or kill other workloads.
