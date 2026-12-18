# Repository similarity pilot

Runs the 10-repository comparison pilot locally. `run_pilot.py` freezes shallow source snapshots, chunks README/code, calculates embedding scores, and asks the local vLLM model for evidence-based pair ratings.

Run from the activated `inference-agent` virtual environment:

```powershell
python run_pilot.py
```

The local model endpoint must be available at `http://localhost:8000/v1`. Results are saved under `outputs/<run-id>/` and input snapshots under `data/`.
