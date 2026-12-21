#!/usr/bin/env python3
"""Explicit calibration-only request; run with the existing .venv-srm Python."""
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from vtclip._srm_diagnostics import diagnose

if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    def checkpoint(qc, model_path, changes):
        print(json.dumps({"checkpoint": qc, "model_path": str(model_path) if model_path is not None else None,
                          "mapping_stability": changes}, allow_nan=False), flush=True)
        if sys.stdin.readline().strip() != "continue":
            raise ValueError("Checkpoint consumer stopped before acknowledgement")
        if model_path is not None: model_path.unlink(missing_ok=True)
    diagnose(request, checkpoint_callback=checkpoint if request.get("checkpoint_iterations") else None)
