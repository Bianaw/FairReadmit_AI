"""Stage D - web application for the final model of stage C.

Run from the repository root (after stage C, which saves the final model):
    python scripts/04_app.py              # http://127.0.0.1:5000
    python scripts/04_app.py --port 8000

The app loads outputs/models/final_model.joblib and
outputs/tables/selected_final_model.json as they are. It does not need the
dataset, and it does not train or re-select anything.

  /                 Dashboard (stage E: FairReadmit AI interface, read from outputs/tables)
  /predict          multi-step form -> prediction, age-group threshold, TreeSHAP explanation
  /fairness /models /dataset /about   research screens
  /api/predict      POST JSON with the input fields -> JSON result
  /api/model-info   model card + allowed values of every input
"""
import argparse
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from readmission_fairness.webapp import create_app  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    # On Windows a second server can bind the same port without an error, and the
    # OLD one keeps answering (old templates, new static files). Refuse instead.
    with socket.socket() as s:
        s.settimeout(0.5)
        if s.connect_ex((args.host, args.port)) == 0:
            sys.exit(f"Port {args.port} is already in use (an earlier server is probably still "
                     f"running). Stop it first, or use --port <other>.")
    create_app().run(host=args.host, port=args.port, debug=False)
