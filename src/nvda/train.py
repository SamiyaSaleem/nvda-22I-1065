from __future__ import annotations
import argparse
import json
import logging
from .agent import Agent
from .config import load_settings
from .data import df_to_bars, load_csv, validate_bars
from .policy import load_policy

logging.basicConfig(level="INFO", format="%(levelname)s %(name)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="CSV path (default: DATASET_PATH)")
    parser.add_argument("--trigger", default="manual")
    parser.add_argument("--data-version", help="label recorded in MLflow (e.g. data-v1)")
    args = parser.parse_args()

    settings = load_settings()
    policy = load_policy(settings.data_mode)
    agent = Agent(settings, policy, client=object() if settings.is_replay else None)
    if settings.is_replay and not args.data:
        history = agent.store.history()
        version = args.data_version or "replay-visible"
    else:
        path = args.data or settings.dataset_path
        history = validate_bars(df_to_bars(load_csv(path))).valid
        version = args.data_version or f"csv-md5:{Agent._md5(path)}"
    result = agent.retrain({"trigger": args.trigger, "evidence_id": None, "event_id": None}, history, version)
    summary = {k: result.get(k) for k in ("status", "version", "candidate_id", "selected_model", "model_sha256",
                                         "mlflow_run_id", "label_cutoff", "n_labels", "data_version")}
    summary["gate"] = (result.get("gate") or {}).get("checks")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
