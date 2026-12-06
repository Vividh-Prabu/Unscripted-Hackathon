import argparse
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()


def resolve_dataset_id(cli_dataset_id: str | None) -> str:
    if cli_dataset_id:
        return cli_dataset_id
    env_id = os.environ.get("DATASET_ID")
    if env_id:
        return env_id
    id_file = Path(__file__).parent / "dataset_id.txt"
    if id_file.exists():
        return id_file.read_text(encoding="utf-8").strip()
    raise RuntimeError("No dataset_id found. Run 01_invent_dataset.py first or pass --dataset-id.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PAINAD scorer with Adaption AutoScientist")
    parser.add_argument("--dataset-id", help="Adaption dataset_id (defaults to dataset_id.txt)")
    parser.add_argument("--model", help="Optional base model ID from autoscientist.list_models()")
    parser.add_argument("--list-models", action="store_true", help="List available base models and exit")
    args = parser.parse_args()

    if not os.environ.get("ADAPTION_API_KEY"):
        raise RuntimeError("ADAPTION_API_KEY is not set. Export it in your shell or add it to .env.")

    client = Adaption()

    if args.list_models:
        models_resp = client.autoscientist.list_models()
        print("Available AutoScientist base models:")
        for m in models_resp.models:
            print(f" - {m.id}")
        return

    dataset_id = resolve_dataset_id(args.dataset_id)
    print(f"Checking dataset {dataset_id}...")

    while True:
        ds = client.datasets.get(dataset_id)
        print(f"Dataset status: {ds.status} | Rows: {ds.row_count}")
        if ds.status == "succeeded":
            break
        if ds.status == "failed":
            raise RuntimeError(f"Dataset {dataset_id} failed.")
        time.sleep(10)

    print(f"Launching AutoScientist training on dataset: {dataset_id}")

    kwargs = {"dataset_id": dataset_id}
    if args.model:
        kwargs["model"] = args.model

    run = client.autoscientist.create(**kwargs)
    print(f"Run started: {run.id} (status: {run.status})")

    run_file = Path(__file__).parent / "run_id.txt"
    run_file.write_text(run.id, encoding="utf-8")

    while True:
        current = client.autoscientist.get(run.id)
        print(
            f"Status: {current.status} | "
            f"Iterations: {current.iterations_completed}/{current.max_iterations} | "
            f"Best win rate: {current.best_win_rate}"
        )
        if current.status == "succeeded":
            print(f"Training complete! Run ID saved to {run_file}")
            break
        if current.status in ("failed", "cancelled"):
            raise RuntimeError(f"AutoScientist run {current.status}: {getattr(current, 'error', 'unknown error')}")
        time.sleep(30)


if __name__ == "__main__":
    main()
