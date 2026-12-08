import os
import tarfile
from pathlib import Path
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()


def main() -> None:
    if not os.environ.get("ADAPTION_API_KEY"):
        raise RuntimeError("ADAPTION_API_KEY is not set.")

    run_file = Path(__file__).parent / "run_id.txt"
    run_id = run_file.read_text(encoding="utf-8").strip()

    client = Adaption(timeout=600.0)
    run = client.autoscientist.get(run_id)
    if run.status != "succeeded":
        raise RuntimeError(f"Run {run_id} is not complete (status={run.status})")
    if not getattr(run, "download_available", True):
        raise RuntimeError(f"Checkpoint not available for run {run_id}")

    archive_path = Path(__file__).parent / "best-checkpoint.tgz"
    extract_dir = Path(__file__).parent / "best-checkpoint"

    print(f"Downloading checkpoint for {run_id} ({run.model}, win rate={run.best_win_rate})...")
    with client.autoscientist.with_streaming_response.download(run.id) as response:
        response.stream_to_file(str(archive_path))

    extract_dir.mkdir(exist_ok=True)
    with tarfile.open(archive_path, "r:*") as tar:
        tar.extractall(path=extract_dir)

    print(f"Extracted checkpoint to {extract_dir}")


if __name__ == "__main__":
    main()
