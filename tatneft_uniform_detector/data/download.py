"""Download dataset files from DVC or Hugging Face Hub without auth."""

from pathlib import Path

import fire
from dvc.repo import Repo
from huggingface_hub import snapshot_download

from tatneft_uniform_detector.data.constants import DataConstants, DownloadConstants


def _has_local_dataset(data_dir: Path) -> bool:
    """Return True if the expected dataset files already exist locally."""
    return (data_dir / DataConstants.METADATA_FILENAME.value).is_file() or (
        data_dir / "train"
    ).is_dir()


def download_data(
    repo_id: str = DownloadConstants.DEFAULT_REPO_ID.value,
    output_dir: str | Path = DownloadConstants.DEFAULT_OUTPUT_DIR.value,
    revision: str | None = DownloadConstants.DEFAULT_REVISION.value,
) -> Path:
    """Download a Hugging Face dataset repository snapshot without auth.

    Args:
        repo_id: Hugging Face dataset identifier (e.g. ``owner/dataset``).
        output_dir: Local directory where dataset files will be stored.
        revision: Optional branch name, tag, or commit hash to download.

    Returns:
        Path to the local directory containing the downloaded dataset.
    """
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded_path = snapshot_download(
        repo_id=repo_id,
        repo_type=DownloadConstants.DATASET_REPO_TYPE.value,
        local_dir=target_dir,
        revision=revision,
        token=False,
    )
    return Path(downloaded_path)


def ensure_data(
    data_dir: str | Path = DownloadConstants.DEFAULT_OUTPUT_DIR.value,
    repo_id: str = DownloadConstants.DEFAULT_REPO_ID.value,
    revision: str | None = DownloadConstants.DEFAULT_REVISION.value,
    use_dvc: bool = True,
) -> Path:
    """Ensure the dataset exists locally, pulling via DVC or Hugging Face.

    Args:
        data_dir: Target local directory for the dataset.
        repo_id: Hugging Face dataset identifier.
        revision: Pinned Hugging Face branch name, tag, or commit hash.
        use_dvc: Attempt ``dvc pull`` via the DVC Python API before falling
            back to Hugging Face Hub.

    Returns:
        Path to the available local dataset directory.
    """
    target_dir = Path(data_dir)
    if _has_local_dataset(target_dir):
        return target_dir

    if use_dvc and DownloadConstants.DVC_DIR.value.is_dir():
        try:
            with Repo(".") as repo:
                repo.pull(targets=[str(target_dir)])
        except Exception as exc:
            print(f"DVC pull failed ({exc}); falling back to Hugging Face download.")

    if _has_local_dataset(target_dir):
        return target_dir

    return download_data(repo_id=repo_id, output_dir=target_dir, revision=revision)


def main() -> None:
    """CLI entry point for dataset downloading."""
    fire.Fire(download_data)


if __name__ == "__main__":
    main()
