"""
Download Module

Fetches the trained NeuroTrack checkpoint into ``checkpoints/model.pth`` before
evaluation. If the file is already present (e.g. cached from a previous run, or
shipped alongside the code), no download is attempted -- this keeps the module
safe to import even when the evaluation environment has no internet access at
inference time.

The default retrieval is Google Drive via ``gdown``. Replace ``DEFAULT_FILE_ID``
(or pass ``file_id``) with the real Google Drive id of the checkpoint before the
final submission.
"""

import os

# Google Drive file id for the trained checkpoint. REPLACE before submission.
DEFAULT_FILE_ID = "1wSQ58aNt5zncRxHq1PZAZ6nHFwwkoOUF"


def download_checkpoint(file_id=DEFAULT_FILE_ID, checkpoint_dir="./checkpoints"):
    """Return the path to checkpoints/model.pth, downloading it if needed."""
    checkpoint_path = os.path.join(checkpoint_dir, "model.pth")
    os.makedirs(checkpoint_dir, exist_ok=True)

    if os.path.exists(checkpoint_path):
        print("Checkpoint already exists.")
        return checkpoint_path

    # gdown is imported lazily so this module imports cleanly in offline
    # environments where the checkpoint is already cached.
    import gdown

    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, checkpoint_path, quiet=False)

    return checkpoint_path


if __name__ == "__main__":
    download_checkpoint()
