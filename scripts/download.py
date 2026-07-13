"""
Download the final competition checkpoints from Google Drive.

The final runtime is ONNX-first, so ``download_checkpoint`` downloads the ONNX
checkpoint to ``checkpoints/model.onnx``. Running this module downloads both the
ONNX primary checkpoint and the PyTorch fallback checkpoint.
"""

import os
import gdown

ONNX_GOOGLE_DRIVE_FILE_ID = "1FrIqZ6DjVt6Pc4I9eaCjXQIbs-X68YSM"
PYTORCH_GOOGLE_DRIVE_FILE_ID = "1vNH7ujVKpPFjlbHSNsBOGoSS6xrjE_Ou"

ONNX_CHECKPOINT_FILENAME = "model.onnx"
PYTORCH_CHECKPOINT_FILENAME = "model.pth"


def download_checkpoint(
    file_id=ONNX_GOOGLE_DRIVE_FILE_ID,
    checkpoint_dir="./checkpoints",
    filename=ONNX_CHECKPOINT_FILENAME,
):
    """
    Download checkpoint if it does not exist.

    Recommended:
        Google Drive + gdown

    Return:
        checkpoint_path
    """

    checkpoint_path = os.path.join(
        checkpoint_dir,
        filename,
    )

    os.makedirs(
        checkpoint_dir,
        exist_ok=True,
    )

    if os.path.exists(checkpoint_path):

        print("Checkpoint already exists.")

        return checkpoint_path


    # Example link:
    # https://drive.google.com/file/d/FILE_ID/view
    # put your file id instead

    url = (
        f"https://drive.google.com/uc?id={file_id}"
    )

    gdown.download(
        url,
        checkpoint_path,
        quiet=False,
    )

    return checkpoint_path


def download_pytorch_checkpoint(checkpoint_dir="./checkpoints"):
    return download_checkpoint(
        PYTORCH_GOOGLE_DRIVE_FILE_ID,
        checkpoint_dir=checkpoint_dir,
        filename=PYTORCH_CHECKPOINT_FILENAME,
    )


def download_all_checkpoints(checkpoint_dir="./checkpoints"):
    return {
        "onnx": download_checkpoint(checkpoint_dir=checkpoint_dir),
        "pytorch": download_pytorch_checkpoint(checkpoint_dir=checkpoint_dir),
    }


if __name__ == "__main__":
    download_all_checkpoints()
