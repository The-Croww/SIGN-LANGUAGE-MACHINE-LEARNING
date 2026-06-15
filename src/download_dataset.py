"""Download dataset from Kaggle using kagglehub."""
import kagglehub
import os
import shutil
import argparse


def download_dataset(dataset_name: str, target_dir: str):
    """Download dataset from Kaggle and organize it."""
    print(f"Downloading dataset: {dataset_name}")
    path = kagglehub.dataset_download(dataset_name)
    print(f"Dataset downloaded to: {path}")

    items = os.listdir(path)
    print(f"Contents of downloaded folder: {items}")

    os.makedirs(target_dir, exist_ok=True)

    for item in items:
        src = os.path.join(path, item)
        dst = os.path.join(target_dir, item)

        if os.path.isdir(src):
            if os.path.exists(dst):
                merge_directories(src, dst)
            else:
                shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        print(f"  Copied: {item}")

    print(f"\nDataset organized at: {os.path.abspath(target_dir)}")
    return target_dir


def merge_directories(src, dst):
    """Merge src into dst (skip duplicates, prefer existing)."""
    for item in os.listdir(src):
        src_item = os.path.join(src, item)
        dst_item = os.path.join(dst, item)
        if not os.path.exists(dst_item):
            if os.path.isdir(src_item):
                shutil.copytree(src_item, dst_item)
            else:
                shutil.copy2(src_item, dst_item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download ASL dataset from Kaggle")
    parser.add_argument(
        "--dataset",
        type=str,
        default="ayuraj/asl-dataset",
        help="Kaggle dataset identifier"
    )
    parser.add_argument(
        "--target",
        type=str,
        default="data",
        help="Target directory to organize dataset"
    )
    args = parser.parse_args()
    download_dataset(args.dataset, args.target)