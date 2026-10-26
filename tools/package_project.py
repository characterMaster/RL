"""Build a portable Colab bundle without virtualenvs, caches, or model weights."""
from pathlib import Path
import argparse
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="dist/rlvr-audit-colab.zip")
    args = parser.parse_args()
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    directories = [ROOT / name for name in ("src", "configs", "tests", "tools", "notebooks", "docs")]
    files = list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")) + list(ROOT.glob("requirements*.txt")) + [ROOT / ".gitignore"]
    for directory in directories:
        files.extend(p for p in directory.rglob("*") if p.is_file() and "__pycache__" not in p.parts and ".ipynb_checkpoints" not in p.parts)
    # The small prepared dataset is useful on Colab; the raw 490k-row cache is not included.
    for name in ("data/countdown-v1", "results/demo-local/analysis"):
        directory = ROOT / name
        if directory.exists():
            files.extend(p for p in directory.rglob("*") if p.is_file())
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, Path("rlvr-p4-diversity-audit-main") / path.relative_to(ROOT))
    print(f"Packaged {len(set(files))} files: {destination} ({destination.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
