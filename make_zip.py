"""Create a clean distributable ZIP of this project.

Run from the project folder: python make_zip.py
The archive excludes virtual environments, caches, Git metadata and nested ZIPs,
but includes the dataset, trained model, cleaned data, reports, tests and docs.
"""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT.parent / f"{ROOT.name}.zip"
EXCLUDED_DIRS = {".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "htmlcov"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp"}

with ZipFile(OUTPUT, "w", compression=ZIP_DEFLATED, compresslevel=8) as archive:
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path == OUTPUT:
            continue
        relative = path.relative_to(ROOT)
        if any(part in EXCLUDED_DIRS for part in relative.parts):
            continue
        if path.suffix.lower() in EXCLUDED_SUFFIXES or path.suffix.lower() == ".zip":
            continue
        archive.write(path, Path(ROOT.name) / relative)

print(f"Created: {OUTPUT}")
print(f"Size: {OUTPUT.stat().st_size / (1024 * 1024):.2f} MB")
