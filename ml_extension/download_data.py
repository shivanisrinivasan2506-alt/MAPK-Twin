"""Download public Cell Model Passports mutation and GDSC2 drug-response data.

Run from the MAPK-Twin project root:
    python -m ml_extension.download_data

Files are downloaded to ml_extension/data/raw/.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

RAW = Path(__file__).resolve().parent / "data" / "raw"
FILES = {
    "model_list_latest.csv.gz": "https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz",
    "model_dataset_availability_latest.csv.gz": "https://cog.sanger.ac.uk/cmp/download/model_dataset_availability_latest.csv.gz",
    "mutations_summary_latest.csv.gz": "https://cog.sanger.ac.uk/cmp/download/mutations_summary_latest.csv.gz",
    "GDSC2_fitted_dose_response_27Oct23.xlsx": "https://cog.sanger.ac.uk/cancerrxgene/GDSC_release8.5/GDSC2_fitted_dose_response_27Oct23.xlsx",
}


def download(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists() and destination.stat().st_size > 0 and not force:
        print(f"[skip] {destination.name} already exists ({destination.stat().st_size:,} bytes)")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "MAPK-Twin-educational-project/1.0"})
    last_error = None
    for attempt in range(1, 4):
        try:
            print(f"[download] {destination.name} (attempt {attempt}/3)")
            with urlopen(request, timeout=90) as response, tmp.open("wb") as out:
                total_header = response.headers.get("Content-Length")
                total = int(total_header) if total_header and total_header.isdigit() else None
                downloaded = 0
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
            if downloaded < 100:
                raise RuntimeError(f"Download unexpectedly small ({downloaded} bytes); check URL/response.")
            if total is not None and downloaded != total:
                raise RuntimeError(f"Incomplete download: received {downloaded}, expected {total} bytes.")
            tmp.replace(destination)
            print(f"[ok] {destination.name}: {downloaded:,} bytes")
            return
        except (HTTPError, URLError, TimeoutError, OSError, RuntimeError) as exc:
            last_error = exc
            if tmp.exists():
                tmp.unlink()
            if attempt < 3:
                time.sleep(attempt * 2)
    raise RuntimeError(f"Could not download {url}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download files even if they already exist")
    parser.add_argument("--only", nargs="*", choices=FILES.keys(), help="Download only selected filenames")
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    selected = args.only or list(FILES)
    errors = []
    for filename in selected:
        try:
            download(FILES[filename], RAW / filename, force=args.force)
        except Exception as exc:  # keep attempting the remaining files
            errors.append(f"{filename}: {exc}")
    if errors:
        print("\nSome downloads failed:", file=sys.stderr)
        for error in errors:
            print(f" - {error}", file=sys.stderr)
        print("\nCheck internet access or download the files manually from the Cell Model Passports downloads page:")
        print("https://cellmodelpassports.sanger.ac.uk/downloads")
        return 1
    print(f"\nAll files are ready in: {RAW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
