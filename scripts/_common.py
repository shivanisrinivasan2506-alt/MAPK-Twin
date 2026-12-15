import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mapk_twin.download import STUDY_ID  # noqa: E402
from mapk_twin.paths import Layout  # noqa: E402


def base_parser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--data-root", default=None, help="output root (default: $MAPK_DATA_ROOT or ./MAPK_Twin_Data)")
    ap.add_argument("--study", default=STUDY_ID)
    return ap


def layout_of(args):
    return Layout.resolve(args.data_root)
