"""Stage local text files for human review before training."""
from __future__ import annotations

import argparse
from pathlib import Path

from .data_quality import stage_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True,
                        help="Directory containing UTF-8 .txt/.md files you have rights to use")
    parser.add_argument("--out", type=Path, default=Path("data/staging/review_queue.jsonl"))
    args = parser.parse_args()
    result = stage_directory(args.source_dir, args.out)
    print(f"staged={result['records_staged']} | auto_approved={result['auto_approved']}")
    print(f"review queue: {result['output']}")
    print("Every record remains unapproved until license, privacy and quality review is complete.")


if __name__ == "__main__":
    main()
