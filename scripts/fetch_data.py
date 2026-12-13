"""Download and freeze the Yahoo Finance + FRED dataset snapshot."""

import json

from raopa.data import fetch_and_save_snapshot


def main() -> None:
    meta = fetch_and_save_snapshot()
    print("Saved frozen snapshot:")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
