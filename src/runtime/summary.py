"""File and terminal conventions shared by simulator entry points."""
from contextlib import contextmanager
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def output_file(path):
    """Publish a complete file after a successful write on the same volume."""
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                             delete=False, newline="", encoding="utf-8")
    try:
        with tmp as stream:
            yield stream
        Path(tmp.name).replace(path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_json(path, data):
    with output_file(path) as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def publish_summary(folder, summary):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "summary.json", summary)
    with output_file(folder / "summary.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    for name, value in summary.items():
        formatted = f"{value:.8g}" if isinstance(value, float) else value
        print(f"{name:28} {formatted}")
