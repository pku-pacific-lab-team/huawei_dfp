"""Write matching compute and communication reports for one model execution."""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile, TemporaryDirectory


@contextmanager
def _lock_report_paths(paths):
    """Hold publisher locks through both replacements and any rollback."""
    with ExitStack() as locks:
        if os.name == "nt":
            for path in paths:
                marker = path.with_name("." + path.name + ".publish.lock")
                if marker in paths:
                    raise ValueError(f"Report path conflicts with publication lock: {marker}")
                # Exclusive creation coordinates processes; Windows removes the
                # marker on close, including when the process terminates.
                fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_TEMPORARY | os.O_WRONLY)
                locks.callback(os.close, fd)
        else:
            import fcntl
            for directory in sorted({p.parent.resolve() for p in paths}):
                fd = os.open(directory, os.O_RDONLY)
                locks.callback(os.close, fd)
                fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def write_model_reports(report, output, network, *, communication_kind=None):
    if output.resolve() == network.resolve():
        raise ValueError("Computation and communication require distinct output paths")
    communication = {
        k: report[k] for k in ("schema_version", "model", "source", "architecture", "mode", "request", "stages")
    }
    if "configuration" in report:
        communication["configuration"] = report["configuration"]
    if "model_scope" in report:
        communication["model_scope"] = report["model_scope"]
    communication.update(kind=communication_kind or report["model"] + "_communication",
                         events=report["communication_events"])
    compute = {k: v for k, v in report.items() if k != "communication_events"}
    with ExitStack() as stack:
        files = []
        for path, data in ((network, communication), (output, compute)):
            if path.is_dir():
                raise ValueError(f"Expected a report file: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
                tmp = Path(f.name)
                stack.callback(tmp.unlink, missing_ok=True)
                json.dump(data, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                f.write("\n")
            files.append(tmp)
        network_tmp, compute_tmp = files
        targets = [network.absolute(), output.absolute()]
        with _lock_report_paths(targets), TemporaryDirectory(dir=network.parent) as folder:
            backup = Path(folder) / "previous"
            had_network = os.path.lexists(network)
            if had_network:
                copy2(network, backup, follow_symlinks=False)
            network_tmp.replace(network)
            try:
                compute_tmp.replace(output)
            except BaseException:
                if had_network:
                    backup.replace(network)
                else:
                    network.unlink()
                raise
