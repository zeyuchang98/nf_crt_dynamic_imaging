"""Read every chunk of every file of the new DCE-MOBY data and list what cannot be read.
No model; run on a compute node (Vista: evaluate.sbatch on gg):

    python -m motion_static.evaluation.moby_file_scan --data-root ROOT --out OUT [--workers 48]

Files: p0/p0_XXXXX.h5, p0_ref/p0_XXXXX_ref.h5 (`p0` (x, y, z, entry)), disp/disp_XXXXX.h5
(`displacement` (x, y, z, 3)) and indicator/indicator_XXXXX[_ref].h5 (one (x, y, z) dataset per
tissue). Each file is opened (header), then read: p0 and p0_ref one entry (frame) at a time,
the others one dataset at a time. A read that fails is repeated chunk by chunk to locate the
chunks that cannot be decoded. Also recorded, per readable p0 / p0_ref entry: maximum, minimum,
positive voxels, smallest positive value and non-finite values (the body and epsilon checks);
per disp file and indicator dataset: non-finite values and the range.

Writes OUT/scan_files.jsonl (one line per file, as each finishes, so a job cut short keeps
what it read), OUT/scan.json (summary and every failure) and OUT/frame_stats.npz.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import itertools
import json
from pathlib import Path
import re
import time

import h5py
import numpy as np


KINDS = {  # folder: (file-name pattern, dataset name or None for every dataset)
    "p0": (r"p0_(\d+)\.h5", "p0"),
    "p0_ref": (r"p0_(\d+)_ref\.h5", "p0"),
    "disp": (r"disp_(\d+)\.h5", "displacement"),
    "indicator": (r"indicator_(\d+)(_ref)?\.h5", None),
}


def scan_files(root):
    """(kind, phase, path) of every data file, sorted."""
    files = []
    for kind, (pattern, _) in KINDS.items():
        for path in sorted((Path(root) / kind).glob("*.h5")):
            match = re.fullmatch(pattern, path.name)
            if match:
                files.append((kind, int(match.group(1)), str(path)))
    return files


def chunk_slices(shape, chunks, fixed=()):
    """Slices of every chunk of a dataset; `fixed` pins trailing axes (e.g. one entry)."""
    free = len(shape) - len(fixed)
    ranges = [range(0, shape[k], chunks[k]) for k in range(free)]
    for starts in itertools.product(*ranges):
        yield tuple(slice(s, min(s + chunks[k], shape[k])) for k, s in enumerate(starts)) + tuple(fixed)


def bad_chunks(dataset, fixed=()):
    """Chunks of `dataset` (with trailing axes pinned by `fixed`) that raise on reading."""
    failures = []
    for selection in chunk_slices(dataset.shape, dataset.chunks, fixed):
        try:
            dataset[selection]
        except OSError as error:
            failures.append(dict(start=[s.start if isinstance(s, slice) else int(s) for s in selection],
                                 error=str(error)))
    return failures


def entry_stats(values):
    finite = np.isfinite(values)
    positive = values[finite & (values > 0)]
    return dict(maximum=float(values[finite].max()) if finite.any() else float("nan"),
                minimum=float(values[finite].min()) if finite.any() else float("nan"),
                positive=int(positive.size), smallest_positive=float(positive.min()) if positive.size else float("nan"),
                nonfinite=int(values.size - finite.sum()))


def scan_file(kind, phase, path):
    started = time.time()
    record = dict(kind=kind, phase=phase, file=Path(path).name, header_error=None, failures=[])
    try:
        handle = h5py.File(path, "r")
    except OSError as error:
        record.update(header_error=str(error), seconds=time.time() - started)
        return record
    with handle:
        name = KINDS[kind][1]
        if kind in ("p0", "p0_ref"):
            dataset = handle[name]
            record.update(shape=list(dataset.shape), entries=[])
            for entry in range(dataset.shape[3]):
                try:
                    values = dataset[..., entry:entry + 1][..., 0]
                    record["entries"].append(entry_stats(values))
                except OSError as error:
                    record["entries"].append(None)
                    record["failures"].append(dict(dataset=name, entry=entry, error=str(error),
                                                   chunks=bad_chunks(dataset, fixed=(slice(entry, entry + 1),))))
            try:
                record["time"] = handle["time"][:].tolist()
            except OSError as error:
                record["failures"].append(dict(dataset="time", error=str(error)))
        else:
            names = [name] if name else list(handle)
            record["datasets"] = {}
            for dataset_name in names:
                dataset = handle[dataset_name]
                try:
                    values = dataset[()]
                    finite = np.isfinite(values)
                    record["datasets"][dataset_name] = dict(
                        shape=list(dataset.shape), nonfinite=int(values.size - finite.sum()),
                        minimum=float(values[finite].min()), maximum=float(values[finite].max()))
                except OSError as error:
                    record["datasets"][dataset_name] = None
                    record["failures"].append(dict(dataset=dataset_name, error=str(error),
                                                   chunks=bad_chunks(dataset)))
    record["seconds"] = time.time() - started
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS))
    args = parser.parse_args(argv)
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = [f for f in scan_files(args.data_root) if f[0] in args.kinds]
    records = []
    with (out / "scan_files.jsonl").open("w") as log, ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(scan_file, *f) for f in files]
        for done, future in enumerate(as_completed(futures), 1):
            record = future.result()
            records.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            if record["header_error"] or record["failures"]:
                print(f"PROBLEM {record['kind']} {record['file']}: header {record['header_error']}; "
                      f"{len(record['failures'])} failed reads", flush=True)
            if done % 50 == 0 or done == len(files):
                print(f"[{time.time() - started:6.0f} s] {done}/{len(files)} files", flush=True)

    records.sort(key=lambda r: (r["kind"], r["phase"], r["file"]))
    summary = {}
    for kind in args.kinds:
        mine = [r for r in records if r["kind"] == kind]
        summary[kind] = dict(
            files=len(mine), header_errors=[r["file"] for r in mine if r["header_error"]],
            files_with_failed_reads=[r["file"] for r in mine if r["failures"]],
            failed_entries=sum(1 for r in mine for f in r["failures"] if "entry" in f),
            bad_chunks=sum(len(f.get("chunks", [])) for r in mine for f in r["failures"]),
            nonfinite=sum((e or {}).get("nonfinite", 0) for r in mine for e in r.get("entries", []))
            + sum((d or {}).get("nonfinite", 0) for r in mine for d in r.get("datasets", {}).values()))
    problems = [dict(kind=r["kind"], file=r["file"], header_error=r["header_error"], failures=r["failures"])
                for r in records if r["header_error"] or r["failures"]]
    (out / "scan.json").write_text(json.dumps(dict(data_root=str(Path(args.data_root).resolve()), summary=summary,
                                                    problems=problems, seconds=time.time() - started), indent=2) + "\n")

    # Per-entry statistics of p0 and p0_ref, ordered by series frame j = phase + 200 m.
    arrays = {}
    for kind in ("p0", "p0_ref"):
        rows = [(r["phase"], m, e, t) for r in records if r["kind"] == kind and not r["header_error"]
                for m, (e, t) in enumerate(zip(r["entries"], r.get("time", [np.nan] * len(r["entries"]))))]
        if not rows:
            continue
        phases = np.array([row[0] for row in rows])
        entries = np.array([row[1] for row in rows])
        arrays[f"{kind}_phase"], arrays[f"{kind}_entry"] = phases, entries
        arrays[f"{kind}_time"] = np.array([row[3] for row in rows], dtype=float)
        for key in ("maximum", "minimum", "positive", "smallest_positive", "nonfinite"):
            arrays[f"{kind}_{key}"] = np.array([np.nan if row[2] is None else row[2][key] for row in rows], dtype=float)
    np.savez_compressed(out / "frame_stats.npz", **arrays)
    print(f"[{time.time() - started:6.0f} s] summary: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
