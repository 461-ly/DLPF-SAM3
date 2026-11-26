"""Batch-one Full8 latency and CUDA memory benchmark without GT."""
import argparse
import csv
import faulthandler
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

from prepare_assets import sha, verify_checkout
from specification import ACTIVE_VENDOR, BUNDLE, CLIP_SHA, COUNTS, HERE, METHODS, ROOT, SAM3_SHA, SOURCES, TIMING, WRAPPER


def load(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def publish(path, data):
    """Commit a complete file without replacing a previously committed receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def bind(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"RUN_IDENTITY_MISMATCH:{path}")
    else:
        publish(path, value)


def verify_package():
    manifest = HERE / "PACKAGE_SHA256.json"
    for name, expected in load(manifest)["files"].items():
        path = (HERE / name).resolve(strict=True)
        if not path.is_relative_to(HERE) or sha(path) != expected:
            raise ValueError(f"PACKAGE_FILE_CHANGED:{name}")
    return sha(manifest)


def software():
    packages = ("torch", "torchvision", "numpy", "mmengine", "mmsegmentation", "mmcv", "mmcv-lite",
                "Pillow", "scipy", "scikit-learn", "nltk", "triton", "opencv-python", "opencv-contrib-python")
    versions = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return dict(python=sys.version, executable=str(Path(sys.executable).absolute()), packages=versions)


def read_roster(path):
    data = load(path)
    if not isinstance(data, dict) or data.get("scope_id") != "full8":
        raise ValueError("EXPECTED_FULL8_REGISTRATION")
    if set(data["datasets"]) != set(COUNTS):
        raise ValueError("FULL8_DATASETS_CHANGED")
    roster = {}
    fields = {"dataset", "dataset_index", "task_id", "rgb_path", "image_sha256", "image_hw"}
    for dataset, n in COUNTS.items():
        rows = data["datasets"][dataset]["rows"]
        if len(rows) != n:
            raise ValueError(f"FULL8_COUNT_CHANGED:{dataset}")
        by_index = {}
        for row in rows:
            index = row["dataset_index"]
            if (type(index) is not int or not 0 <= index < n or index in by_index
                    or set(row) != fields or row["dataset"] != dataset
                    or row["task_id"] != f"{dataset}_{index:06d}"
                    or len(row["image_hw"]) != 2
                    or any(type(x) is not int or x <= 0 for x in row["image_hw"])
                    or not Path(row["rgb_path"]).is_absolute()
                    or len(row["image_sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in row["image_sha256"])):
                raise ValueError(f"INVALID_RGB_ROSTER_ROW:{dataset}:{index}")
            by_index[index] = row
        roster[dataset] = [by_index[index] for index in range(n)]
    return roster


def asset_bindings(args):
    result = {}
    methods = set(args.methods)
    checkpoint = args.checkpoint.resolve()
    if methods - {"cass"} and sha(checkpoint) != SAM3_SHA:
        raise ValueError(f"SAM3_CHECKPOINT_SHA_MISMATCH:{checkpoint}")
    for method in METHODS:
        if method not in methods:
            continue
        asset = {}
        if method in SOURCES:
            source = (args.assets / method).resolve()
            commit = SOURCES[method][1]
            verify_checkout(source, commit)
            asset.update(source=str(source), upstream_commit=commit)
        if method == "cass":
            clip = (args.assets / "weights/ViT-B-16.pt").resolve()
            dino = (args.assets / "weights/dino_vitbase8_pretrain.pth").resolve()
            if sha(clip) != CLIP_SHA:
                raise ValueError(f"CASS_CLIP_SHA_MISMATCH:{clip}")
            asset.update(clip=str(clip), clip_sha256=CLIP_SHA, dino=str(dino), dino_sha256=sha(dino))
        else:
            asset.update(checkpoint=str(checkpoint), checkpoint_sha256=SAM3_SHA)
        if method in ("sam3", "activesam"):
            vendor = load(BUNDLE / "manifests/upstream_provenance.json")
            for name, expected in vendor["critical_source_sha256"].items():
                if sha(ACTIVE_VENDOR / name) != expected:
                    raise ValueError(f"ACTIVESAM_VENDOR_SOURCE_CHANGED:{name}")
            asset.update(upstream_commit=vendor["commit"], upstream_url=vendor["repo_url"])
        if method == "activesam":
            nltk_data = (args.assets / "nltk_data").resolve()
            asset.update(nltk_data=str(nltk_data), wordnet_sha256=sha(nltk_data / "corpora/wordnet.zip"))
        result[method] = asset
    return result


def gpu_inventory(indices, minimum_free):
    query = "index,uuid,name,memory.total,memory.free,driver_version"
    stdout = subprocess.check_output(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                                     text=True)
    cards = {}
    for index, uid, model, size, free, driver in csv.reader(stdout.splitlines(), skipinitialspace=True):
        if int(index) not in indices:
            continue
        if int(free) < minimum_free or int(free) < 0.9 * int(size):
            raise RuntimeError(f"GPU_INSUFFICIENT_FREE_MEMORY:{index}:{free}/{size}MiB")
        cards[int(index)] = dict(index=int(index), uuid=uid, model=model, total_mib=int(size), driver=driver)
    if set(cards) != set(indices):
        raise ValueError(f"GPU_NO_MATCH:{indices}")
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                        "--format=csv,noheader,nounits"], text=True)
    gpu_uuids = {card["uuid"] for card in cards.values()}
    for row in csv.reader(processes.splitlines(), skipinitialspace=True):
        if len(row) == 2 and row[0] in gpu_uuids:
            raise RuntimeError(f"GPU_ALREADY_HAS_COMPUTE_PROCESS:{row[0]}:{row[1]}")
    return [cards[index] for index in indices]


def read_receipt(folder, row, job_id):
    path = folder / "receipts" / (row["task_id"] + ".json")
    if not path.exists():
        return None
    data = load(path)
    if (data.get("job_id") != job_id or data.get("task_id") != row["task_id"]
            or data.get("rgb_sha256") != row["image_sha256"]
            or not isinstance(data.get("seconds"), (float, int))
            or not math.isfinite(data["seconds"]) or data["seconds"] <= 0
            or not 0 <= data["start_allocated"] <= data["peak_allocated"] <= data["peak_reserved"]
            or len(data["prediction_sha256"]) != 64
            or not data["attempt"].isalnum()):
        raise ValueError(f"RECEIPT_INVALID:{path}")
    return data


def workload(out, roster):
    for method in METHODS:
        for dataset in COUNTS:
            folder = out / method / dataset
            if not (folder / "job.json").is_file():
                continue
            job = load(folder / "job.json")
            rows = select_rows(roster[dataset], job["scope"], job["warmup"])
            if job["roster_id"] != digest(rows) or job["scope"] != out.name:
                raise ValueError(f"JOB_ROSTER_INVALID:{folder}")
            yield folder, job, rows


def verify_rgb(row):
    if sha(row["rgb_path"]) != row["image_sha256"]:
        raise ValueError(f"INPUT_RGB_SHA_MISMATCH:{row['task_id']}")


def select_rows(rows, scope, warmup):
    if scope == "full8":
        return rows
    first = rows[:warmup]
    largest = max(rows, key=lambda row: math.prod(row["image_hw"]))
    return first if largest in first else [*first, largest]


def run_worker(folder, gpu):
    faulthandler.enable()
    import numpy as np
    import torch
    from adapters import build_predictor

    job = load(folder / "job.json")
    rows = load(folder / "rows.json")
    if digest(rows) != job["roster_id"]:
        raise ValueError("WORKER_ROSTER_ID_MISMATCH")
    job_id = digest(job)
    pending = [row for row in rows if read_receipt(folder, row, job_id) is None]
    if not pending:
        print("ALREADY_COMPLETE", flush=True)
        return
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != gpu["model"]:
        raise RuntimeError(f"WORKER_GPU_BINDING_MISMATCH:{gpu}")
    if software() != job["software"]:
        raise RuntimeError("WORKER_SOFTWARE_CHANGED")
    torch.set_num_threads(job["cpu_threads"])
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    torch.cuda.synchronize()
    print(f"MODEL_INIT method={job['method']} dataset={job['dataset']}", flush=True)
    started = time.perf_counter()
    predict, source = build_predictor(job, torch)
    torch.cuda.synchronize()
    init_seconds = time.perf_counter() - started

    def measure(row, record):
        verify_rgb(row)
        torch.cuda.synchronize()
        if record:
            torch.cuda.reset_peak_memory_stats()
            start_allocated = torch.cuda.memory_allocated()
        start = time.perf_counter()
        with torch.inference_mode():
            label = predict(row)
            if isinstance(label, torch.Tensor):
                label = label.detach().cpu().numpy()
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        if not record:
            return None
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        label = np.asarray(label)
        if label.ndim == 3 and label.shape[0] == 1:
            label = label[0]
        if (list(label.shape) != row["image_hw"] or label.dtype.kind not in "iu"
                or label.min() < 0 or label.max() >= job["class_count"]):
            raise ValueError(f"LABEL_SHAPE_DTYPE_OR_RANGE:{row['task_id']}:{label.shape}:{label.dtype}")
        prediction_sha = hashlib.sha256(np.ascontiguousarray(label.astype("<u2", copy=False))).hexdigest()
        return dict(seconds=seconds, start_allocated=start_allocated, peak_allocated=peak_allocated,
                    peak_reserved=peak_reserved, prediction_sha256=prediction_sha)

    attempt = uuid.uuid4().hex
    publish(folder / "attempts" / f"{attempt}.json", dict(attempt=attempt, job_id=job_id, gpu=gpu,
        init_seconds=init_seconds, torch=str(torch.__version__), cuda=torch.version.cuda,
        python=sys.version, source=source))
    print(f"MODEL_READY method={job['method']} dataset={job['dataset']} init_s={init_seconds:.3f}", flush=True)
    start_warmup = time.perf_counter()
    for row in rows[:job["warmup"]]:
        measure(row, False)
    publish(folder / "attempts" / f"{attempt}_warmup.json",
            dict(attempt=attempt, seconds=time.perf_counter() - start_warmup, images=job["warmup"]))
    for i, row in enumerate(pending, 1):
        record = measure(row, True)
        record.update(job_id=job_id, task_id=row["task_id"], rgb_sha256=row["image_sha256"], attempt=attempt)
        publish(folder / "receipts" / (row["task_id"] + ".json"), record)
        if i == 1 or i == len(pending) or i % 25 == 0:
            print(f"MEASURED {i}/{len(pending)} {row['task_id']} {record['seconds']:.3f}s", flush=True)


def launch(args, out, roster, session):
    import fcntl

    if args.action == "run" and not args.authorize_full8:
        raise ValueError("FULL8_REQUIRES_--authorize-full8")
    if (not 1 <= args.warmup <= min(COUNTS.values()) or args.cpu_threads < 1
            or len(set(args.gpus)) != len(args.gpus) or len(set(args.datasets)) != len(args.datasets)):
        raise ValueError("INVALID_WARMUP_CPU_THREADS_GPUS_OR_DATASETS")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bind(out / "session.json", session)
        bind(out / "rgb_roster.json", roster)
        assets = asset_bindings(args)
        queue = Queue()
        signatures = args.signature_root.resolve() if args.signature_root else ACTIVE_VENDOR / "signatures"
        names = load(args.registration)["class_names"]
        for method in assets:
            for dataset in args.datasets:
                rows = select_rows(roster[dataset], session["scope"], args.warmup)
                job = dict(method=method, dataset=dataset, session_id=digest(session), roster_id=digest(rows),
                           class_count=len(names[dataset]), scope=session["scope"], warmup=args.warmup, seed=42,
                           cpu_threads=args.cpu_threads, software=session["software"], **assets[method])
                if method == "activesam":
                    signature = signatures / f"{dataset}.npz"
                    signature_sha = sha(signature)
                    if args.signature_root is None:
                        official = load(BUNDLE / "manifests/upstream_provenance.json")["official_signature_sha256"]
                        if signature_sha != official[dataset]:
                            raise ValueError(f"ACTIVESAM_SIGNATURE_CHANGED:{dataset}")
                    job.update(signature=str(signature), signature_sha256=signature_sha,
                               signature_origin="external" if args.signature_root else "official vendor")
                folder = out / method / dataset
                bind(folder / "job.json", job)
                bind(folder / "rows.json", rows)
                if any(read_receipt(folder, row, digest(job)) is None for row in rows):
                    if args.action == "run":
                        smoke = out.parent / "smoke"
                        smoke_session = dict(session, scope="smoke")
                        smoke_rows = select_rows(roster[dataset], "smoke", args.warmup)
                        smoke_folder = smoke / method / dataset
                        expected = dict(job, scope="smoke", session_id=digest(smoke_session),
                                        roster_id=digest(smoke_rows))
                        if (not (smoke_folder / "job.json").exists()
                                or load(smoke_folder / "job.json") != expected
                                or any(read_receipt(smoke_folder, row, digest(expected)) is None for row in smoke_rows)):
                            raise RuntimeError(f"MATCHING_GPU_SMOKE_REQUIRED:{method}/{dataset}")
                    queue.put((folder, method, dataset))
        if queue.empty():
            print("ALL_REQUESTED_JOBS_ALREADY_COMPLETE")
            return
        cards = gpu_inventory(args.gpus, args.min_free_mib)
        if len({(card["model"], card["total_mib"], card["driver"]) for card in cards}) != 1:
            raise ValueError("GPU_HARDWARE_OR_DRIVER_MISMATCH")
        delimited = {"model", "total_mib", "driver"}
        hardware = {k: v for k, v in cards[0].items() if k in delimited}
        if args.action == "run" and load(out.parent / "smoke" / "hardware.json") != hardware:
            raise RuntimeError("FULL8_HARDWARE_DIFFERS_FROM_SMOKE")
        bind(out / "hardware.json", hardware)
        with tempfile.TemporaryDirectory(prefix="awm_eff_cache_") as cache:
            def dispatch(card):
                failed = []
                while True:
                    try:
                        folder, method, dataset = queue.get_nowait()
                    except Empty:
                        return failed
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"], XDG_CACHE_HOME=cache,
                               OMP_NUM_THREADS=str(args.cpu_threads), MKL_NUM_THREADS=str(args.cpu_threads),
                               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                               TRANSFORMERS_OFFLINE="1")
                    prefix = [sys.executable, "-B", "-u"]
                    if method != "cass":
                        prefix.append(str(WRAPPER))
                    command = prefix + [str(HERE / "benchmark.py"), "worker", str(folder), json.dumps(card)]
                    log = folder / f"worker-{uuid.uuid4().hex}.log"
                    print(f"START {method}/{dataset} GPU={card['index']} log={log}", flush=True)
                    with log.open("x", encoding="utf-8") as stream:
                        rc = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
                    print(f"END {method}/{dataset} GPU={card['index']} rc={rc}", flush=True)
                    if rc:
                        failed.append(str(log))

            with ThreadPoolExecutor(max_workers=len(cards)) as pool:
                futures = [pool.submit(dispatch, card) for card in cards]
                failed = [log for future in futures for log in future.result()]
        if failed:
            raise RuntimeError("WORKER_FAILED\n" + "\n".join(failed))


def summarize(records):
    seconds = sorted(row["seconds"] for row in records)
    gib = 1024**3
    mean = statistics.mean(seconds)
    p95 = seconds[0] if len(seconds) == 1 else statistics.quantiles(seconds, n=100, method="inclusive")[94]
    return dict(images=len(seconds), mean_s=mean, median_s=statistics.median(seconds),
                p95_s=p95, fps=1 / mean, summed_image_seconds=math.fsum(seconds),
                start_allocated_mean_gib=statistics.mean(row["start_allocated"] for row in records) / gib,
                peak_allocated_mean_gib=statistics.mean(row["peak_allocated"] for row in records) / gib,
                peak_allocated_max_gib=max(row["peak_allocated"] for row in records) / gib,
                peak_reserved_mean_gib=statistics.mean(row["peak_reserved"] for row in records) / gib,
                peak_reserved_max_gib=max(row["peak_reserved"] for row in records) / gib)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_report(target, session, hardware, stats, complete):
    lines = [
        "# Full8 baseline efficiency and memory" if session["scope"] == "full8" else "# GPU smoke timings",
        "",
        f"GPU {hardware.get('model', 'unrecorded')}; input scope {session['scope']}.",
        "",
        session.get("timing", TIMING) + ". Initialization, warmup and output I/O are excluded.",
        "FPS is the reciprocal of mean per-image latency. VRAM is measured by the PyTorch allocator.",
        "GPU UUID and restarts are available in the CSVs. Parallel scheduling is not summed as GPU FPS.",
        "",
        "| Method | Cohort | Images | Mean s | Median s | P95 s | FPS | Peak alloc. GiB | Peak reserved GiB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in stats + [dict(dataset="ALL_FULL8_TASKS", **record) for record in complete]:
        lines.append(
            f"| {row['method']} | {row['dataset']} | {row['images']} | {row['mean_s']:.3f} | "
            f"{row['median_s']:.3f} | {row['p95_s']:.3f} | {row['fps']:.3f} | "
            f"{row['peak_allocated_max_gib']:.2f} | {row['peak_reserved_max_gib']:.2f} |"
        )
    (target / "efficiency_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def collect(out, report):
    roster = load(out / "rgb_roster.json")
    session = load(out / "session.json")
    stats, records, starts, sources = [], [], [], {}
    for folder, job, rows in workload(out, roster):
        if job["session_id"] != digest(session):
            raise ValueError(f"JOB_WRONG_SESSION:{folder}")
        receipts = [data for row in rows if (data := read_receipt(folder, row, digest(job))) is not None]
        method, dataset = job["method"], job["dataset"]
        print(f"{method:10} {dataset:16} {len(receipts):5}/{len(rows)}")
        if not report or len(receipts) != len(rows):
            continue
        sources[f"{method}/{dataset}"] = job
        attempts = {}
        for attempt in sorted({row["attempt"] for row in receipts}):
            details = load(folder / "attempts" / f"{attempt}.json")
            warmup = load(folder / "attempts" / f"{attempt}_warmup.json")
            if details["job_id"] != digest(job) or warmup["images"] != job["warmup"]:
                raise ValueError(f"ATTEMPT_IDENTITY_INVALID:{folder}:{attempt}")
            gpu = details["gpu"]
            attempts[attempt] = details
            starts.append(dict(method=method, dataset=dataset, attempt=attempt, gpu_uuid=gpu["uuid"],
                init_s=details["init_seconds"], warmup_s=warmup["seconds"], torch=details["torch"],
                cuda=details["cuda"], driver=gpu["driver"], gpu_model=gpu["model"]))
        stats.append(dict(method=method, dataset=dataset, **summarize(receipts)))
        for row in receipts:
            details = attempts[row["attempt"]]
            records.append(dict(method=method, dataset=dataset, gpu_uuid=details["gpu"]["uuid"], **row))
    if not report:
        return
    if not stats:
        raise RuntimeError("NO_COMPLETE_DATASETS_TO_REPORT")
    macro = []
    for method in METHODS if session["scope"] == "full8" else ():
        subset = [row for row in stats if row["method"] == method]
        if len(subset) != len(COUNTS):
            continue
        metrics = summarize([row for row in records if row["method"] == method])
        macro.append(dict(method=method, datasets=len(subset), mean_dataset_fps=statistics.mean(
            row["fps"] for row in subset), **metrics))
    target = out / "evaluation"
    target.mkdir(exist_ok=True)
    save_csv(target / "efficiency_per_image.csv", records)
    save_csv(target / "efficiency_summary.csv", stats)
    save_csv(target / "model_lifecycles.csv", starts)
    if macro:
        save_csv(target / "efficiency_full8.csv", macro)
    hardware = load(out / "hardware.json") if (out / "hardware.json").is_file() else {}
    save_report(target, session, hardware, stats, macro)
    (target / "source_audit.json").write_text(json.dumps(dict(session=session, hardware=hardware, jobs=sources),
        sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"REPORT_READY {target}; scope={session['scope']}; complete Eight-task rows={len(macro)}")


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "worker":
        run_worker(Path(sys.argv[2]).resolve(), json.loads(sys.argv[3]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "run", "status", "report", "verify"))
    parser.add_argument("--scope", choices=("smoke", "full8"), default="full8", help="For status/report")
    parser.add_argument("--authorize-full8", action="store_true")
    parser.add_argument("--registration", type=Path,
                        default=ROOT / "registration.json")
    parser.add_argument("--assets", type=Path, default=ROOT / "efficiency_baselines_assets_20261124")
    parser.add_argument("--output", type=Path, default=ROOT / "efficiency_baselines_full8_20261124_runs")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "sam3.pt")
    parser.add_argument("--signature-root", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--datasets", nargs="+", choices=COUNTS, default=list(COUNTS))
    parser.add_argument("--gpus", nargs="+", type=int, default=[0])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--min-free-mib", type=int, default=0)
    args = parser.parse_args()
    if args.action in ("status", "report"):
        collect(args.output.resolve() / args.scope, args.action == "report")
        return
    package_sha = verify_package()
    roster = read_roster(args.registration)
    if args.action == "verify":
        asset_bindings(args)
        print(f"PREFLIGHT_OK datasets={len(roster)} tasks={sum(map(len, roster.values()))} manifest_sha={package_sha}")
        return
    scope = "smoke" if args.action == "smoke" else "full8"
    session = dict(scope=scope, package_sha256=package_sha, input_sha256=sha(args.registration),
                   rgb_identity=digest(roster), timing=TIMING, seed=42, software=software())
    launch(args, args.output.resolve() / scope, roster, session)


if __name__ == "__main__":
    main()
