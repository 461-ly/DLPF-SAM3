#!/usr/bin/env python3
"""Materialize a checked experiment and run one of its stages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
LAYOUT = ROOT / "configs/layout.json"
DATASETS = ("voc21", "context60", "coco_object", "voc20", "context59",
            "coco_stuff164k", "city_scapes", "ade20k")
SCOPES = {"full8": ("full8", "dev800", "smoke"),
          "ablation": ("full8", "top4", "remaining4", "smoke"),
          "sensitivity": ("full8", "smoke")}
TESTS = {"full8": ("test_cpu", "test_k3_cpu"), "ablation": ("test_module_ablation",),
         "sensitivity": ("test_sensitivity",), "efficiency": ("test_benchmark",)}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_path(parent, child):
    path = (parent / child).resolve()
    if not path.is_relative_to(parent):
        raise ValueError(f"Path escapes {parent}: {child}")
    return path


def materialize(profile, folder):
    """Keep each runtime tree stable for its registered prediction receipts."""
    layout = load(LAYOUT)[profile]
    files = {name: spec["sha256"] for name, spec in layout.items()}
    manifest = {"release": f"dlpf-{profile}", "files": files}
    lock = folder / "PACKAGE_SHA256.json"
    if folder.exists():
        if not lock.is_file() or load(lock) != manifest:
            raise ValueError(f"Existing runtime differs. Choose a new output directory: {folder}")
        for name, expected in files.items():
            if sha(canonical_path(folder, name)) != expected:
                raise ValueError(f"Runtime file changed: {name}")
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dlpf-runtime-", dir=folder.parent) as temp:
        stage = Path(temp) / "runtime"
        stage.mkdir()
        for name, spec in layout.items():
            source = canonical_path(ROOT, spec["source"])
            if sha(source) != spec["sha256"]:
                raise ValueError(f"Release source changed: {spec['source']}")
            destination = canonical_path(stage, name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
        (stage / lock.name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        stage.rename(folder)


def call(script, args, *, interpreter=sys.executable, env=None):
    subprocess.run([str(interpreter), "-B", "-u", str(script), *args],
                   cwd=script.parent, env=env, check=True)


def runtime_environment(cache, settings):
    env = dict(os.environ, XDG_CACHE_HOME=str(cache), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    opencv = settings.get("opencv_pythonpath")
    if opencv:
        directory = Path(opencv)
        if not directory.is_absolute() or not directory.is_dir():
            raise ValueError("opencv_pythonpath must be an existing absolute directory")
        env["DLPF_OPENCV_PATH"] = str(directory)
        env["PYTHONPATH"] = str(directory) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run_accuracy(profile, argv):
    parser = argparse.ArgumentParser(prog=f"reproduce.py {profile}")
    parser.add_argument("stage", choices=("preflight", "prepare", "smoke", "smoke-single",
                                         "run", "status", "evaluate", "diagnose"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=SCOPES[profile], default="full8")
    parser.add_argument("--datasets", choices=DATASETS, nargs="+")
    parser.add_argument("--confirm-inference", action="store_true")
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--gpu")
    parser.add_argument("--probe-task-id")
    args = parser.parse_args(argv)
    if args.stage == "run" and not args.confirm_inference:
        parser.error("run requires --confirm-inference")
    if args.stage in ("smoke", "smoke-single") and not args.confirm_inference:
        parser.error("GPU smoke requires --confirm-inference")
    output = args.output.resolve()
    runtime = output / "code"
    config = args.config.resolve(strict=True)
    settings = load(config)
    python = Path(settings["python"])
    if not python.is_absolute():
        parser.error("config python must be an absolute interpreter path")
    materialize(profile, runtime)
    cmd = [args.stage, "--paths", str(config), "--scope", args.scope, "--output", str(output / args.scope)]
    if args.scope == "full8" and args.stage in ("prepare", "run"):
        cmd.append("--authorize-full8")
    if args.stage == "run":
        cmd.append("--authorize-inference")
    if args.stage in ("smoke", "smoke-single"):
        cmd.append("--authorize-gpu-smoke")
    if args.datasets:
        cmd.extend(["--datasets", *args.datasets])
    if args.gpu:
        cmd.extend(["--gpu", args.gpu])
    if args.probe_task_id:
        cmd.extend(["--probe-task-id", args.probe_task_id])
    if args.deep:
        cmd.append("--deep")
    # The controller writes diagnostics here and can outlive a terminal. Keep its logs.
    cache = output / ".runtime-cache"
    cache.mkdir(exist_ok=True)
    call(runtime / "a10.py", cmd, interpreter=python, env=runtime_environment(cache, settings))


def run_efficiency(argv):
    parser = argparse.ArgumentParser(prog="reproduce.py efficiency")
    parser.add_argument("stage", choices=("assets", "verify", "smoke", "run", "status", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--signature-root", type=Path)
    args, extra = parser.parse_known_args(argv)
    output = args.output.resolve()
    assets = args.assets.resolve() if args.assets else output / "assets"
    for name in ("registration", "checkpoint", "signature_root"):
        path = getattr(args, name)
        if path is not None:
            if args.stage == "assets":
                parser.error(f"{name} is an input to the benchmark stages")
            extra.extend(["--" + name.replace("_", "-"), str(path.resolve())])
    runtime = output / "code"
    materialize("efficiency", runtime)
    if args.stage == "assets":
        call(runtime / "prepare_assets.py", ["--assets", str(assets), *extra])
    else:
        call(runtime / "benchmark.py", [args.stage, "--assets", str(assets),
                                        "--output", str(output / "timings"), *extra])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=(*SCOPES, "efficiency", "verify", "test"))
    args = parser.parse_args(sys.argv[1:2])
    argv = sys.argv[2:]
    if args.profile in SCOPES:
        run_accuracy(args.profile, argv)
    elif args.profile == "efficiency":
        run_efficiency(argv)
    else:
        with tempfile.TemporaryDirectory(prefix="dlpf-") as temp:
            for name, tests in TESTS.items():
                runtime = Path(temp) / name
                materialize(name, runtime)
                for source in runtime.rglob("*.py"):
                    compile(source.read_bytes(), str(source), "exec")
                print(f"Verified {name}", flush=True)
                if args.profile == "test":
                    subprocess.run([sys.executable, "-B", "-m", "unittest", *tests], cwd=runtime, check=True)


if __name__ == "__main__":
    main()
