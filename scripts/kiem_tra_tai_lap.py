"""Nghiệm thu GD07: chạy độc lập hai lần và pytest trong bản sao sạch."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.kiem_tra_tai_lap import doi_chieu_csv, kiem_tra_nguon, kiem_tra_phien_ban, kiem_tra_benchmark

# Tiến trình độc lập; cài hook trước khi import mã thực nghiệm/pytest.
WORKER = """
import runpy, sys
from src.kiem_tra_tai_lap import chan_mang_python
attempts = []
chan_mang_python(attempts)
try:
    task = sys.argv[1]
    if task == 'run':
        sys.argv = ['scripts/run_all.py', '--config', 'config.yaml']
        runpy.run_path('scripts/run_all.py', run_name='__main__')
    elif task == 'test':
        sys.argv = ['pytest', '-q', '-rs']
        runpy.run_module('pytest', run_name='__main__')
    else:
        raise ValueError(task)
finally:
    if attempts:
        raise RuntimeError('GD07: đã phát hiện yêu cầu truy cập mạng: ' + str(attempts))
"""


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _copy_project(dst, cfg, config_path):
    dst.mkdir()
    for name in ("src", "scripts", "tests"):
        shutil.copytree(ROOT / name, dst / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("requirements.txt", "pytest.ini", "README.md"):
        shutil.copy2(ROOT / name, dst / name)
    shutil.copy2(config_path, dst / "config.yaml")
    shutil.copytree(duong_dan(cfg, "data_dir"), duong_dan(cfg, "data_dir", root=dst))
    # Checkpoint có thể nằm ngoài data_dir theo cấu hình hợp lệ.
    source = duong_dan(cfg, "checkpoint_fp32")
    target = duong_dan(cfg, "checkpoint_fp32", root=dst)
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _run(dst, task, limit):
    started = perf_counter()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    result = subprocess.run([sys.executable, "-c", WORKER, task], cwd=dst,
                            env=env, text=True, encoding="utf-8",
                            errors="replace", capture_output=True, timeout=limit)
    elapsed = perf_counter() - started
    output = (result.stdout + result.stderr).strip()
    print(output, flush=True)
    if result.returncode or elapsed > limit:
        raise RuntimeError(f"{task} không đạt: mã {result.returncode}, {elapsed:.2f}s.")
    return {"elapsed_s": elapsed, "returncode": result.returncode,
            "python_network_guard": "enabled_no_attempts",
            "output_tail": output.splitlines()[-12:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config_path = ROOT / args.config
    cfg = doc_cau_hinh(config_path)
    log = duong_dan(cfg, "logs_dir") / "ket_qua_kiem_tra_tai_lap.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = duong_dan(cfg, "checkpoint_fp32")
    report = {"status": "failed", "python": sys.version,
              "virtual_environment": sys.prefix != sys.base_prefix,
              "config_sha256": _hash(config_path), "runs": []}
    try:
        report["requirements"] = kiem_tra_phien_ban(ROOT / "requirements.txt")
        report["checkpoint_sha256"] = _hash(checkpoint)
        with TemporaryDirectory(prefix="gd07-") as temp:
            roots = [Path(temp) / name for name in ("run1", "run2", "test")]
            for dst in roots:
                _copy_project(dst, cfg, config_path)
            for dst in roots[:2]:
                result = _run(dst, "run", 900)
                result["rows"] = kiem_tra_nguon(
                    duong_dan(cfg, "main_csv", root=dst), cfg["project"]["owners"])
                result["benchmark"] = kiem_tra_benchmark(
                    duong_dan(cfg, "main_csv", root=dst), cfg)
                if _hash(duong_dan(cfg, "checkpoint_fp32", root=dst)) != report["checkpoint_sha256"]:
                    raise RuntimeError("Checkpoint đã bị thay đổi.")
                report["runs"].append(result)
            report["comparison"] = doi_chieu_csv(
                duong_dan(cfg, "main_csv", root=roots[0]),
                duong_dan(cfg, "main_csv", root=roots[1]))
            report["pytest"] = _run(roots[2], "test", 180)
        if _hash(checkpoint) != report["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint gốc đã bị thay đổi.")
        report["status"] = "passed"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        log.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"GD07 PASS | {report['comparison']['rows']} dong | {log}")


if __name__ == "__main__":
    main()
