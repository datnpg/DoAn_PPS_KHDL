"""GD07: kiểm tra CSV xác định, chặn truy cập mạng Python khi nghiệm thu."""

import csv
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import socket
import sys

COT_BAT_BUOC = ("phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s",
               "bo_nho_byte", "ghi_chu")
# Chỉ loại trừ các trường đo chi phí thực tế đã được định nghĩa ở GD06.
COT_CHI_PHI = frozenset({"thoi_gian_s", "bo_nho_byte", "time_min_s", "time_max_s",
                         "time_mean_s", "time_median_s", "time_std_s"})


def doc_csv(tep):
    """Đọc nguyên giá trị dạng chuỗi, không làm tròn hay sắp xếp lại."""
    with Path(tep).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if len(set(cols)) != len(cols) or not set(COT_BAT_BUOC) <= set(cols):
            raise ValueError("CSV thiếu cột bắt buộc hoặc có tên cột trùng.")
        rows = list(reader)
        if not rows or any(None in r or None in r.values() for r in rows):
            raise ValueError("CSV rỗng hoặc số trường không khớp header.")
    return cols, rows


def kiem_tra_nguon(tep, owners):
    """Mỗi phương án phải xuất hiện và ghi đúng người phụ trách."""
    _, rows = doc_csv(tep)
    if {r["phuong_an"] for r in rows} != set(owners):
        raise ValueError("CSV không có đủ phương án theo cấu hình.")
    if any(r["ghi_chu"] != owners[r["phuong_an"]] for r in rows):
        raise ValueError("CSV không khớp người phụ trách theo cấu hình.")
    return len(rows)


def doi_chieu_csv(tep_a, tep_b):
    """So khớp cả schema, thứ tự, số dòng và mọi trường không đo chi phí."""
    a, ra = doc_csv(tep_a)
    b, rb = doc_csv(tep_b)
    if a != b:
        raise ValueError("Hai lần chạy khác cấu trúc cột.")
    if len(ra) != len(rb):
        raise ValueError("Hai lần chạy khác số dòng.")
    keep = [k for k in a if k not in COT_CHI_PHI]
    digests = [sha256(), sha256()]
    for digest in digests:
        digest.update(json.dumps(keep, ensure_ascii=False).encode("utf-8") + b"\n")
    for i, (x, y) in enumerate(zip(ra, rb, strict=True), 2):
        for k in keep:
            if x[k] != y[k]:
                raise ValueError(f"Khác dữ liệu tại dòng {i}, cột {k}.")
        for digest, row in zip(digests, (x, y), strict=True):
            digest.update(json.dumps([row[k] for k in keep], ensure_ascii=False)
                          .encode("utf-8") + b"\n")
    return {"rows": len(ra), "compared_columns": keep,
            "excluded_cost_columns": [k for k in a if k in COT_CHI_PHI],
            "sha256_run_1": digests[0].hexdigest(), "sha256_run_2": digests[1].hexdigest()}


def kiem_tra_phien_ban(tep):
    """Xác minh các phiên bản trực tiếp ghi trong requirements.txt."""
    versions = {}
    for line in Path(tep).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, pin = line.split("==", 1)
        actual = importlib.metadata.version(name)
        if actual != pin:
            raise ValueError(f"{name}: yêu cầu {pin}, hiện tại {actual}.")
        versions[name] = actual
    return versions


def chan_mang_python(attempts):
    """Cài audit hook cho tiến trình con; không phải tường lửa cấp hệ điều hành."""
    def hook(event, args):
        dns = event in {"socket.getaddrinfo", "socket.gethostbyname",
                        "socket.gethostbyaddr", "socket.getnameinfo"}
        network = (event in {"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg"}
                   and args and getattr(args[0], "family", None)
                   in (socket.AF_INET, socket.AF_INET6))
        if dns or network:
            attempts.append(event)
            raise RuntimeError(f"GD07 chặn truy cập mạng: {event}")
    sys.addaudithook(hook)


def kiem_tra_benchmark(tep, cfg):
    """Kiểm tra đủ lượt timing/peak từng cỡ, đúng backend và cùng lô dữ liệu."""
    from collections import Counter
    from math import isfinite

    _, rows = doc_csv(tep)
    b = cfg["benchmark_t4"]
    backends = {"FP32": "numpy_fp32", "FP16": "numpy_fp16",
                "INT8_sym": "qdq_fp32", "UINT8_asym": "qdq_fp32"}
    expected = {}
    for kind, sizes, modes in (
        ("inference", b["inference_sizes_M"], tuple(backends)),
        ("calibration", b["calibration_sizes_N"], ("INT8_sym", "UINT8_asym")),
    ):
        for size in sizes:
            for pa in modes:
                expected[(kind, str(size), pa)] = b["timing_repeat_runs"]
    bench = [r for r in rows if r["experiment_type"] == "benchmark"]
    fixed = {r["kich_co"] for r in bench if r["scenario"] == "fixed_test"}
    if len(fixed) != 1:
        raise ValueError("Thiếu benchmark fixed_test thống nhất.")
    for pa in backends:
        expected[("fixed_test", next(iter(fixed)), pa)] = b["timing_repeat_runs"]
    counts, peaks = Counter(), Counter()
    repeats, hashes = {}, {}
    for r in bench:
        kind, size, pa = key = r["scenario"], r["kich_co"], r["phuong_an"]
        if key not in expected or r["backend"] != backends[pa]:
            raise ValueError("Benchmark sai cỡ, phương án hoặc backend.")
        digest = r["batch_sha256"]
        if len(digest) != 64 or hashes.setdefault((kind, size), digest) != digest:
            raise ValueError("Benchmark không dùng chung lô.")
        if r["timing_kind"] == "benchmark_repeat":
            value = float(r["thoi_gian_s"])
            if not isfinite(value) or value <= 0:
                raise ValueError("Thời gian benchmark không hợp lệ.")
            counts[key] += 1
            repeats.setdefault(key, set()).add(int(r["repeat_id"]))
        elif r["timing_kind"] == "peak_traced":
            if kind == "fixed_test" or r["thoi_gian_s"] or int(r["bo_nho_byte"]) <= 0:
                raise ValueError("Peak benchmark không hợp lệ.")
            peaks[key] += 1
        else:
            raise ValueError("Loại phép đo benchmark không hợp lệ.")
    want_peaks = {k: 1 for k in expected if k[0] != "fixed_test"}
    if (counts != expected or peaks != want_peaks or
            any(repeats[k] != set(range(1, n + 1)) for k, n in expected.items())):
        raise ValueError("Benchmark thiếu hoặc trùng lượt timing/peak.")
    return {"timing_rows": sum(counts.values()), "peak_rows": sum(peaks.values())}
