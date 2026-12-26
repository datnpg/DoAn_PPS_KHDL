"""TD07: đối chiếu quy trình chung với TD03–TD05 bằng ID ảnh đã xuất."""
import csv
import shutil

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from src.cau_hinh import doc_cau_hinh, duong_dan
from src.du_lieu import chuan_bi_du_lieu
from src.hieu_chuan import hieu_chuan_theo_lop
from src.mo_hinh import chu_ky_huan_luyen, doc_mo_hinh_fp32
from src.quant_int8 import doc_trong_so_int8
from src.quy_trinh import BIT8, COT_LOI, chay_toan_bo
from src.thuc_nghiem import danh_gia_int8, do_sai_so_int8


def test_cung_l2_nhung_khac_du_doan(monkeypatch):
    """Hai logits cách đều gốc vẫn có thể cho hai nhãn khác nhau."""
    a = np.array([[3, 4]], dtype=np.float32)
    b = a[:, ::-1]
    assert np.linalg.norm(a) == np.linalg.norm(b) and a.argmax() != b.argmax()
    monkeypatch.setattr("src.thuc_nghiem.suy_luan_int8", lambda *args: b)
    with pytest.raises(ValueError, match="Logits INT8"):
        do_sai_so_int8(None, (), {}, logits_da_do=a)


def test_tai_tao_tu_csv(tmp_path):
    cfg = doc_cau_hinh()
    cfg["experiment"].update(calibration_sizes=[4, 8], n_repeats=2)
    cfg["counter_experiment"].update(calibration_sizes=[4, 8], n_repeats=2)
    cfg["benchmark_t4"].update(calibration_sizes_N=[4, 8, 16, 32],
                               inference_sizes_M=[8, 16, 32, 64],
                               timing_warmup_runs=0, timing_repeat_runs=2)
    cfg["uncertainty"]["coverage_sim_trials"] = 10
    ck = duong_dan(cfg, "checkpoint_fp32", root=tmp_path)
    ck.parent.mkdir(parents=True)
    shutil.copyfile(duong_dan(cfg, "checkpoint_fp32"), ck)
    result = chay_toan_bo(cfg, root=tmp_path)
    data = chuan_bi_du_lieu(cfg)
    model = doc_mo_hinh_fp32(ck, chu_ky=chu_ky_huan_luyen(cfg, data))
    weights = doc_trong_so_int8(
        duong_dan(cfg, "models_dir", root=tmp_path) / "weights_int8_shared.npz",
        result["weights_sha256"])
    pairs = {}
    with duong_dan(cfg, "main_csv", root=tmp_path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["experiment_type"] not in ("main", "counter"):
                continue
            key = tuple(row[k] for k in ("experiment_type", "scenario", "sampling_strategy",
                                         "calibration_size", "repeat_id"))
            pair = pairs.setdefault(key, {})
            assert row["phuong_an"] not in pair
            pair[row["phuong_an"]] = row
    assert len(pairs) == 8 + 12
    with threadpool_limits(limits=cfg["benchmark_t4"]["blas_threads"]):
        for key, pair in pairs.items():
            assert set(pair) == set(BIT8)
            a, b = pair["INT8_sym"], pair["UINT8_asym"]
            for field in ("calibration_indices", "source_model_sha256", "weights_sha256",
                          "test_sha256", "backend"):
                assert a[field] == b[field] != ""
            assert a["backend"] == cfg["quantization"]["backend"]
            if key[0] != "main":
                continue  # Ca ngoại lai đã thay đổi cường độ ảnh sau khi lấy mẫu.
            ids = np.array(list(map(int, a["calibration_indices"].split(","))))
            domains = hieu_chuan_theo_lop(model, data, ids, cfg)
            td05 = danh_gia_int8(model, data["X_test"], data["y_test"], weights, domains)
            for field in ("accuracy", "acc_drop_pp", "sai_so", "agreement"):
                assert float(a[field]) == pytest.approx(td05[field], abs=1e-10)
            for layer, domain in domains.items():
                assert float(a[layer + "_scale"]) == pytest.approx(domain.scale)
                assert int(a[layer + "_zero_point"]) == 0
                for field in COT_LOI:
                    assert float(a[f"{layer}_{field}"]) == pytest.approx(
                        td05["sai_so_tung_lop"][layer][field], abs=1e-10)
