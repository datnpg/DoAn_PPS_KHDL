"""Chọn N cho A4 và khảo sát D6 độc lập với vòng lặp chính."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from hashlib import sha256
from statistics import mean

import numpy as np

from .quant_int8 import LopINT8, ma_bam_trong_so
from .thong_ke import (
    DIEU_KIEN, KHOA_NHOM, PHUONG_AN_8_BIT, chuan_hoa_luot,
    tim_co_mau_toi_thieu, tong_hop_theo_n,
)


def tim_n_toi_thieu(config: dict, ket_qua: Iterable[Mapping]) -> list[dict]:
    """Chọn N (ảnh) cho từng cấu hình chính từ lượt đo hoặc bảng DH06.

    Không suy diễn các N chưa thử. Khi thiếu N nhỏ hơn, chỉ ghi ứng viên.
    Trùng N hoặc dùng bảng khác cấu hình thống kê gây ValueError.
    """
    e = config["experiment"]
    sizes = set(e["calibration_sizes"])
    ds = list(ket_qua)
    if ds and "tong_so_lan" not in ds[0]:
        ds = tong_hop_theo_n(ds, config)
    nhom = defaultdict(dict)
    cot = (*DIEU_KIEN, "phuong_an", "source_model_sha256", "weights_sha256", "test_sha256")
    for d in ds:
        if d["experiment_type"] != "main":
            continue
        n = d["calibration_size"]
        bang = nhom[tuple(d[k] for k in cot)]
        if n not in sizes or n in bang:
            raise ValueError("N trùng hoặc ngoài cấu hình chính.")
        if (d["so_lan_can"] != e["n_repeats"]
                or d["acc_drop_threshold_pp"] != e["acc_drop_threshold_pp"]
                or d["confidence_level"] != config["uncertainty"]["confidence_level"]):
            raise ValueError("Bảng thống kê không khớp cấu hình.")
        bang[n] = d

    # Phân biệt một cấu hình chưa chạy với một cấu hình đã chạy và thất bại.
    da_chay = {(d["phuong_an"], d["sampling_strategy"]) for d in ds
               if d["experiment_type"] == "main"}
    for pa in PHUONG_AN_8_BIT:
        for cl in e["sampling_strategies"]:
            if (pa, cl) not in da_chay:
                nhom[("main", "normal", cl, "unspecified", pa, "", "", "")] = {}
    kq = []
    for khoa, bang in sorted(nhom.items()):
        du = {n: d for n, d in bang.items() if d["tong_so_lan"] == e["n_repeats"]}
        thieu = sorted(sizes - du.keys())
        n = tim_co_mau_toi_thieu(du, e["target_pass_rate"])
        if thieu and (n is None or thieu[0] < n):
            trang_thai = "thieu_du_lieu"
        else:
            trang_thai = "dat" if n is not None else "khong_dat"
        kq.append({**dict(zip(cot, khoa)), **du.get(n, {}),
                   "target_pass_rate": e["target_pass_rate"], "trang_thai": trang_thai,
                   "n_toi_thieu": n if trang_thai == "dat" else None,
                   "ung_vien": n, "n_thieu": ",".join(map(str, thieu))})
    return kq


def _rut(rng, tap, n, lay_mau):
    if lay_mau is None:
        idx = rng.choice(tap, n, replace=False)
    else:
        idx = np.asarray(lay_mau(rng, tap.copy(), n))
    if (idx.shape != (n,) or idx.dtype.kind not in "iu"
            or len(np.unique(idx)) != n or not np.isin(idx, tap).all()):
        raise ValueError("Phải rút đúng N chỉ số khác nhau trong nhóm.")
    return idx


def chay_thi_nghiem_nghich(
    config: dict, x_cal: np.ndarray, danh_gia: Callable, *,
    trong_so: tuple[LopINT8, ...], x_test: np.ndarray,
    lay_mau: Callable | None = None, phuong_an: tuple[str, ...] = PHUONG_AN_8_BIT,
) -> list[dict]:
    """Rút ba mẫu FP32 (N,d) mỗi lượt, trả từng phép đo, không fit.

    Độ sáng là trung bình hàng. Xếp tăng ổn định (hòa theo chỉ số),
    array_split thành các nhóm lệch tối đa một ảnh. lay_mau(rng, tập, N)
    trả N chỉ số không lặp. danh_gia(pa, mẫu, trọng số, test FP32 (M,d))
    trả dict đo DH06 (pp, L2, backend, các số đo từng lớp nếu có).
    Sai hình dạng, vượt sức chứa hoặc phép biến đổi tràn gây ValueError.
    """
    c = config["counter_experiment"]
    seed = config["seeds"]["counter_exp_seed"]
    if tuple(sorted(phuong_an)) != PHUONG_AN_8_BIT:
        raise ValueError("Cần đúng hai phương án 8 bit.")
    for a in (x_cal, x_test):
        if (not isinstance(a, np.ndarray) or a.ndim != 2 or not a.size
                or a.dtype != np.float32 or not np.isfinite(a).all()):
            raise ValueError("Cần ma trận FP32 hữu hạn.")
    if x_test.shape[1] != x_cal.shape[1]:
        raise ValueError("Chiều ảnh hiệu chuẩn và đánh giá khác nhau.")
    bins = config["experiment"]["brightness_n_bins"]
    q = c["dark_only_quantile"]
    dem, he_so = c["outlier_count"], c["outlier_scale_factor"]
    if not 1 <= q <= bins or not np.isfinite(he_so) or he_so <= 1:
        raise ValueError("Nhóm tối hoặc hệ số ngoại lai không hợp lệ.")
    sang = x_cal.mean(axis=1, dtype=np.float64)
    toi = np.array_split(np.argsort(sang, kind="stable"), bins)[q - 1]
    tap = np.arange(len(x_cal))
    if any(not 1 <= dem <= n <= len(toi) for n in c["calibration_sizes"]):
        raise ValueError("Số ngoại lai hoặc N vượt sức chứa nhóm tối.")

    # Cả hai phương án nhận cùng dữ liệu chỉ đọc, không sửa bản của bên gọi.
    test = x_test.copy()
    test.flags.writeable = False
    chung = tuple(LopINT8(l.ma.copy(), l.scale, l.bias.copy()) for l in trong_so)
    for lop in chung:
        lop.ma.flags.writeable = lop.bias.flags.writeable = False
    bam = ma_bam_trong_so(chung)
    bam_test = sha256(test.tobytes()).hexdigest()
    ds = []
    for n in c["calibration_sizes"]:
        for r in range(c["n_repeats"]):
            rng = np.random.default_rng([seed, n, r])
            idx = _rut(rng, tap, n, lay_mau)
            itoi = _rut(rng, toi, n, lay_mau)
            vi_tri = rng.choice(n, dem, replace=False)
            mau = x_cal[idx]
            ngoai = mau.copy()
            try:
                with np.errstate(over="raise", invalid="raise"):
                    ngoai[vi_tri] *= he_so
            except FloatingPointError as loi:
                raise ValueError("Ngoại lai vượt miền FP32.") from loi
            for ten, chi_so, x in (("normal", idx, mau), ("dark_only", itoi, x_cal[itoi]),
                                   ("outlier", idx, ngoai)):
                x.flags.writeable = False
                chung_luot = dict(
                    experiment_type="counter", sampling_strategy="random",
                    scenario=ten, calibration_size=n, repeat_id=r, seed=seed,
                    weights_sha256=bam, test_sha256=bam_test,
                    calibration_indices=",".join(map(str, chi_so)),
                    brightness=float(x.mean(dtype=np.float64)),
                    dark_quantile=q if ten == "dark_only" else None,
                    outlier_indices=",".join(map(str, idx[vi_tri])) if ten == "outlier" else "",
                    outlier_factor=he_so if ten == "outlier" else None,
                )
                for pa in phuong_an:
                    do = danh_gia(pa, x, chung, test)
                    ds.append(chuan_hoa_luot({**do, **chung_luot, "phuong_an": pa}))
    return sorted(ds, key=lambda d: (d["calibration_size"], d["repeat_id"],
                                     d["scenario"], d["phuong_an"]))


def so_sanh_nghich(config: dict, cac_luot: Iterable[Mapping]) -> list[dict]:
    """So từng kịch bản với normal cùng N, backend và nguồn dữ liệu.

    Đảo hạng khi chênh lệch tỷ lệ đạt đổi dấu nghiêm ngặt. Cùng giảm
    chất lượng xét theo mức giảm accuracy trung bình (pp). Thiếu nhóm
    trả None cho đối chiếu tương ứng. Số đo không hữu hạn gây ValueError.
    """
    ds = [chuan_hoa_luot(d) for d in cac_luot if d.get("experiment_type") == "counter"]
    bang = tong_hop_theo_n(ds, config)
    nhom = defaultdict(list)
    for d in ds:
        nhom[tuple(d[k] for k in KHOA_NHOM)].append(d)
    cap = defaultdict(dict)
    for d in bang:
        luot = nhom[tuple(d[k] for k in KHOA_NHOM)]
        cot_do = {k for x in luot for k in x if k == "brightness"
                  or k.startswith(("input_", "hidden_relu_", "output_logits_"))}
        for k in sorted(cot_do):
            day = [float(x[k]) for x in luot if x.get(k) not in (None, "")]
            if not np.isfinite(day).all():
                raise ValueError(f"Số đo {k} không hữu hạn.")
            d[k] = mean(day) if len(day) == len(luot) else None
        khoa = tuple(d[k] for k in ("calibration_size", "sampling_strategy", "backend",
                                    "weights_sha256", "source_model_sha256", "test_sha256"))
        cap[khoa][d["scenario"], d["phuong_an"]] = d

    for cac_dong in cap.values():
        for (ten, pa), d in cac_dong.items():
            goc = cac_dong.get(("normal", pa))
            d.update(delta_ty_le=None, delta_pp=None, delta_l2=None,
                     dao_hang=None, cung_giam=None)
            if not goc or "thieu_du_lieu" in (d["trang_thai"], goc["trang_thai"]):
                continue
            d["delta_ty_le"] = d["ty_le_dat"] - goc["ty_le_dat"]
            d["delta_pp"] = d["trung_binh"] - goc["trung_binh"]
            if None not in (d["l2_trung_binh"], goc["l2_trung_binh"]):
                d["delta_l2"] = d["l2_trung_binh"] - goc["l2_trung_binh"]
            a, b, x, y = (cac_dong.get((t, p)) for t in ("normal", ten) for p in PHUONG_AN_8_BIT)
            if all(v and v["trang_thai"] != "thieu_du_lieu" for v in (a, b, x, y)):
                truoc = a["ty_le_dat"] - b["ty_le_dat"]
                sau = x["ty_le_dat"] - y["ty_le_dat"]
                d["dao_hang"] = truoc * sau < 0
                d["cung_giam"] = x["trung_binh"] > a["trung_binh"] and y["trung_binh"] > b["trung_binh"]
    return bang
