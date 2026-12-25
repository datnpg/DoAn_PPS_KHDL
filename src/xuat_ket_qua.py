"""Bàn giao A4 từ các lượt đo trong bộ nhớ, không chạy khi import."""

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .cau_hinh import ROOT, duong_dan
from .thi_nghiem_nghich import so_sanh_nghich, tim_n_toi_thieu
from .thong_ke import (
    DIEU_KIEN, KHOA_NHOM, PHUONG_AN_8_BIT, bang_quyet_dinh, chuan_hoa_luot,
    tong_hop_theo_n,
)


_COT = ("phuong_an", "bai_toan", "kich_co", "sai_so", "thoi_gian_s",
        "bo_nho_byte", "ghi_chu", "calibration_size", "sampling_strategy",
        "repeat_id", "seed", "experiment_type", "scenario", "backend",
        "accuracy", "acc_drop_pp")
_NGUON = ("source_model_sha256", "weights_sha256", "test_sha256")


@contextmanager
def _tep_tam(dich):
    dich.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dich.parent, delete=False) as f:
        tam = Path(f.name)
    try:
        yield tam
        tam.replace(dich)
    finally:
        tam.unlink(missing_ok=True)


def _ghi_csv(tep, ds, dau=()):
    cot = list(dau) + sorted({k for d in ds for k in d} - set(dau))
    with _tep_tam(tep) as tam:
        with tam.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=cot)
            writer.writeheader()
            writer.writerows(ds)


def _chuan_bi(config, cac_luot):
    ds, doi_chung, thieu = [], set(), Counter()
    for dong in cac_luot:
        pa = dong["phuong_an"]
        if pa in ("FP32", "FP16"):
            if pa in doi_chung or dong.get("calibration_size") not in (None, ""):
                raise ValueError("Trùng đối chứng hoặc gán N hiệu chuẩn cho FP.")
            doi_chung.add(pa)
            d = dict(dong)
            d["experiment_type"] = "reference"
        else:
            d = chuan_hoa_luot(dong)
            if d.get("seed") in (None, ""):
                thieu["seed"] += 1
            if d["backend"] == "unspecified":
                thieu["backend"] += 1
        d.setdefault("bai_toan", config["data"]["dataset_name"])
        chu = config["project"]["owners"][pa]
        ghi_chu = d.get("ghi_chu") or ""
        if chu not in ghi_chu:
            d["ghi_chu"] = " | ".join(filter(None, (chu, ghi_chu)))
        for k in ("sai_so", "thoi_gian_s", "bo_nho_byte", "accuracy", "acc_drop_pp"):
            v = d.get(k)
            if v in ("", None):
                thieu[k] += 1
                continue
            x = float(v)
            if (not isfinite(x) or isinstance(v, bool) or (k != "acc_drop_pp" and x < 0)
                    or (k == "accuracy" and x > 1) or (k == "acc_drop_pp" and abs(x) > 100)
                    or (k == "bo_nho_byte" and not x.is_integer())):
                raise ValueError(f"Sai đơn vị hoặc giá trị của {k}.")
        ds.append(d)
    if not ds:
        raise ValueError("Chưa có dòng kết quả.")
    ds.sort(key=lambda d: tuple(d.get(k, "") for k in (*KHOA_NHOM, "repeat_id")))
    return ds, dict(sorted(thieu.items()))


def _nhom_hinh(d):
    return tuple(d[k] for k in (*DIEU_KIEN, *_NGUON))


def _ve_truc(ax, loai, ds, n_min, config):
    e = config["experiment"]
    ns = sorted({d["calibration_size"] for d in ds})
    vi_tri = {n: i for i, n in enumerate(ns)}
    if loai == "ty_le_dat":
        ax.axhline(e["target_pass_rate"], color="#92400e", ls="--", label="Mục tiêu")
        ax.set_ylim(-.03, 1.05)
    if loai == "so_sanh":
        # Chỉ đặt cạnh nhau hai nhóm đủ lượt ở cùng N.
        dem = Counter(d["calibration_size"] for d in ds if d["trang_thai"] != "thieu_du_lieu")
        ds = [d for d in ds if dem[d["calibration_size"]] == 2]
    hai_phuong_an = len({d["phuong_an"] for d in ds}) == 2
    for i, pa in enumerate(PHUONG_AN_8_BIT):
        dong = sorted((d for d in ds if d["phuong_an"] == pa),
                      key=lambda d: d["calibration_size"])
        if not dong:
            continue
        mau = ("#1656a7", "#b44217")[i]
        x = [vi_tri[d["calibration_size"]] for d in dong]
        if loai == "sai_so_l2":
            ax.plot(x, [d["l2_trung_binh"] for d in dong], "o-", color=mau, label=pa)
        elif loai == "ty_le_dat":
            p = [d["ty_le_dat"] for d in dong]
            duoi = [d["ty_le_dat"] - d["ci_lower"] for d in dong]
            tren = [d["ci_upper"] - d["ty_le_dat"] for d in dong]
            # Dịch nhẹ trong cùng nhóm N để hai khoảng Wilson không che nhau.
            lech = (i - .5) * .12 if hai_phuong_an else 0
            toa_do = [v + lech for v in x]
            ax.errorbar(toa_do, p, yerr=[duoi, tren], fmt="o-", color=mau, capsize=4, label=pa)
            n = n_min.get(pa)
            if n is not None:
                j = x.index(vi_tri[n])
                ax.plot(toa_do[j], p[j], "*", ms=14, color=mau, mec="black",
                        label=f"{pa} N tối thiểu = {n}")
        else:
            ax.bar([v + (i - .5) * .36 for v in x], [d["trung_binh"] for d in dong],
                   width=.36, color=mau, label=pa)
    if not ds:
        ax.text(.5, .5, "Chưa đủ cặp cùng điều kiện", transform=ax.transAxes, ha="center")
    if any(d["trang_thai"] == "thieu_du_lieu" for d in ds):
        ax.text(.99, .03, "Có nhóm thiếu lượt", transform=ax.transAxes, ha="right")
    ax.set_xticks(range(len(ns)), ns)
    ax.set_xlim(-.5, len(ns) - .5)
    ax.set_xlabel("N (ảnh hiệu chuẩn)")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, ncols=2)


def _ve_hinh(thu_muc, bang, toi_thieu, config):
    nhom, moc = defaultdict(list), defaultdict(dict)
    for d in bang:
        nhom[_nhom_hinh(d)].append(d)
    for d in toi_thieu:
        if d["n_toi_thieu"] is not None:
            moc[_nhom_hinh(d)][d["phuong_an"]] = d["n_toi_thieu"]
    c = config["uncertainty"]["confidence_level"]
    nhan = {"sai_so_l2": "L2 logits trung bình (đơn vị logits)",
            "ty_le_dat": f"Tỷ lệ đạt (Wilson {c:.2%})",
            "so_sanh": "Giảm accuracy trung bình (điểm phần trăm)"}
    tep = []
    for loai, truc_y in nhan.items():
        # Figure trực tiếp với Agg, không đăng ký cửa sổ hay giữ figure trong pyplot.
        fig = Figure(figsize=(9, 3.8 * len(nhom)), layout="constrained")
        FigureCanvasAgg(fig)
        try:
            for i, (khoa, ds) in enumerate(sorted(nhom.items()), 1):
                ax = fig.add_subplot(len(nhom), 1, i)
                loai_tn, kich_ban, chien_luoc, backend = khoa[:4]
                ten = {"main": "Thí nghiệm chính", "counter": "Thí nghiệm nghịch",
                       "normal": "Bình thường", "dark_only": "Nhóm tối", "outlier": "Ngoại lai",
                       "random": "Ngẫu nhiên", "stratified_brightness": "Phân tầng độ sáng"}
                tieu_de = [ten.get(k, k) for k in (loai_tn, kich_ban, chien_luoc)]
                ax.set_title(" · ".join([*tieu_de, backend]), fontsize=11)
                ax.set_ylabel(truc_y)
                _ve_truc(ax, loai, ds, moc[khoa], config)
            dich = thu_muc / f"{loai}.png"
            with _tep_tam(dich) as tam:
                fig.savefig(tam, format="png", dpi=120)
            tep.append(dich)
        finally:
            fig.clear()
    return tep


def xuat_ket_qua(
    config: dict, cac_luot: Iterable[Mapping], *, root: str | Path = ROOT,
) -> dict:
    """Ghi đè nguyên tử từng CSV UTF-8 và PNG, trả đường dẫn và số ô thiếu.

    Mỗi dict là một lượt, L2 toàn logits so FP32, thời gian giây và dung
    lượng tệp đã lưu theo byte. Ô chưa đo để trống. Trùng lượt, sai đơn vị
    hoặc dữ liệu không hợp lệ gây ValueError trước khi ghi.
    """
    chinh = duong_dan(config, "main_csv", root=root)
    thu_muc = duong_dan(config, "tables_dir", root=root)
    hinh = duong_dan(config, "figures_dir", root=root)
    ds, thieu = _chuan_bi(config, cac_luot)
    bang = tong_hop_theo_n(ds, config)
    toi_thieu = tim_n_toi_thieu(config, bang)
    phu = {"thong_ke_theo_n": bang, "bang_quyet_dinh": bang_quyet_dinh(bang),
           "co_mau_toi_thieu": toi_thieu if any(d["experiment_type"] == "main" for d in bang) else [],
           "thi_nghiem_nghich": so_sanh_nghich(config, ds)}
    tep = {}
    for ten, rows in phu.items():
        if rows:
            tep[ten] = thu_muc / f"{ten}.csv"
            _ghi_csv(tep[ten], rows)
    png = _ve_hinh(hinh, bang, toi_thieu, config) if bang else []
    _ghi_csv(chinh, ds, _COT)
    return {"main_csv": chinh, "tables": tep, "figures": png, "thieu": thieu}
