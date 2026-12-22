"""Kiểm thử GD02 trên Digits thật và cấu hình tùy chỉnh."""

from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml
from sklearn.datasets import load_digits

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import du_lieu
from src.cau_hinh import LoiCauHinh, doc_cau_hinh


def test_du_lieu_goc_va_phan_tang():
    cfg = doc_cau_hinh()
    arrays = du_lieu.chuan_bi_du_lieu(cfg)
    x, y = load_digits(return_X_y=True)
    ids = []
    seen = set()
    for name in ("train", "cal", "test"):
        n = cfg["data"][name + "_size"]
        index = arrays["idx_" + name]
        images, labels = arrays["X_" + name], arrays["y_" + name]
        assert images.shape == (n, 64)
        assert index.shape == labels.shape == (n,)
        assert images.dtype == np.float32
        assert index.dtype == labels.dtype == np.int64
        assert 0 <= images.min() <= images.max() <= 1
        np.testing.assert_array_equal(images, x[index] / 16)
        np.testing.assert_array_equal(labels, y[index])
        counts = np.bincount(labels, minlength=10)
        assert (counts > 0).all()
        assert np.max(abs(counts - np.bincount(y) * n / len(y))) < 2
        ids.extend(index)
        keys = set(map(bytes, images))
        assert seen.isdisjoint(keys)
        seen.update(keys)
    assert sorted(ids) == list(range(len(y)))


@pytest.mark.parametrize("stratify", [False, True])
def test_doi_tham_so(stratify):
    cfg = doc_cau_hinh()
    cfg["data"].update(train_size=980, cal_size=420, scale_divisor=32,
                       stratify_split=stratify)
    cfg["seeds"]["split_seed"] = 0
    a = du_lieu.chuan_bi_du_lieu(cfg)
    assert len(a["X_train"]) == 980 and len(a["X_cal"]) == 420
    assert a["X_test"].max() == 0.5
    cfg["seeds"]["split_seed"] = 1
    b = du_lieu.chuan_bi_du_lieu(cfg)
    assert not np.array_equal(a["idx_train"], b["idx_train"])


def test_sai_tong():
    cfg = doc_cau_hinh()
    cfg["data"]["train_size"] += 1
    with pytest.raises(LoiCauHinh):
        du_lieu.chuan_bi_du_lieu(cfg)


def test_chan_trung_anh(monkeypatch):
    cfg = doc_cau_hinh()
    arrays = du_lieu.chuan_bi_du_lieu(cfg)
    x, y = load_digits(return_X_y=True)
    x[arrays["idx_test"][0]] = x[arrays["idx_train"][0]]
    monkeypatch.setattr(du_lieu, "load_digits", lambda **kwargs: (x, y))
    with pytest.raises(ValueError, match="trùng nội dung"):
        du_lieu.chuan_bi_du_lieu(cfg)


def test_cli_ngoai_tuyen_hai_lan(tmp_path):
    cfg = doc_cau_hinh()
    cfg["seeds"]["split_seed"] = 123
    cfg["paths"]["processed_dir"] = "data/kiem_thu"
    source = tmp_path / "custom.yaml"
    source.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    for name in ("src/cau_hinh.py", "src/du_lieu.py", "scripts/prepare_data.py"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    code = """
import sys, runpy
from pathlib import Path
def block(event, args):
    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):
        raise RuntimeError(event)
sys.addaudithook(block)
script = Path(sys.argv[1])
sys.path.insert(0, str(script.parents[1]))
sys.argv = sys.argv[1:]
runpy.run_path(str(script), run_name='__main__')
"""
    expected = du_lieu.chuan_bi_du_lieu(cfg)
    target = tmp_path / "data/kiem_thu/digits.npz"
    for _ in range(2):
        target.unlink(missing_ok=True)
        subprocess.run([sys.executable, "-c", code, str(tmp_path / "scripts/prepare_data.py"),
                        "--config", str(source)], cwd=tmp_path, check=True)
        with np.load(target, allow_pickle=False) as saved:
            assert set(saved.files) == set(expected)
            for key, value in expected.items():
                np.testing.assert_array_equal(saved[key], value, strict=True)
