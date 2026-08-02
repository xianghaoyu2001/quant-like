"""进度文件多写者保护测试（P3-5）。"""

from __future__ import annotations

import threading

from aiq.pipeline.progress import read_progress, write_progress


def test_write_progress_concurrent(tmp_path):
    """并发写进度：文件最终完整可解析，且无异常。"""
    cfg = {"paths": {"data_dir": str(tmp_path)}}

    def _w(tag: int):
        for k in range(5):
            write_progress(cfg, "cycle", f"phase{tag}", k * 10, f"msg{tag}-{k}")

    t1 = threading.Thread(target=_w, args=(1,))
    t2 = threading.Thread(target=_w, args=(2,))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    data = read_progress(cfg, "cycle")
    assert data is not None
    assert data["task"] == "cycle"
    assert data["phase"] in ("phase1", "phase2")
    assert data["pct"] in (0, 10, 20, 30, 40)
    # 无残留 tmp 文件
    assert not (tmp_path / "cycle_progress.tmp").exists()


def test_write_progress_single(tmp_path):
    cfg = {"paths": {"data_dir": str(tmp_path)}}
    write_progress(cfg, "train", "特征", 50, "计算中", run_id="r1")
    data = read_progress(cfg, "train")
    assert data["run_id"] == "r1"
    assert data["status"] == "running"
