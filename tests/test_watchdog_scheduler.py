

def test_watchdog_scheduler_pattern_matches_both_forms():
    """**看门狗必须认出调度器的两种启动形式**（2026-10-24 误报事故回归锁）。

    事故：调度器以脚本路径形式启动（`python.exe E:\\ai-quant\\aiq\\cli.py run`），
    而 `_find_scheduler` 只匹配模块形式 `aiq.cli run` → 看门狗在调度器**正常运行**
    时报告"调度器进程不存在"并发出告警邮件。
    """
    import re
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from watchdog import SCHED_PATTERN

    pat = re.compile(SCHED_PATTERN)
    # 两种真实启动形式都必须命中
    assert pat.search("D:\\ai-quant-data\\venv\\Scripts\\python.exe -X utf8 -m aiq.cli run")
    assert pat.search("D:\\ai-quant-data\\venv\\Scripts\\python.exe E:\\ai-quant\\aiq\\cli.py run")
    assert pat.search("python3 /home/x/ai-quant/aiq/cli.py run")
    # 不能误命中无关进程
    assert not pat.search("python.exe -m streamlit run E:\\aiq-portable\\dashboard\\app.py")
    assert not pat.search("python.exe -m pytest tests")
