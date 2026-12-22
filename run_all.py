# -*- coding: utf-8 -*-
"""
《金融科技与人工智能》期末项目 · 第 23 组 — 全流程自动化总控脚本 (run_all.py)
小组成员：宋昱君 (Yujun Song)、邓淞译 (Songyi Deng)、张云帆 (Yunfan Zhang)、吴浩宇 (Haoyu Wu)、章毓 (Yu Zhang)

用法：
  1. 快速增量/缓存复现并重新编译全部图表、PPT 与报告（无需 API Key，秒级/分钟级完成）：
     python run_all.py
  2. 从零重新运行指定或全部阶段（若重跑 Stage 4 在线大模型辩论，需配置 GEMINI_API_KEY）：
     python run_all.py --from-scratch
"""
import os
import sys
import json
import argparse
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import (
    OUTPUT_DIR, LIVE_LOG_FILE, STATE_FILE, DEFAULT_STAGES,
    configure_local_network, setup_logger, update_state, read_state,
)


def _find_working_python() -> str:
    """
    优先检查当前运行的 Python 解释器是否已安装核心依赖（同时兼容 GPU 与 CPU 机器）；
    若当前解释器缺少依赖且项目下存在 .venv，则自动切换到 .venv。
    """
    probe_stmt = (
        "import torch, pandas, numpy, scipy, einops, safetensors, matplotlib, pptx, qrcode; "
        "dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'; "
        "print('PY_OK|' + torch.__version__ + '|' + dev)"
    )
    candidates = [Path(sys.executable)]
    win_venv = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    posix_venv = PROJECT_ROOT / ".venv" / "bin" / "python"
    for vp in (win_venv, posix_venv):
        if vp.exists() and vp.resolve() != Path(sys.executable).resolve():
            candidates.insert(0, vp)

    for cand in candidates:
        try:
            r = subprocess.run([str(cand), "-c", probe_stmt], capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and "PY_OK|" in r.stdout:
                return str(cand)
        except Exception:
            continue
    return sys.executable


def ensure_environment(logger) -> str:
    update_state(
        stage_id="stage0", stage_status="in_progress", stage_progress=20,
        stage_detail="正在检查 Python / PyTorch (GPU/CPU) 与依赖包...",
        overall_status="running",
        current_banner="阶段 0/6：检查本地运行环境...",
    )
    py_exe = _find_working_python()
    probe_stmt = (
        "import torch, pandas, numpy, scipy, einops, safetensors, matplotlib, pptx, qrcode; "
        "dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'; "
        "print('ENV_READY: PyTorch ' + torch.__version__ + ' (' + dev + ')')"
    )
    probe = subprocess.run([py_exe, "-c", probe_stmt], capture_output=True, text=True)
    if probe.returncode != 0:
        req_file = PROJECT_ROOT / "requirements.txt"
        if req_file.exists():
            logger.info(f"当前环境缺少部分依赖，正在执行 pip install -r {req_file.name} ...")
            subprocess.check_call([py_exe, "-m", "pip", "install", "-r", str(req_file)])
            probe = subprocess.run([py_exe, "-c", probe_stmt], capture_output=True, text=True, check=True)
        else:
            raise RuntimeError(f"依赖检查未通过:\n{probe.stderr}")

    info = probe.stdout.strip().replace("ENV_READY: ", "")
    logger.info(f"运行环境就绪: {info} | Python: {py_exe}")
    update_state("stage0", "done", 100, f"环境就绪 ({info})")
    return py_exe


def run_streamed(cmd: list[str], logger, env=None):
    merged_env = os.environ.copy()
    merged_env["PYTHONUNBUFFERED"] = "1"
    merged_env["PYTHONIOENCODING"] = "utf-8"
    merged_env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    merged_env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    if env:
        merged_env.update(env)

    logger.info("执行命令: " + " ".join(str(x) for x in cmd))
    proc = subprocess.Popen(
        [str(x) for x in cmd],
        cwd=str(PROJECT_ROOT),
        env=merged_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    with open(LIVE_LOG_FILE, "a", encoding="utf-8") as lf:
        for line in proc.stdout:
            clean = line.rstrip()
            if clean:
                lf.write(clean + "\n")
                lf.flush()
                print(clean, flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"子进程退出码非零 ({ret}): {' '.join(str(x) for x in cmd)}")


def main():
    parser = argparse.ArgumentParser(description="Group 23 FinTech & AI Full Pipeline Runner")
    parser.add_argument("--from-scratch", action="store_true", help="忽略阶段产物缓存，重新顺序执行各阶段")
    args = parser.parse_args()

    proxy = configure_local_network()
    if not STATE_FILE.exists():
        st = read_state()
        st["stages"] = DEFAULT_STAGES
        STATE_FILE.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")

    logger = setup_logger("Group23_Runner")
    logger.info(f"========== 第 23 组《金融科技与人工智能》全自动实验流水线启动 (代理: {proxy or '直连'}) ==========")

    try:
        py_exe = ensure_environment(logger)
        force = args.from_scratch

        # 阶段 1：SEC 披露日对齐、Q4 单季还原与零泄露实体脱敏（张云帆）
        if force or not ((OUTPUT_DIR / "pit_multimodal_context.parquet").exists() and (OUTPUT_DIR / "stage1_data_audit.json").exists()):
            run_streamed([py_exe, str(PROJECT_ROOT / "src" / "stage1_data_and_sec_pit.py")], logger)
        else:
            logger.info("[Stage 1] 检测到防穿越行情与 SEC 脱敏财报数据已就绪，直接复用。")
            update_state("stage1", "done", 100, "已复用防穿越行情与 SEC 脱敏财报数据")

        # 阶段 2：Kronos 两阶段防泄露微调与 32 路径蒙特卡洛采样（邓淞译）
        if force or not ((OUTPUT_DIR / "kronos_mc32_signals_full.parquet").exists() and (OUTPUT_DIR / "stage2_kronos_summary.json").exists()):
            run_streamed([py_exe, str(PROJECT_ROOT / "src" / "stage2_kronos_finetune_mc32.py")], logger)
        else:
            logger.info("[Stage 2] 检测到微调 Kronos 权重与 32 路径概率分布表已就绪，直接复用。")
            update_state("stage2", "done", 100, "已复用微调 Kronos 权重与 32 路径概率信号")

        # 阶段 3：4.1M / 24.7M / 102.3M 规模对比与 ECE 胜率校准审计（吴浩宇）
        if force or not (OUTPUT_DIR / "stage3_scaling_calibration.json").exists():
            run_streamed([py_exe, str(PROJECT_ROOT / "src" / "stage3_scaling_and_calibration.py")], logger)
        else:
            logger.info("[Stage 3] 检测到多规模扩展评测与校准结果已就绪，直接复用。")
            update_state("stage3", "done", 100, "已复用多规模评测与 ECE 校准结果")

        # 阶段 4：冲突门控多空辩论、CVaR 仓位优化、6 组消融回测与记忆偏见审计（宋昱君）
        if force or not ((OUTPUT_DIR / "ablation_6strategies_metrics.csv").exists() and (OUTPUT_DIR / "routing_efficiency.json").exists()):
            run_streamed([py_exe, str(PROJECT_ROOT / "src" / "stage4_gemini_debate_and_backtest.py")], logger)
        else:
            logger.info("[Stage 4] 检测到冲突门控辩论与 Tech-20 消融回测结果已就绪，直接复用。")
            update_state("stage4", "done", 100, "已复用冲突门控辩论与 6 组消融回测结果")

        # 阶段 4B：标普 10 大行业 50 股全市场扩展验证（章毓 & 宋昱君）
        if force or not (OUTPUT_DIR / "stage4b_multisector_summary.json").exists():
            run_streamed([py_exe, str(PROJECT_ROOT / "src" / "stage4b_multisector_expansion.py")], logger)
        else:
            logger.info("[Stage 4B] 检测到标普 10 行业 50 股全市场扩展回测结果已就绪，直接复用。")
            update_state("stage4b", "done", 100, "已复用标普 10 行业 50 股全市场扩展结果")

        # 阶段 5：重新渲染全部顶会图表、13 页汇报 PPT、双语口语讲稿与 NeurIPS 论文 PDF
        run_streamed([py_exe, str(PROJECT_ROOT / "src" / "stage5_generate_pptx_and_deliverables.py")], logger)

        # 同步最新产物至 deliverables/ 提交目录（若存在）
        deliv_dir = PROJECT_ROOT / "deliverables"
        if deliv_dir.exists():
            import shutil
            sync_pairs = [
                (OUTPUT_DIR / "NeurIPS26_Talk_Slides_v2.pptx", deliv_dir / "Group23_Presentation_Slides.pptx"),
                (OUTPUT_DIR / "NeurIPS26_Talk_Beamer.pdf", deliv_dir / "Group23_Presentation_Beamer.pdf"),
                (OUTPUT_DIR / "NeurIPS_Paper_Report.pdf", deliv_dir / "Group23_NeurIPS_Paper_Report.pdf"),
                (OUTPUT_DIR / "NeurIPS26_Bilingual_Speaker_Notes.md", deliv_dir / "Group23_Speaker_Notes_and_Defense_QA.md"),
            ]
            for src_f, dst_f in sync_pairs:
                if src_f.exists():
                    try:
                        shutil.copy2(src_f, dst_f)
                    except PermissionError:
                        pass

        logger.info("========== 全部实验核验与图表/PPT/报告编译 100% 完成 ==========")

    except Exception as e:
        logger.exception(f"流水线运行遇到异常: {e}")
        update_state(overall_status="error", current_banner=f"运行异常: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
