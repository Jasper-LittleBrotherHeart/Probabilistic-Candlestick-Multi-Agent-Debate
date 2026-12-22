# -*- coding: utf-8 -*-
"""
公共配置、代理自动识别、实时状态落盘与中文字体工具模块。
所有文风与字段命名均采用平实清晰的量化投研术语。
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import sys
import json
import time
import socket
import logging
import urllib.request
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENDOR_KRONOS_DIR = PROJECT_ROOT / "vendor" / "Kronos"
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_ANON_DIR = PROJECT_ROOT / "data" / "anonymized"
DATA_SEC_DIR = PROJECT_ROOT / "data" / "sec_edgar_cache"
CKPT_DIR = PROJECT_ROOT / "checkpoints"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
ENV_LOCAL_FILE = PROJECT_ROOT / ".env.local"
STATE_FILE = OUTPUT_DIR / "pipeline_state.json"
LIVE_LOG_FILE = OUTPUT_DIR / "live_pipeline.log"

for _d in [DATA_RAW_DIR, DATA_ANON_DIR, DATA_SEC_DIR, CKPT_DIR, OUTPUT_DIR, FIG_DIR, NOTEBOOKS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

TICKERS_20 = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN",
    "META", "AVGO", "TSLA", "AMD", "CRM",
    "ORCL", "ADBE", "QCOM", "INTC", "AMAT",
    "MU", "NOW", "PANW", "SNPS", "ANET",
]

# 20 只美股核心科技股 SEC 10位 CIK 与敏感实体词表（含短缩写词，用于匿名盲测脱敏）
SEC_CIK_MAP = {
    "AAPL":  ("0000320193", "Apple Inc.",              ["Apple", "iPhone", "iPad", "MacBook", "Mac", "Tim Cook", "Cupertino"]),
    "MSFT":  ("0000789019", "Microsoft Corp.",         ["Microsoft", "Azure", "Windows", "Copilot", "Xbox", "Satya Nadella", "Redmond"]),
    "NVDA":  ("0001045810", "NVIDIA Corp.",            ["NVIDIA", "Nvidia", "GeForce", "CUDA", "Blackwell", "Hopper", "Jensen Huang"]),
    "GOOGL": ("0001652044", "Alphabet Inc.",           ["Alphabet", "Google", "YouTube", "Waymo", "Gemini", "Sundar Pichai", "Mountain View"]),
    "AMZN":  ("0001018724", "Amazon.com Inc.",         ["Amazon", "AWS", "Prime", "Andy Jassy", "Seattle"]),
    "META":  ("0001326801", "Meta Platforms Inc.",     ["Meta Platforms", "Meta", "Facebook", "Instagram", "WhatsApp", "Llama", "Zuckerberg"]),
    "AVGO":  ("0001730168", "Broadcom Inc.",           ["Broadcom", "VMware", "Hock Tan"]),
    "TSLA":  ("0001318605", "Tesla Inc.",              ["Tesla", "Cybertruck", "Model Y", "Model 3", "FSD", "Elon Musk"]),
    "AMD":   ("0000002488", "Advanced Micro Devices",  ["Advanced Micro Devices", "Ryzen", "EPYC", "Instinct", "Lisa Su"]),
    "CRM":   ("0001108524", "Salesforce Inc.",         ["Salesforce", "Agentforce", "Slack", "Marc Benioff"]),
    "ORCL":  ("0001341439", "Oracle Corp.",            ["Oracle", "Larry Ellison", "Safra Catz"]),
    "ADBE":  ("0000796343", "Adobe Inc.",              ["Adobe", "Photoshop", "Firefly", "Acrobat", "Shantanu Narayen"]),
    "QCOM":  ("0000804328", "Qualcomm Inc.",           ["Qualcomm", "Snapdragon", "Cristiano Amon"]),
    "INTC":  ("0000050863", "Intel Corp.",             ["Intel", "Xeon", "Core Ultra", "Pat Gelsinger", "Santa Clara"]),
    "AMAT":  ("0000006951", "Applied Materials Inc.",  ["Applied Materials", "Gary Dickerson"]),
    "MU":    ("0000723125", "Micron Technology Inc.",  ["Micron", "HBM3E", "Sanjay Mehrotra", "Boise"]),
    "NOW":   ("0001373715", "ServiceNow Inc.",         ["ServiceNow", "Bill McDermott"]),
    "PANW":  ("0001327567", "Palo Alto Networks Inc.", ["Palo Alto Networks", "Nikesh Arora", "Cortex"]),
    "SNPS":  ("0000883241", "Synopsys Inc.",           ["Synopsys", "Sassine Ghazi"]),
    "ANET":  ("0001596532", "Arista Networks Inc.",    ["Arista", "Jayshree Ullal", "EOS"]),
}

SUB_SECTOR_MAP = {
    "AAPL": "消费电子与生态", "MSFT": "云计算与企业软件",
    "NVDA": "AI算力芯片", "GOOGL": "搜索广告与云服务",
    "AMZN": "电商与云计算", "META": "社交平台与广告",
    "AVGO": "定制芯片与网络通信", "TSLA": "智能电动车与储能",
    "AMD": "数据中心与终端芯片", "CRM": "企业级SaaS软件",
    "ORCL": "企业数据库与云基础", "ADBE": "创意与数字文档软件",
    "QCOM": "移动通信与端侧芯片", "INTC": "通用处理器与代工",
    "AMAT": "半导体制造设备", "MU": "高带宽存储芯片",
    "NOW": "IT工作流SaaS", "PANW": "企业网络安全",
    "SNPS": "芯片设计自动化(EDA)", "ANET": "数据中心高速交换网络",
}


def _port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


from contextlib import contextmanager


@contextmanager
def direct_hf_download():
    """在从国内 hf-mirror.com 下载模型权重时临时绕过本机系统代理，保证满速直连。"""
    import urllib.request
    saved_env = {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")}
    orig_getproxies = urllib.request.getproxies
    orig_reg = getattr(urllib.request, "getproxies_registry", None)
    try:
        for k in saved_env:
            os.environ.pop(k, None)
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        urllib.request.getproxies = lambda: {}
        if orig_reg is not None:
            urllib.request.getproxies_registry = lambda: {}
        yield
    finally:
        urllib.request.getproxies = orig_getproxies
        if orig_reg is not None:
            urllib.request.getproxies_registry = orig_reg
        for k, v in saved_env.items():
            if v is not None:
                os.environ[k] = v


def fetch_hf_mirror_repo(repo_id: str, stage_id: str = "stage2", base_pct: int = 6) -> str:
    """
    绕过 hf_xet 与系统代理限流，直连国内 hf-mirror.com 流式拉取 config.json 与 model.safetensors 至本地目录。
    返回可直接传给 Kronos.from_pretrained() 的本地文件夹路径字符串。
    """
    safe_name = repo_id.replace("/", "__")
    local_dir = CKPT_DIR / "pretrained_hf" / safe_name
    local_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = local_dir / "config.json"
    st_file = local_dir / "model.safetensors"

    if cfg_file.exists() and st_file.exists() and st_file.stat().st_size > 100_000:
        return str(local_dir)

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ua_headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    base_url = f"https://hf-mirror.com/{repo_id}/resolve/main"

    if not cfg_file.exists():
        req_c = urllib.request.Request(f"{base_url}/config.json", headers=ua_headers)
        with opener.open(req_c, timeout=25) as r:
            cfg_file.write_bytes(r.read())

    st_url = f"{base_url}/model.safetensors"
    tmp_st = st_file.with_suffix(".part")
    for att in range(4):
        try:
            req_s = urllib.request.Request(st_url, headers=ua_headers)
            t0 = time.time()
            last_upd = 0.0
            done_b = 0
            with opener.open(req_s, timeout=40) as resp, open(tmp_st, "wb") as fp:
                total_b = int(resp.headers.get("Content-Length", "0") or 0)
                while True:
                    chunk = resp.read(524288)
                    if not chunk:
                        break
                    fp.write(chunk)
                    done_b += len(chunk)
                    now = time.time()
                    if now - last_upd >= 1.0:
                        spd = (done_b / 1048576.0) / max(now - t0, 0.1)
                        tot_str = f"/{total_b/1048576:.1f}" if total_b > 0 else ""
                        update_state(
                            stage_id, "in_progress", base_pct,
                            f"直连拉取 {repo_id.split('/')[-1]}: {done_b/1048576:.1f}{tot_str} MB ({spd:.1f} MB/s)",
                        )
                        last_upd = now
            os.replace(tmp_st, st_file)
            return str(local_dir)
        except Exception as e:
            if att == 3:
                raise RuntimeError(f"模型权重下载失败 ({repo_id}): {e}")
            time.sleep(2.0 * (att + 1))
    return str(local_dir)


def configure_local_network() -> str | None:
    """自动检测本机系统代理（如 127.0.0.1:7897），同时将本地回环与国内高速镜像加入直连白名单。"""
    no_proxy_hosts = "127.0.0.1,localhost,hf-mirror.com,mirror.nju.edu.cn,mirrors.aliyun.com"
    os.environ["NO_PROXY"] = no_proxy_hosts
    os.environ["no_proxy"] = no_proxy_hosts
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    existing = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if existing:
        return existing

    sys_proxies = urllib.request.getproxies()
    candidate = sys_proxies.get("https") or sys_proxies.get("http")
    if not candidate and _port_open("127.0.0.1", 7897):
        candidate = "http://127.0.0.1:7897"
    elif not candidate and _port_open("127.0.0.1", 7890):
        candidate = "http://127.0.0.1:7890"

    if candidate:
        if not candidate.startswith("http"):
            candidate = "http://" + candidate
        os.environ["HTTP_PROXY"] = candidate
        os.environ["HTTPS_PROXY"] = candidate
        os.environ["http_proxy"] = candidate
        os.environ["https_proxy"] = candidate
    return candidate


def load_local_api_key() -> str | None:
    """优先从本机 .env.local 读取最新保存的 Gemini API Key，其次读取系统环境变量。"""
    if ENV_LOCAL_FILE.exists():
        for line in ENV_LOCAL_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and v:
                os.environ[k] = v
                return v
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(k, "").strip()
        if val:
            return val
    return None


def setup_logger(name: str = "FinTechPipeline") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
        fh = logging.FileHandler(LIVE_LOG_FILE, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


DEFAULT_STAGES = [
    {"id": "stage0", "title": "第 0 步：配置本地运行环境", "owner": "自动环境检测", "status": "pending", "progress": 0, "detail": "检查 Python / PyTorch (GPU 或 CPU) 与依赖组件"},
    {"id": "stage1", "title": "第 1 步：SEC 披露日财报对齐与实体脱敏", "owner": "张云帆 (Group 23)", "status": "pending", "progress": 0, "detail": "拉取美股日线与 SEC 10-K/10-Q/8-K，还原单季 Q4 并正则隐去代码与公司名"},
    {"id": "stage2", "title": "第 2 步：Kronos 防泄露微调与 32 路径采样", "owner": "邓淞译 (Group 23)", "status": "pending", "progress": 0, "detail": "修复窗口归一化与验证掩码漏洞，微调分词器/预测器并并行采样 32 条未来路径"},
    {"id": "stage3", "title": "第 3 步：多规模扩展对比与胜率校准审计", "owner": "吴浩宇 (Group 23)", "status": "pending", "progress": 0, "detail": "评测 4.1M / 24.7M / 102.3M 模型 RankIC，检验 32 路径胜率 ECE 与实名记忆偏见"},
    {"id": "stage4", "title": "第 4 步：整体架构、冲突门控辩论与 CVaR 仓位优化", "owner": "宋昱君 (Group 23)", "status": "pending", "progress": 0, "detail": "整体系统设计、信号冲突动态路由多空辩论、CVaR 风险惩罚配权与 6 组消融回测"},
    {"id": "stage4b", "title": "第 5 步：标普 10 行业 50 股全市场扩展与显著性检验", "owner": "章毓 & 宋昱君 (Group 23)", "status": "pending", "progress": 0, "detail": "扩展至标普 10 大行业 50 股（4万根K线+行业限仓）并执行 Newey-West / Bootstrap 检验"},
    {"id": "stage5", "title": "第 6 步：NeurIPS 论文、13 页英文 PPT 与双语讲稿编译", "owner": "章毓 & 全组 (Group 23)", "status": "pending", "progress": 0, "detail": "自动渲染顶会风格图表、13 页汇报 PPT（含双语备注与答辩 Q&A）及 NeurIPS 论文 PDF"},
]

STAGE_TITLE_MAP = {s["id"]: (s["title"], s["owner"]) for s in DEFAULT_STAGES}


def read_state() -> dict:
    if STATE_FILE.exists():
        try:
            st = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            st["project_title"] = "AI 量化选股与风控期末项目 · 实时进度看板"
            existing_by_id = {s.get("id"): s for s in st.get("stages", [])}
            rebuilt = []
            for d in DEFAULT_STAGES:
                sid = d["id"]
                if sid in existing_by_id:
                    item = existing_by_id[sid]
                    item["title"], item["owner"] = d["title"], d["owner"]
                    rebuilt.append(item)
                else:
                    rebuilt.append(dict(d))
            st["stages"] = rebuilt
            return st
        except Exception:
            pass
    return {
        "project_title": "AI 量化选股与风控期末项目 · 实时进度看板",
        "started_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "overall_status": "initializing",
        "overall_progress": 0,
        "current_banner": "正在启动本地全自动实验流水线...",
        "stages": DEFAULT_STAGES,
        "metrics": {},
        "recent_debates": [],
        "deliverables": [],
    }


def update_state(
    stage_id: str | None = None,
    stage_status: str | None = None,
    stage_progress: int | None = None,
    stage_detail: str | None = None,
    overall_status: str | None = None,
    current_banner: str | None = None,
    metrics_patch: dict | None = None,
    debate_sample: dict | None = None,
    deliverable: str | None = None,
):
    st = read_state()
    st["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if overall_status is not None:
        st["overall_status"] = overall_status
    if current_banner is not None:
        st["current_banner"] = current_banner

    if stage_id is not None:
        for s in st.get("stages", []):
            if s["id"] == stage_id:
                if stage_status is not None:
                    s["status"] = stage_status
                if stage_progress is not None:
                    s["progress"] = int(max(0, min(100, stage_progress)))
                if stage_detail is not None:
                    s["detail"] = stage_detail
                break

    stages = st.get("stages", [])
    if stages:
        weights = [0.05, 0.11, 0.22, 0.16, 0.19, 0.19, 0.08]
        tot = sum(w * (s.get("progress", 0) / 100.0) for w, s in zip(weights, stages))
        st["overall_progress"] = round(tot * 100.0, 1)

    if metrics_patch:
        st.setdefault("metrics", {}).update(metrics_patch)
    if debate_sample:
        debates = st.setdefault("recent_debates", [])
        debates.insert(0, debate_sample)
        st["recent_debates"] = debates[:6]
    if deliverable:
        dels = st.setdefault("deliverables", [])
        if deliverable not in dels:
            dels.append(deliverable)

    tmp_path = STATE_FILE.with_suffix(".json.tmp")
    for _ in range(5):
        try:
            tmp_path.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, STATE_FILE)
            break
        except PermissionError:
            time.sleep(0.05)


def configure_chinese_matplotlib():
    """配置 Matplotlib 清晰支持中文与负号显示。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["figure.dpi"] = 300
    return plt
