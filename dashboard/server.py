# -*- coding: utf-8 -*-
"""
本地实时任务监控看板 (http://127.0.0.1:8765) —— 通俗易懂版，适合全组同学实时观看实验进展。
"""
import os
import sys
import json
import time
import mimetypes
import threading
import subprocess
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.common import OUTPUT_DIR, FIG_DIR, ENV_LOCAL_FILE, LIVE_LOG_FILE, read_state, load_local_api_key

GPU_CACHE = {"name": "检测中...", "util": 0, "mem_used": 0, "mem_total": 16380, "temp": 0}


def _poll_gpu_forever():
    while True:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 5:
                    GPU_CACHE["name"] = parts[0]
                    GPU_CACHE["util"] = int(float(parts[1]))
                    GPU_CACHE["mem_used"] = int(float(parts[2]))
                    GPU_CACHE["mem_total"] = int(float(parts[3]))
                    GPU_CACHE["temp"] = int(float(parts[4]))
        except Exception:
            pass
        time.sleep(2.0)


FIG_CAPTIONS = {
    "fig_prob_motivation.png": "Slide 2 Schematic (NeurIPS Style): 动机对比示意图 —— 单纯 K 线模型 vs 无概率约束的多智能体辩论",
    "fig_rw1_kronos.png": "Slide 3 Related Work I (NeurIPS Style): Kronos (AAAI '26) BSQ 分层 K 线分词与 32 路径采样机制示意图",
    "fig_rw2_agents_deepfund.png": "Slide 4 Related Work II (NeurIPS Style): TradingAgents 辩论架构与 DeepFund (NeurIPS '25) 防泄露时间线示意图",
    "fig00_method_architecture.png": "Slide 5 / Paper Fig 1 (NeurIPS Style): 整体方法架构图（四阶段虚线模块 + K线/概率密度/冲突门控）",
    "fig01_pit_fundamentals.png": "Fig 1 (NeurIPS Style): 20 只匿名科技股按实际披露日对齐的营收增速与利润率/研发分布",
    "fig02_kronos_loss_and_mc_fan.png": "Fig 2 (NeurIPS Style): Kronos 防泄露微调收敛曲线 & 未来 5 日 32 路径蒙特卡洛扇形区间",
    "fig03_kronos_zeroshot_vs_ft.png": "Fig 3 (NeurIPS Style): 2026 样本外盲测 —— 未微调 vs 防泄露微调 vs 32路径风险调整净值对比",
    "fig04_scaling_and_calibration.png": "Fig 4 (NeurIPS Style): 4.1M / 24.7M / 102.3M 规模扩展对比 & 32 路径胜率校准曲线",
    "fig05_ablation_nav_and_drawdown.png": "Fig 5 (NeurIPS Style): Tech-20 六组消融策略样本外净值与水下回撤曲线",
    "fig06_memory_bias_and_api_savings.png": "Fig 6 (NeurIPS Style): 实名 vs 匿名大模型记忆偏见偏移 & 分级调用算力节省对比",
    "fig07_multisector50_expansion.png": "Fig 7 (NeurIPS Style): 标普 10 大行业 50 股全市场大规模扩展净值 & GICS 行业收益归因",
}


def build_dashboard_html(public_mode: bool = False, live_tunnel: bool = False) -> str:
    use_static_json = public_mode and not live_tunnel
    api_url_js = (
        """
async function fetchStatusData() {
  try {
    const r = await fetch("./status.json?t=" + Date.now(), {cache: "no-store"});
    if (r.ok) return await r.json();
  } catch (e) {}
  return null;
}
"""
        if use_static_json
        else """
async function fetchStatusData() {
  const r = await fetch("/api/status?t=" + Date.now());
  return await r.json();
}
"""
    )

    fig_prefix = "./figures/" if use_static_json else "/outputs/figures/"
    refresh_ms = "10000" if use_static_json else "1500"
    sync_label = (
        "GitHub Pages 静态镜像 · 每 10 秒同步"
        if use_static_json
        else ("本机实时公网直播 · 每 1.5 秒动态刷新" if live_tunnel else "本机实时看板 · 每 1.5 秒自动刷新")
    )

    key_card_html = (
        f"""
    <div class="card">
      <div class="sec-title">
        <span>公网只读访问说明</span>
        <span style="font-size:12px; color:#34d399;">✅ 安全只读模式</span>
      </div>
      <div style="font-size:12.5px; color:#cbd5e1; margin-top:6px; line-height:1.65;">
        本页面为小组协作专用的<b>公网只读实时进度看板</b>（{"直连本机服务器每 1.5 秒实时更新显卡算力与日志" if live_tunnel else "由 GitHub Pages 自动同步托管"}）。<br/>
        <span style="color:var(--muted);">注：大模型 API 密钥仅保存在项目负责人本机，本公网页面不含任何隐私密钥或修改入口。</span>
      </div>
    </div>
"""
        if public_mode
        else """
    <div class="card">
      <div class="sec-title">
        <span>第 4 步 AI 辩论所需密钥 (Gemini API Key)</span>
        <span id="keyStatus" style="font-size:12px; color:#fbbf24;">等待填写</span>
      </div>
      <div style="font-size:12px; color:var(--muted); margin-top:4px;">
        前 3 步全用本机显卡直接跑，不需要密钥；填入密钥后，第 4 步多空辩论会和第 5 步 PPT 生成会自动无缝接力（密钥仅存于本机 <code>.env.local</code>）。
      </div>
      <div class="key-box">
        <input id="apiKeyInput" type="password" class="key-input" placeholder="粘贴 Google AI Studio 的 GEMINI_API_KEY (AIza...)" />
        <button class="btn" onclick="saveKey()">保存密钥</button>
      </div>
      <div id="keyMsg" style="font-size:12px; color:#34d399; margin-top:6px;"></div>
    </div>
"""
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI 量化选股期末项目 · 全自动实验进度看板</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111827;
    --panel-2: #1e293b;
    --border: #283548;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --blue: #3b82f6;
    --green: #10b981;
    --amber: #f59e0b;
    --red: #ef4444;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: var(--bg);
    color: var(--text);
    padding: 16px 18px 40px;
    line-height: 1.55;
  }}
  .wrap {{ max-width: 1260px; margin: 0 auto; display: flex; flex-direction: column; gap: 15px; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }}
  .header-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; }}
  .title {{ font-size: 19px; font-weight: 700; }}
  .sub {{ font-size: 12.5px; color: var(--muted); margin-top: 4px; }}
  .badge {{
    display: inline-flex; align-items: center; gap: 6px;
    padding: 4px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
  }}
  .badge-run {{ background: rgba(59,130,246,0.18); color: #60a5fa; border: 1px solid rgba(59,130,246,0.4); }}
  .badge-wait {{ background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }}
  .badge-done {{ background: rgba(16,185,129,0.18); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }}
  .badge-err {{ background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; background: currentColor; animation: pulse 1.4s infinite; }}
  @keyframes pulse {{ 0%, 100% {{ opacity: 1; }} 50% {{ opacity: 0.35; }} }}

  .prog-track {{ width: 100%; height: 11px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 12px; }}
  .prog-bar {{ height: 100%; background: linear-gradient(90deg, #2563eb, #10b981); transition: width 0.4s ease; }}
  .banner-row {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-top: 8px; font-size: 13px; color: #cbd5e1; }}

  .intro-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 11px; margin-top: 10px; }}
  @media (max-width: 860px) {{ .intro-grid {{ grid-template-columns: 1fr; }} }}
  .intro-box {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 9px; padding: 11px 13px; font-size: 12.5px; color: #cbd5e1; }}
  .intro-box b {{ color: #60a5fa; display: block; margin-bottom: 4px; font-size: 13px; }}

  .grid-top {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 14px; }}
  @media (max-width: 900px) {{ .grid-top {{ grid-template-columns: 1fr; }} }}

  .gpu-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin-top: 10px; }}
  .stat-box {{ background: var(--panel-2); border-radius: 8px; padding: 10px 12px; border: 1px solid var(--border); }}
  .stat-lbl {{ font-size: 11.5px; color: var(--muted); }}
  .stat-val {{ font-size: 17px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}

  .key-box {{ display: flex; gap: 8px; margin-top: 10px; }}
  .key-input {{
    flex: 1; background: #0f172a; border: 1px solid var(--border); color: var(--text);
    padding: 8px 11px; border-radius: 8px; font-size: 13px; outline: none;
  }}
  .key-input:focus {{ border-color: var(--blue); }}
  .btn {{
    background: var(--blue); color: #fff; border: none; border-radius: 8px;
    padding: 8px 15px; font-size: 13px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ background: #2563eb; }}

  .stages-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  @media (max-width: 960px) {{ .stages-grid {{ grid-template-columns: 1fr; }} }}
  .st-card {{
    background: var(--panel-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px; display: flex; flex-direction: column; gap: 6px;
  }}
  .st-card.active {{ border-color: #3b82f6; box-shadow: 0 0 0 1px rgba(59,130,246,0.35); }}
  .st-card.done {{ border-color: rgba(16,185,129,0.5); }}
  .st-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; }}
  .st-title {{ font-size: 13.5px; font-weight: 700; }}
  .st-owner {{ font-size: 11px; color: var(--muted); background: rgba(148,163,184,0.14); padding: 2px 8px; border-radius: 99px; white-space: nowrap; }}
  .st-detail {{ font-size: 12px; color: #cbd5e1; min-height: 18px; }}
  .st-mini-track {{ height: 6px; background: #0f172a; border-radius: 99px; overflow: hidden; margin-top: 2px; }}
  .st-mini-bar {{ height: 100%; background: var(--blue); transition: width 0.3s ease; }}
  .st-card.done .st-mini-bar {{ background: var(--green); }}

  .metrics-strip {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin-top: 10px; }}
  .fig-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-top: 10px; }}
  @media (max-width: 820px) {{ .fig-grid {{ grid-template-columns: 1fr; }} }}
  .fig-box {{ background: #fff; border-radius: 8px; padding: 8px; border: 1px solid var(--border); }}
  .fig-box img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
  .fig-cap {{ font-size: 12px; color: #1e293b; font-weight: 600; padding: 6px 4px 2px; text-align: center; }}

  .two-col {{ display: grid; grid-template-columns: 1fr 1.15fr; gap: 14px; }}
  @media (max-width: 960px) {{ .two-col {{ grid-template-columns: 1fr; }} }}
  .debate-item {{ background: var(--panel-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; margin-top: 8px; font-size: 12px; }}
  .log-box {{
    background: #070b14; border: 1px solid var(--border); border-radius: 8px;
    padding: 10px 12px; font-family: Consolas, "Courier New", monospace; font-size: 11.5px;
    color: #a7f3d0; height: 270px; overflow-y: auto; white-space: pre-wrap; margin-top: 8px;
  }}
  .sec-title {{ font-size: 14.5px; font-weight: 700; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div class="header-top">
      <div>
        <div class="title" id="projTitle">AI 量化选股与风控期末项目 · 实时进度看板</div>
        <div class="sub">把「看 K 线预测涨跌的数学模型」和「看财报开辩论会的 AI 投研团队」结合起来，按严格防作弊规则在 2026 年最新美股上实测</div>
      </div>
      <div id="overallBadge" class="badge badge-run"><span class="dot"></span><span id="overallStatusTxt">运行中</span></div>
    </div>
    <div class="prog-track"><div class="prog-bar" id="overallBar" style="width: 2%"></div></div>
    <div class="banner-row">
      <span id="bannerTxt">正在同步最新实验状态...</span>
      <span id="pctTxt" style="font-weight:700; font-variant-numeric: tabular-nums;">0.0%</span>
    </div>
  </div>

  <div class="card">
    <div class="sec-title">
      <span>30 秒看懂我们小组在做什么（结合的 3 篇顶会文献）</span>
      <span style="font-size:12px; color:var(--muted);">{sync_label}</span>
    </div>
    <div class="intro-grid">
      <div class="intro-box">
        <b>1. Kronos（AAAI 2026，清华大学）</b>
        专门学股票 K 线走势的“K线版 GPT”。我们修掉了它原代码的 3 处漏洞，并让它一次模拟未来 5 天的 <b>32 种涨跌走势</b>，算出上涨胜率和最坏暴跌幅度（CVaR）。
      </div>
      <div class="intro-box">
        <b>2. TradingAgents（AAAI 2025 Workshop）</b>
        让大模型扮演多头、空头和风控官开辩论会。我们把 Kronos 算出的概率和风险塞进辩论桌，且<b>只在信号打架时才开深度辩论</b>，省下一半调用成本。
      </div>
      <div class="intro-box">
        <b>3. DeepFund（NeurIPS 2025，港科大）</b>
        指出 AI 炒股回测常见“背历史答案作弊”。我们全部在 <b>2026.04–11 全新行情</b>上测试，财报严格按发公告日对齐、次日开盘成交，还抹掉股票名做“蒙眼盲测”。
      </div>
    </div>
  </div>

  <div class="grid-top">
    <div class="card">
      <div class="sec-title">
        <span>本地训练显卡实时状态</span>
        <span id="gpuName" style="font-size:12px; color:var(--muted);">NVIDIA RTX 4060 Ti (16GB)</span>
      </div>
      <div class="gpu-row">
        <div class="stat-box"><div class="stat-lbl">显卡算力占用</div><div class="stat-val" id="gpuUtil">-- %</div></div>
        <div class="stat-box"><div class="stat-lbl">显存使用量</div><div class="stat-val" id="gpuMem">-- / -- MB</div></div>
        <div class="stat-box"><div class="stat-lbl">显卡温度</div><div class="stat-val" id="gpuTemp">-- °C</div></div>
      </div>
    </div>
    {key_card_html}
  </div>

  <div class="card">
    <div class="sec-title"><span>五人小组分工与全自动流水线进度</span><span id="updatedAt" style="font-size:12px; color:var(--muted);"></span></div>
    <div class="stages-grid" id="stagesGrid" style="margin-top:12px;"></div>
  </div>

  <div class="card" id="metricsCard" style="display:none;">
    <div class="sec-title"><span>目前已跑出的真实实验数字</span></div>
    <div class="metrics-strip" id="metricsStrip"></div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="sec-title"><span>AI 多空辩论实况 & 已生成文件</span></div>
      <div id="deliverablesBox" style="margin-top:8px; font-size:12.5px; color:#93c5fd;"></div>
      <div id="debatesBox"><div style="color:var(--muted); font-size:12.5px; margin-top:10px;">跑到第 4 步后，这里会实时展示多头研究员、空头研究员和风控裁判的吵架记录...</div></div>
    </div>
    <div class="card">
      <div class="sec-title"><span>后台自动运行日志</span><span style="font-size:11.5px; color:var(--muted);">自动同步最新进展</span></div>
      <div class="log-box" id="logBox">正在连接日志...</div>
    </div>
  </div>

  <div class="card" id="figsCard" style="display:none;">
    <div class="sec-title"><span>实时产出的高清实验图表（将直接放进 15 分钟汇报 PPT）</span></div>
    <div class="fig-grid" id="figsGrid"></div>
  </div>
</div>

<script>
let knownFigs = "";
{api_url_js}
async function saveKey() {{
  const el = document.getElementById("apiKeyInput");
  if (!el) return;
  const val = el.value.trim();
  if (!val) return;
  const resp = await fetch("/api/set_key", {{
    method: "POST",
    headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify({{api_key: val}})
  }});
  const data = await resp.json();
  el.value = "";
  document.getElementById("keyMsg").textContent = data.message || "已保存";
  refresh();
}}

async function refresh() {{
  try {{
    const d = await fetchStatusData();
    if (!d) return;
    const st = d.state || {{}};
    document.getElementById("projTitle").textContent = st.project_title || "AI 量化选股与风控期末项目 · 实时进度看板";
    document.getElementById("overallBar").style.width = (st.overall_progress || 0) + "%";
    document.getElementById("pctTxt").textContent = (st.overall_progress || 0).toFixed(1) + "%";
    document.getElementById("bannerTxt").textContent = st.current_banner || "";
    document.getElementById("updatedAt").textContent = "最后更新: " + (st.updated_at || "");

    const badge = document.getElementById("overallBadge");
    const stTxt = document.getElementById("overallStatusTxt");
    const ost = st.overall_status || "running";
    if (ost === "completed") {{
      badge.className = "badge badge-done"; stTxt.textContent = "全部完成";
    }} else if (ost === "waiting_api_key") {{
      badge.className = "badge badge-wait"; stTxt.textContent = "前3步已完成 · 等填密钥跑AI辩论";
    }} else if (ost === "error") {{
      badge.className = "badge badge-err"; stTxt.textContent = "运行异常";
    }} else {{
      badge.className = "badge badge-run"; stTxt.textContent = "全自动运行中";
    }}

    const g = d.gpu || {{}};
    document.getElementById("gpuName").textContent = g.name || "NVIDIA RTX 4060 Ti";
    document.getElementById("gpuUtil").textContent = (g.util ?? "--") + " %";
    document.getElementById("gpuMem").textContent = (g.mem_used ?? "--") + " / " + (g.mem_total ?? "--") + " MB";
    document.getElementById("gpuTemp").textContent = (g.temp ?? "--") + " °C";

    const ks = document.getElementById("keyStatus");
    if (ks) {{
      if (d.has_api_key) {{
        ks.textContent = "✅ 已填好 (" + d.masked_key + ")";
        ks.style.color = "#34d399";
      }} else {{
        ks.textContent = "⚠️ 待填写";
        ks.style.color = "#fbbf24";
      }}
    }}

    const sg = document.getElementById("stagesGrid");
    sg.innerHTML = (st.stages || []).map(s => {{
      const cls = s.status === "in_progress" ? "st-card active" : (s.status === "done" ? "st-card done" : "st-card");
      const icon = s.status === "done" ? "✅ " : (s.status === "in_progress" ? "⏳ " : (s.status === "waiting" ? "🔑 " : "⬜ "));
      return `<div class="${{cls}}">
        <div class="st-head"><span class="st-title">${{icon}}${{s.title}}</span><span class="st-owner">${{s.owner}}</span></div>
        <div class="st-detail">${{s.detail || ""}}</div>
        <div class="st-mini-track"><div class="st-mini-bar" style="width:${{s.progress || 0}}%"></div></div>
      </div>`;
    }}).join("");

    const metrics = st.metrics || {{}};
    const mKeys = Object.keys(metrics);
    if (mKeys.length > 0) {{
      document.getElementById("metricsCard").style.display = "block";
      document.getElementById("metricsStrip").innerHTML = mKeys.map(k =>
        `<div class="stat-box"><div class="stat-lbl">${{k}}</div><div class="stat-val" style="font-size:15.5px;">${{metrics[k]}}</div></div>`
      ).join("");
    }}

    const dels = st.deliverables || [];
    if (dels.length > 0) {{
      document.getElementById("deliverablesBox").innerHTML = "<b>已产出文件：</b> " + dels.map(x => `<code>${{x}}</code>`).join(" · ");
    }}

    const debs = st.recent_debates || [];
    if (debs.length > 0) {{
      document.getElementById("debatesBox").innerHTML = debs.map(x => `
        <div class="debate-item">
          <div style="display:flex;justify-content:space-between;font-weight:700;color:#60a5fa;">
            <span>${{x.asset}} @ ${{x.date}} (${{x.tier}})</span>
            <span>裁决: ${{x.stance}} | 置信度: ${{x.conviction}}</span>
          </div>
          ${{x.bull ? `<div style="margin-top:4px;color:#86efac;"><b>多头观点：</b>${{x.bull}}</div>` : ""}}
          ${{x.bear ? `<div style="margin-top:3px;color:#fca5a5;"><b>空头反驳：</b>${{x.bear}}</div>` : ""}}
          <div style="margin-top:3px;color:#e2e8f0;"><b>风控裁判：</b>${{x.judge}}</div>
        </div>
      `).join("");
    }}

    const lb = document.getElementById("logBox");
    const atBottom = (lb.scrollHeight - lb.scrollTop - lb.clientHeight) < 40;
    lb.textContent = d.logs || "暂无日志";
    if (atBottom) lb.scrollTop = lb.scrollHeight;

    const figs = d.figures || [];
    if (figs.length > 0) {{
      document.getElementById("figsCard").style.display = "block";
      const sig = figs.map(f => f.name + "_" + f.mtime).join("|");
      if (sig !== knownFigs) {{
        knownFigs = sig;
        document.getElementById("figsGrid").innerHTML = figs.map(f => `
          <div class="fig-box">
            <img src="{fig_prefix}${{f.name}}?t=${{f.mtime}}" alt="${{f.name}}" />
            <div class="fig-cap">${{f.caption}}</div>
          </div>
        `).join("");
      }}
    }}
  }} catch (e) {{}}
}}
setInterval(refresh, {refresh_ms});
refresh();
</script>
</body>
</html>
"""


PUBLIC_TUNNEL_MODE = os.environ.get("DASHBOARD_PUBLIC_MODE", "0") == "1"
HTML_PAGE = build_dashboard_html(public_mode=PUBLIC_TUNNEL_MODE, live_tunnel=PUBLIC_TUNNEL_MODE)


def _scrub_public_logs(lines: list[str]) -> str:
    import re
    out = []
    for ln in lines:
        if "AIza" in ln or "GEMINI_API_KEY" in ln or "GOOGLE_API_KEY" in ln:
            continue
        s = re.sub(r"[A-Za-z]:\\Users\\[^\\\s]+\\[^\s'\"]+", "<project_dir>", ln)
        s = re.sub(r"C:\\ProgramData\\[^\s'\"]+", "python", s)
        out.append(s)
    return "\n".join(out)


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, obj: dict, status: int = 200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/status":
            if PUBLIC_TUNNEL_MODE:
                has_key, masked = False, ""
            else:
                key = load_local_api_key()
                has_key = bool(key)
                masked = (key[:6] + "..." + key[-4:]) if (key and len(key) > 12) else ("已设置" if key else "")
            logs = ""
            if LIVE_LOG_FILE.exists():
                try:
                    lines = LIVE_LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()[-75:]
                    logs = _scrub_public_logs(lines) if PUBLIC_TUNNEL_MODE else "\n".join(lines)
                except Exception:
                    logs = ""
            figs = []
            if FIG_DIR.exists():
                for p in sorted(FIG_DIR.glob("fig*.png")):
                    figs.append({
                        "name": p.name,
                        "mtime": int(p.stat().st_mtime),
                        "caption": FIG_CAPTIONS.get(p.name, p.name),
                    })
            st = read_state()
            if PUBLIC_TUNNEL_MODE and isinstance(st.get("current_banner"), str):
                import re
                st["current_banner"] = re.sub(r"[A-Za-z]:\\[^\s]+", "<脚本>", st["current_banner"])
            self._send_json({
                "state": st,
                "gpu": GPU_CACHE,
                "has_api_key": has_key,
                "masked_key": masked,
                "logs": logs,
                "figures": figs,
            })
            return

        if path.startswith("/outputs/"):
            rel = path[len("/outputs/"):]
            target = (OUTPUT_DIR / rel).resolve()
            if OUTPUT_DIR.resolve() in target.parents and target.is_file():
                ctype, _ = mimetypes.guess_type(str(target))
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(404)
            return

        self.send_error(404)

    def do_POST(self):
        if PUBLIC_TUNNEL_MODE:
            self._send_json({"ok": False, "message": "公网只读模式禁止写入操作"}, 403)
            return
        path = self.path.split("?", 1)[0]
        if path == "/api/set_key":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            api_key = str(body.get("api_key", "")).strip()
            if not api_key:
                self._send_json({"ok": False, "message": "密钥不能为空"}, 400)
                return
            if api_key.startswith("gen-lang-client") or len(api_key) < 30:
                self._send_json({
                    "ok": False,
                    "message": "⚠️ 您粘贴的是项目 ID (gen-lang-client-...)，请点击 AI Studio 密钥列表的复制图标，复制以 AIzaSy 开头的 39 位 API Key！"
                }, 400)
                return
            ENV_LOCAL_FILE.write_text(f"GEMINI_API_KEY={api_key}\n", encoding="utf-8")
            self._send_json({"ok": True, "message": "密钥已保存至本机 .env.local，第 4 步将自动接续运行！"})
            return
        self.send_error(404)


def main():
    port = int(os.environ.get("DASHBOARD_PORT", "8765"))
    t = threading.Thread(target=_poll_gpu_forever, daemon=True)
    t.start()
    srv = ThreadedHTTPServer(("127.0.0.1", port), DashboardHandler)
    print(f"Live Dashboard running at http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
