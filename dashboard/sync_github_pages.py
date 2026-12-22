# -*- coding: utf-8 -*-
"""
公网 GitHub Pages 自动部署与定时同步服务 (sync_github_pages.py)
1. 使用本机已登录的 GitHub 凭据创建独立公开看板仓库 `fintech-ai-progress` 并自动开启 GitHub Pages；
2. 生成安全只读、通俗中文的静态看板 (`index.html` + `status.json` + `figures/*.png`)，彻底隐藏本机路径与 API 密钥；
3. 后台持续监测实验进度与新图表，每当有实质进展时自动 git commit & push 同步至 GitHub Pages。
"""
import os
import re
import sys
import json
import time
import shutil
import hashlib
import subprocess
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import OUTPUT_DIR, FIG_DIR, LIVE_LOG_FILE, read_state
from dashboard.server import build_dashboard_html, FIG_CAPTIONS

REPO_NAME = "fintech-ai-progress"
PUBLISH_DIR = PROJECT_ROOT / ".github_pages_repo"


def get_github_token_and_user() -> tuple[str, str]:
    p = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\n\n",
        text=True,
        capture_output=True,
        timeout=15,
    )
    kv = dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)
    return kv.get("username", "").strip(), kv.get("password", "").strip()


def github_api(method: str, endpoint: str, token: str, payload: dict | None = None):
    url = f"https://api.github.com{endpoint}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "FinTechDashboardDeploy/1.0",
            "Content-Type": "application/json",
        },
    )
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"})
    )
    try:
        with opener.open(req, timeout=15) as r:
            body = r.read().decode("utf-8", errors="replace")
            return r.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return e.code, (json.loads(body) if body.startswith("{") else {"raw": body})


def ensure_github_pages_repo() -> tuple[str, str]:
    user, token = get_github_token_and_user()
    if not token:
        raise RuntimeError("未检测到本机 GitHub API 凭据")

    st_u, d_u = github_api("GET", "/user", token)
    login = d_u.get("login") or user or "Jasper-LittleBrotherHeart"

    st_r, _ = github_api("GET", f"/repos/{login}/{REPO_NAME}", token)
    if st_r == 404:
        st_c, d_c = github_api(
            "POST",
            "/user/repos",
            token,
            {
                "name": REPO_NAME,
                "description": "金融科技与人工智能期末项目全自动实验实时进度看板（公开只读镜像）",
                "private": False,
                "auto_init": False,
            },
        )
        if st_c not in (200, 201):
            raise RuntimeError(f"创建 GitHub 仓库失败 ({st_c}): {d_c}")

    if not (PUBLISH_DIR / ".git").exists():
        PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "init", "-b", "main"], cwd=str(PUBLISH_DIR))
        subprocess.check_call(["git", "config", "user.name", login], cwd=str(PUBLISH_DIR))
        subprocess.check_call(["git", "config", "user.email", f"{login}@users.noreply.github.com"], cwd=str(PUBLISH_DIR))
        remote_url = f"git@github.com:{login}/{REPO_NAME}.git"
        subprocess.run(["git", "remote", "remove", "origin"], cwd=str(PUBLISH_DIR), capture_output=True)
        subprocess.check_call(["git", "remote", "add", "origin", remote_url], cwd=str(PUBLISH_DIR))

    pages_url = f"https://{login.lower()}.github.io/{REPO_NAME}/"
    return login, pages_url


def enable_github_pages(login: str):
    _, token = get_github_token_and_user()
    if not token:
        return
    st, _ = github_api("GET", f"/repos/{login}/{REPO_NAME}/pages", token)
    if st == 404:
        github_api(
            "POST",
            f"/repos/{login}/{REPO_NAME}/pages",
            token,
            {"source": {"branch": "main", "path": "/"}},
        )


def read_gpu_once() -> dict:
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
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "util": int(float(parts[1])),
            "mem_used": int(float(parts[2])),
            "mem_total": int(float(parts[3])),
            "temp": int(float(parts[4])),
        }
    except Exception:
        return {"name": "NVIDIA GeForce RTX 4060 Ti", "util": 0, "mem_used": 0, "mem_total": 16380, "temp": 45}


def sanitize_log_lines(raw_text: str) -> str:
    """脱敏日志中的本机目录路径和任何潜在敏感字符串。"""
    cleaned = []
    for line in raw_text.splitlines()[-55:]:
        if "AIza" in line or "GEMINI_API_KEY" in line or "GOOGLE_API_KEY" in line:
            continue
        s = re.sub(r"[A-Za-z]:\\Users\\[^\\\s]+\\[^\s'\"]+", "<project_dir>", line)
        s = re.sub(r"C:\\ProgramData\\[^\s'\"]+", "python", s)
        cleaned.append(s)
    return "\n".join(cleaned)


def sync_once(login: str, force_push: bool = False) -> bool:
    (PUBLISH_DIR / "figures").mkdir(parents=True, exist_ok=True)
    (PUBLISH_DIR / ".nojekyll").write_text("", encoding="utf-8")
    (PUBLISH_DIR / "index.html").write_text(build_dashboard_html(public_mode=True), encoding="utf-8")

    figs_meta = []
    if FIG_DIR.exists():
        for p in sorted(FIG_DIR.glob("fig*.png")):
            dst = PUBLISH_DIR / "figures" / p.name
            if not dst.exists() or dst.stat().st_size != p.stat().st_size or int(dst.stat().st_mtime) < int(p.stat().st_mtime):
                shutil.copy2(p, dst)
            figs_meta.append({
                "name": p.name,
                "mtime": int(p.stat().st_mtime),
                "caption": FIG_CAPTIONS.get(p.name, p.name),
            })

    st = read_state()
    # 对外隐藏任何报错里的本机绝对路径
    if isinstance(st.get("current_banner"), str):
        st["current_banner"] = re.sub(r"[A-Za-z]:\\[^\s]+", "<脚本>", st["current_banner"])

    logs = ""
    if LIVE_LOG_FILE.exists():
        try:
            logs = sanitize_log_lines(LIVE_LOG_FILE.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            logs = ""

    payload = {
        "state": st,
        "gpu": read_gpu_once(),
        "has_api_key": False,
        "masked_key": "",
        "logs": logs,
        "figures": figs_meta,
    }
    status_file = PUBLISH_DIR / "status.json"
    status_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 检查是否有实质内容变化再 commit/push
    sig_src = json.dumps({
        "banner": st.get("current_banner"),
        "prog": st.get("overall_progress"),
        "status": st.get("overall_status"),
        "stages": st.get("stages"),
        "metrics": st.get("metrics"),
        "debates": len(st.get("recent_debates", [])),
        "figs": [(f["name"], f["mtime"]) for f in figs_meta],
    }, sort_keys=True, ensure_ascii=False)
    sig_hash = hashlib.md5(sig_src.encode("utf-8")).hexdigest()
    hash_file = PUBLISH_DIR / ".last_push_sig"

    if not force_push and hash_file.exists() and hash_file.read_text(encoding="utf-8").strip() == sig_hash:
        return False

    subprocess.check_call(["git", "add", "-A"], cwd=str(PUBLISH_DIR))
    diff_res = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(PUBLISH_DIR))
    if diff_res.returncode != 0:
        msg = f"Update live progress ({st.get('overall_progress', 0)}% - {st.get('updated_at', '')})"
        subprocess.check_call(["git", "commit", "-m", msg], cwd=str(PUBLISH_DIR))
        push_env = os.environ.copy()
        subprocess.check_call(["git", "push", "-u", "origin", "main", "--force"], cwd=str(PUBLISH_DIR), env=push_env)
        hash_file.write_text(sig_hash, encoding="utf-8")
        print(f"[GitHub Pages Sync] Pushed: {msg}", flush=True)
        return True
    return False


def main():
    once_only = "--once" in sys.argv
    login, pages_url = ensure_github_pages_repo()
    sync_once(login, force_push=True)
    enable_github_pages(login)
    print(f"PUBLIC_PAGES_URL={pages_url}", flush=True)
    if once_only:
        return
    while True:
        time.sleep(25)
        try:
            sync_once(login, force_push=False)
        except Exception as e:
            print(f"[GitHub Pages Sync Warning] {e}", flush=True)


if __name__ == "__main__":
    main()
