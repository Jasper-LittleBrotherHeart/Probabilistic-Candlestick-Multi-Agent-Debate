# -*- coding: utf-8 -*-
"""
将本机只读实时看板 (http://127.0.0.1:8766) 通过官方 Cloudflare Quick Tunnel 映射到公网 HTTPS 地址。
无需路由器端口映射，无需公网固定 IP，组员直接打开生成的 https://xxx.trycloudflare.com 即可每 1.5 秒实时同步观看进度。
"""
import os
import re
import sys
import time
import subprocess
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / ".cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CF_BIN = CACHE_DIR / "cloudflared.exe"
URL_FILE = OUTPUT_DIR / "public_live_url.txt"


def ensure_cloudflared():
    if CF_BIN.exists() and CF_BIN.stat().st_size > 20_000_000:
        print(f"[Tunnel] 已有本地 cloudflared.exe ({CF_BIN.stat().st_size/1048576:.1f} MB)", flush=True)
        return
    raw_url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    candidates = [
        ("direct-gh-proxy", "https://gh-proxy.com/" + raw_url, {}),
        ("direct-ghfast", "https://ghfast.top/" + raw_url, {}),
        ("direct-ghproxy-net", "https://ghproxy.net/" + raw_url, {}),
        ("proxy-github", raw_url, {"http": "http://127.0.0.1:7897", "https": "http://127.0.0.1:7897"}),
    ]
    for name, url, proxies in candidates:
        try:
            t0 = time.time()
            op = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            tmp = CF_BIN.with_suffix(".dl")
            tot = 0
            with op.open(req, timeout=20) as r, open(tmp, "wb") as f:
                while True:
                    buf = r.read(524288)
                    if not buf:
                        break
                    f.write(buf)
                    tot += len(buf)
            if tot > 20_000_000:
                os.replace(tmp, CF_BIN)
                print(f"[Tunnel] 通过 {name} 下载 cloudflared 成功 ({tot/1048576:.1f} MB, {time.time()-t0:.1f}s)", flush=True)
                return
        except Exception as e:
            print(f"[Tunnel] 镜像 {name} 跳过: {e}", flush=True)
    raise RuntimeError("无法下载 cloudflared.exe")


def main():
    ensure_cloudflared()
    # 直连 Cloudflare Edge 隧道，指定 http2 协议在校园网/家用宽带更稳定
    cmd = [
        str(CF_BIN), "tunnel",
        "--url", "http://127.0.0.1:8766",
        "--protocol", "http2",
        "--no-autoupdate",
    ]
    env = os.environ.copy()
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)
    env.pop("http_proxy", None)
    env.pop("https_proxy", None)

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env, bufsize=1,
    )
    assert proc.stdout is not None
    found = False
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
        if not found:
            m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
            if m:
                pub_url = m.group(0)
                URL_FILE.write_text(pub_url + "\n", encoding="utf-8")
                print(f"LIVE_PUBLIC_TUNNEL_URL={pub_url}", flush=True)
                found = True
    proc.wait()


if __name__ == "__main__":
    main()
