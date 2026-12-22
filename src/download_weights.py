# -*- coding: utf-8 -*-
"""
模型权重自动下载与 SHA-256 校验模块 (src/download_weights.py)
《金融科技与人工智能》期末项目 · 第 23 组（宋昱君、邓淞译、张云帆、吴浩宇、章毓）

远程托管地址：
  GitHub Release: https://github.com/Jasper-LittleBrotherHeart/fintech-ai-progress/releases/tag/v1.0.0-weights
  预训练底座备用源: https://hf-mirror.com / https://huggingface.co (NeoQuasar/Kronos-*)

命令行用法：
  python download_weights.py                 # 默认下载本组训练的全部 4 套防泄露微调权重 (~540 MB)
  python download_weights.py --quickstart    # 仅下载 quickstart.py 实时推理所需的 2 套轻量核心权重 (~99 MB)
  python download_weights.py --all           # 下载全部 4 套微调权重 + 5 套官方预训练底座权重
  python download_weights.py --with-sec-cache # 额外下载 50 只美股原始 SEC EDGAR XBRL JSON 离线缓存
  python download_weights.py --list          # 查看本地权重就绪状态与远程清单
"""
import os
import sys
import json
import time
import shutil
import hashlib
import zipfile
import argparse
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common import CKPT_DIR, configure_local_network, fetch_hf_mirror_repo

MANIFEST_PATH = CKPT_DIR / "weights_manifest.json"
DEFAULT_RELEASE_TAG = "v1.0.0-weights"
DEFAULT_REPO = "Jasper-LittleBrotherHeart/fintech-ai-progress"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"未找到权重清单文件: {MANIFEST_PATH}\n"
            f"请确认提交包内包含 checkpoints/weights_manifest.json。"
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def is_asset_ready(entry: dict, verify_hash: bool = False) -> bool:
    v_path = PROJECT_ROOT / entry["verify_file"]
    if not v_path.exists():
        return False
    expected_sz = int(entry.get("verify_file_size", 0))
    if expected_sz > 0 and v_path.stat().st_size != expected_sz:
        return False
    if verify_hash and entry.get("verify_file_sha256"):
        return _sha256_file(v_path) == entry["verify_file_sha256"]
    return True


def _candidate_urls(raw_url: str) -> list[tuple[str, bool]]:
    """
    返回 (候选下载URL, 是否直连免系统代理) 列表：
    1. 优先通过已配置的网络（本机代理或直连）访问官方 GitHub Release；
    2. 若校园网/国内无代理直连 GitHub 较慢或超时，自动回退至常用 GitHub Release 加速镜像。
    """
    return [
        (raw_url, False),
        (f"https://gh-proxy.com/{raw_url}", True),
        (f"https://ghfast.top/{raw_url}", True),
    ]


def _download_zip_with_fallback(entry: dict, dest_zip: Path):
    import requests

    raw_url = entry["download_url"]
    expected_bytes = int(entry.get("zip_size_bytes", 0))
    expected_sha = entry.get("zip_sha256", "")
    ua = {"User-Agent": "Mozilla/5.0 (Group23-FinTech-AI-WeightDownloader/1.0)"}

    last_err = None
    for url, bypass_proxy in _candidate_urls(raw_url):
        sess = requests.Session()
        if bypass_proxy:
            sess.trust_env = False
        try:
            src_tag = "GitHub Release 官方源" if not bypass_proxy else f"加速镜像 ({url.split('/')[2]})"
            print(f"  -> 正在连接 [{src_tag}]: {entry['zip_name']} ...", flush=True)
            with sess.get(url, headers=ua, stream=True, timeout=(12, 60), allow_redirects=True) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length", 0) or expected_bytes)
                done = 0
                t0 = time.time()
                last_print = 0.0
                tmp_part = dest_zip.with_suffix(".zip.part")
                with open(tmp_part, "wb") as fp:
                    for chunk in resp.iter_content(chunk_size=524288):
                        if not chunk:
                            continue
                        fp.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last_print >= 0.5 or (total > 0 and done >= total):
                            spd = (done / 1048576.0) / max(now - t0, 0.05)
                            pct = (done * 100.0 / total) if total > 0 else 0.0
                            tot_mb = total / 1048576.0 if total > 0 else 0.0
                            print(
                                f"\r     下载进度: [{pct:5.1f}%] {done/1048576:6.1f} / {tot_mb:6.1f} MB ({spd:5.1f} MB/s)",
                                end="", flush=True,
                            )
                            last_print = now
                print("", flush=True)

            if expected_bytes > 0 and tmp_part.stat().st_size != expected_bytes:
                raise RuntimeError(f"文件大小不匹配: 实际 {tmp_part.stat().st_size} != 预期 {expected_bytes}")
            if expected_sha:
                got_sha = _sha256_file(tmp_part)
                if got_sha != expected_sha:
                    raise RuntimeError(f"SHA-256 校验未通过: {got_sha[:12]} != {expected_sha[:12]}")
            os.replace(tmp_part, dest_zip)
            return
        except Exception as e:
            last_err = e
            print(f"\n  [提示] 当前源下载未完成 ({e})，自动尝试下一可用源...", flush=True)
        finally:
            sess.close()

    # 若属于官方预训练底座且配备了 HuggingFace repo_id，则自动启用 hf-mirror 兜底
    if entry.get("hf_repo_id"):
        print(f"  -> 启用 HuggingFace 国内镜像源拉取预训练底座: {entry['hf_repo_id']} ...", flush=True)
        fetch_hf_mirror_repo(entry["hf_repo_id"])
        return

    raise RuntimeError(
        f"下载权重 [{entry['key']}] 失败: {last_err}\n"
        f"您也可以用浏览器直接打开以下链接手动下载并解压至 `{entry['extract_rel_dir']}`：\n"
        f"  {raw_url}"
    )


def download_and_extract_asset(entry: dict, verify_hash: bool = False):
    if is_asset_ready(entry, verify_hash=verify_hash):
        sz_mb = (PROJECT_ROOT / entry["verify_file"]).stat().st_size / 1048576.0
        print(f"  [已就绪] {entry['key']:<34s} ({sz_mb:6.1f} MB) -> {entry['extract_rel_dir']}")
        return

    target_dir = PROJECT_ROOT / entry["extract_rel_dir"]
    target_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="g23_weights_") as tmp_d:
        zip_dest = Path(tmp_d) / entry["zip_name"]
        _download_zip_with_fallback(entry, zip_dest)
        if zip_dest.exists():
            print(f"     正在校验并解压至 {entry['extract_rel_dir']} ...", flush=True)
            with zipfile.ZipFile(zip_dest, "r") as zf:
                zf.extractall(target_dir)

    if not is_asset_ready(entry, verify_hash=True):
        raise RuntimeError(f"解压后文件校验失败: {entry['verify_file']}")
    print(f"  [下载完成] {entry['key']} 已通过 SHA-256 完整性验证！", flush=True)


def ensure_weights(
    keys: list[str] | None = None,
    mode: str = "finetuned",
    include_sec_cache: bool = False,
    verify_hash: bool = False,
):
    """
    供各业务代码模块 (quickstart.py / stage2 / stage3 / stage4b) 直接调用的自动权重准备接口：
    若本地缺失对应权重，会自动从本组 GitHub Release 拉取并解压校验。
    """
    configure_local_network()
    manifest = load_manifest()
    by_key = {a["key"]: a for a in manifest["assets"]}

    if keys is not None:
        selected = [by_key[k] for k in keys if k in by_key]
    elif mode == "quickstart":
        selected = [a for a in manifest["assets"] if a.get("essential_for_quickstart")]
    elif mode == "all":
        selected = [a for a in manifest["assets"] if a["group"] in ("finetuned", "pretrained")]
    else:
        selected = [a for a in manifest["assets"] if a["group"] == "finetuned"]

    if include_sec_cache and "sec_edgar_cache" in by_key:
        selected.append(by_key["sec_edgar_cache"])

    missing = [a for a in selected if not is_asset_ready(a, verify_hash=verify_hash)]
    if not missing:
        return

    tot_dl_mb = sum(int(a.get("zip_size_bytes", 0)) for a in missing) / 1048576.0
    print(
        f"\n[自动权重拉取] 检测到本地尚缺 {len(missing)} 项模型权重 (压缩包合计 {tot_dl_mb:.1f} MB)，"
        f"正在从 GitHub Release 自动下载...\n"
        f"  托管主页: {manifest.get('release_page_url')}",
        flush=True,
    )
    for item in missing:
        download_and_extract_asset(item, verify_hash=verify_hash)


def print_weights_status():
    manifest = load_manifest()
    print(f"远程权重托管仓库: {manifest.get('release_page_url')}\n")
    print(f"{'权重标识 (Key)':<35s} {'类别':<12s} {'压缩包':>9s} {'本地状态':<10s} {'说明'}")
    print("-" * 105)
    for a in manifest["assets"]:
        ready = is_asset_ready(a, verify_hash=False)
        st = "已就绪" if ready else "未下载"
        z_mb = int(a.get("zip_size_bytes", 0)) / 1048576.0
        print(f"{a['key']:<35s} {a['group']:<12s} {z_mb:6.1f} MB   {st:<8s} {a['desc']}")


def main():
    parser = argparse.ArgumentParser(description="Group 23 FinTech & AI Model Weights Downloader")
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--quickstart", action="store_true", help="仅下载 quickstart.py 所需的 2 套轻量核心微调权重 (~99 MB)")
    grp.add_argument("--finetuned", action="store_true", help="下载本组训练的全部 4 套防泄露微调权重 (默认)")
    grp.add_argument("--all", action="store_true", help="下载全部 4 套微调权重 + 5 套官方预训练底座权重")
    grp.add_argument("--list", action="store_true", help="查看本地权重状态与远程下载清单")
    parser.add_argument("--with-sec-cache", action="store_true", help="额外下载 50 股 SEC EDGAR 原始 JSON 离线缓存")
    parser.add_argument("--verify-sha256", action="store_true", help="对本地已存在权重强制重算 SHA-256 哈希校验")
    args = parser.parse_args()

    if args.list:
        print_weights_status()
        return

    configure_local_network()
    manifest = load_manifest()
    mode = "quickstart" if args.quickstart else ("all" if args.all else "finetuned")

    if mode == "quickstart":
        targets = [a for a in manifest["assets"] if a.get("essential_for_quickstart")]
    elif mode == "all":
        targets = [a for a in manifest["assets"] if a["group"] in ("finetuned", "pretrained")]
    else:
        targets = [a for a in manifest["assets"] if a["group"] == "finetuned"]

    if args.with_sec_cache:
        targets.extend([a for a in manifest["assets"] if a["key"] == "sec_edgar_cache"])

    print("=" * 78)
    print("  《金融科技与人工智能》第 23 组 — 模型权重自动下载与完整性校验工具")
    print(f"  远程地址: {manifest.get('release_page_url')}")
    print("=" * 78)
    for item in targets:
        download_and_extract_asset(item, verify_hash=args.verify_sha256)
    print("\n全部所选模型权重均已准备就绪！现在可直接运行 `python quickstart.py` 或 `python run_all.py`。")


if __name__ == "__main__":
    main()
