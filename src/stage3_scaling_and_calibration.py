# -*- coding: utf-8 -*-
"""
阶段 3（成员 3 模块）：Kronos 参数规模对比实验 (4.1M / 24.7M / 102.3M) 与 32 路径胜率概率校准度检验。
在相同的 2026.04-2026.11 样本外盲测集上对比不同参数规模与微调前后的预测表现，并检验蒙特卡洛上涨胜率与真实上涨频率的校准误差 (ECE)。
"""
import sys
import json
import time
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import (
    VENDOR_KRONOS_DIR, DATA_RAW_DIR, DATA_ANON_DIR, CKPT_DIR, OUTPUT_DIR, FIG_DIR,
    configure_local_network, fetch_hf_mirror_repo, setup_logger, update_state, configure_chinese_matplotlib,
)
from src.stage2_kronos_finetune_mc32 import (
    STAGE2_CFG, patch_kronos_causal_cross_attention, build_causal_windows, fast_mc_sample_paths,
)

if str(VENDOR_KRONOS_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS_DIR))


def compute_ece_and_reliability(probs, labels, n_bins: int = 8):
    import numpy as np
    import pandas as pd

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_tot = len(probs)
    rows = []
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_p = float(np.mean(probs[mask]))
            emp_f = float(np.mean(labels[mask]))
            ece += (cnt / n_tot) * abs(emp_f - avg_p)
            rows.append({
                "bin_mid": round(0.5 * (lo + hi), 3),
                "avg_pred_prob": round(avg_p, 4),
                "empirical_win_freq": round(emp_f, 4),
                "count": cnt,
            })
    return round(float(ece), 4), pd.DataFrame(rows)


def benchmark_variant(name: str, model_obj, tok_obj, max_ctx: int, test_split: dict, device: str, use_amp: bool, amp_dtype, mc_n: int = 16):
    import numpy as np
    import pandas as pd
    import torch

    model_obj.eval()
    tok_obj.eval()
    n_params_m = sum(p.numel() for p in model_obj.parameters()) / 1e6

    unique_dts = sorted({m["decision_date"] for m in test_split["meta"]})
    rebal_set = set(unique_dts[::5])
    sel_idx = [i for i, m in enumerate(test_split["meta"]) if m["decision_date"] in rebal_set]

    sub_split = {
        "x_norm": test_split["x_norm"][sel_idx],
        "stamp": test_split["stamp"][sel_idx],
        "x_mean": test_split["x_mean"][sel_idx],
        "x_std": test_split["x_std"][sel_idx],
        "meta": [test_split["meta"][i] for i in sel_idx],
    }

    cfg_eval = dict(STAGE2_CFG)
    cfg_eval["max_context"] = max_ctx
    cfg_eval["mc_window_batch"] = 16

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    paths_price = fast_mc_sample_paths(
        tok_obj, model_obj, sub_split, cfg_eval, mc_samples=mc_n,
        device=device, use_amp=use_amp, amp_dtype=amp_dtype,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms_per_asset = ((time.perf_counter() - t0) * 1000.0) / max(len(sel_idx), 1)

    mu_list, pwin_list, cov90_list, real_list, dt_list = [], [], [], [], []
    for j, m in enumerate(sub_split["meta"]):
        spot = max(float(m["spot_close"]), 1e-8)
        r_real = float(m["realized_ret_5d"])
        rets = (paths_price[j, :, -1, 3] - spot) / spot
        q05, q95 = np.percentile(rets, [5.0, 95.0])
        mu_list.append(float(np.mean(rets)))
        pwin_list.append(float(np.mean(rets > 0.0)))
        cov90_list.append(float(q05 <= r_real <= q95))
        real_list.append(r_real)
        dt_list.append(m["decision_date"])

    df_tmp = pd.DataFrame({"date": dt_list, "mu": mu_list, "p_win": pwin_list, "real": real_list, "cov90": cov90_list})
    rank_ics = [g["mu"].corr(g["real"], method="spearman") for _, g in df_tmp.groupby("date")]
    rank_ics = [x for x in rank_ics if pd.notna(x)]
    brier = float(np.mean((df_tmp["p_win"] - (df_tmp["real"] > 0).astype(float)) ** 2))

    return {
        "模型版本": name,
        "参数量(M)": round(n_params_m, 1),
        "单标的采样耗时(ms)": round(ms_per_asset, 2),
        "样本外RankIC": round(float(np.mean(rank_ics)), 4),
        "方向命中率": round(float(np.mean((df_tmp["mu"] > 0) == (df_tmp["real"] > 0))), 4),
        "90%区间覆盖率": round(float(df_tmp["cov90"].mean()), 4),
        "Brier概率误差": round(brier, 4),
    }


def run_stage3():
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import TensorDataset, DataLoader

    configure_local_network()
    logger = setup_logger("Stage3")
    patch_kronos_causal_cross_attention()
    from model import Kronos, KronosTokenizer

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    update_state(
        stage_id="stage3", stage_status="in_progress", stage_progress=5,
        stage_detail="准备多规模模型评测窗口与 102.3M Kronos-base 微调...",
        current_banner="阶段 3/5：正在对比 Kronos-mini (4.1M) / small (24.7M) / base (102.3M) 并检验概率校准度...",
    )

    df_raw = pd.read_parquet(DATA_RAW_DIR / "us_tech20_ohlcv_raw.parquet")
    df_raw["timestamps"] = pd.to_datetime(df_raw["timestamps"]).dt.tz_localize(None)
    ticker_to_anon = json.loads((DATA_ANON_DIR / "anon_mapping_secret.json").read_text(encoding="utf-8"))["ticker_to_anon"]
    splits = build_causal_windows(df_raw, ticker_to_anon, STAGE2_CFG)

    ckpt_tok_ft = CKPT_DIR / "kronos_tokenizer_ft"
    ckpt_small_ft = CKPT_DIR / "kronos_small_ft"
    ckpt_base_ft = CKPT_DIR / "kronos_base_ft"
    if (CKPT_DIR / "weights_manifest.json").exists():
        from src.download_weights import ensure_weights
        ensure_weights(mode="all")
    ckpt_base_ft.mkdir(parents=True, exist_ok=True)

    local_tok_base = fetch_hf_mirror_repo("NeoQuasar/Kronos-Tokenizer-base", stage_id="stage3", base_pct=6)
    local_tok_2k = fetch_hf_mirror_repo("NeoQuasar/Kronos-Tokenizer-2k", stage_id="stage3", base_pct=8)
    local_mod_mini = fetch_hf_mirror_repo("NeoQuasar/Kronos-mini", stage_id="stage3", base_pct=9)
    local_mod_small = fetch_hf_mirror_repo("NeoQuasar/Kronos-small", stage_id="stage3", base_pct=10)
    local_mod_base = fetch_hf_mirror_repo("NeoQuasar/Kronos-base", stage_id="stage3", base_pct=11)

    tok_orig_base = KronosTokenizer.from_pretrained(local_tok_base).to(device).eval()
    tok_ft_base = KronosTokenizer.from_pretrained(
        str(ckpt_tok_ft) if (ckpt_tok_ft / "config.json").exists() else local_tok_base
    ).to(device).eval()

    # 在 RTX 4060 Ti 16GB 上对 102.3M Kronos-base 执行 4 轮防泄露微调，补齐完整规模对比
    update_state("stage3", "in_progress", 12, "正在对 102.3M Kronos-base 执行 4 轮防泄露微调...")
    model_base_ft = Kronos.from_pretrained(local_mod_base).to(device)
    ds_tr = TensorDataset(torch.from_numpy(splits["train"]["x_norm"]), torch.from_numpy(splits["train"]["stamp"]))
    ds_va = TensorDataset(torch.from_numpy(splits["val"]["x_norm"]), torch.from_numpy(splits["val"]["stamp"]))
    ld_tr = DataLoader(ds_tr, batch_size=16, shuffle=True)
    ld_va = DataLoader(ds_va, batch_size=16, shuffle=False)
    pred_len = STAGE2_CFG["pred_len"]

    def eval_base_hloss(m):
        m.eval()
        ls = []
        with torch.no_grad():
            for bx, bs in ld_va:
                bx, bs = bx.to(device, dtype=torch.float32), bs.to(device, dtype=torch.float32)
                s1, s2 = tok_ft_base.encode(bx, half=True)
                tout0, tout1 = s1[:, 1:].contiguous(), s2[:, 1:].contiguous()
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    lg1, lg2 = m(s1[:, :-1].contiguous(), s2[:, :-1].contiguous(), bs[:, :-1, :].contiguous(),
                                 use_teacher_forcing=True, s1_targets=tout0)
                    hl, _, _ = m.head.compute_loss(
                        lg1[:, -pred_len:, :].contiguous(), lg2[:, -pred_len:, :].contiguous(),
                        tout0[:, -pred_len:].contiguous(), tout1[:, -pred_len:].contiguous(),
                    )
                ls.append(float(hl.item()))
        return float(np.mean(ls))

    best_b_vl = eval_base_hloss(model_base_ft)
    model_base_ft.save_pretrained(str(ckpt_base_ft))
    opt_b = torch.optim.AdamW(model_base_ft.parameters(), lr=2e-5, weight_decay=0.01)
    scaler_b = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    base_epochs = 4
    for ep in range(1, base_epochs + 1):
        model_base_ft.train()
        for bx, bs in ld_tr:
            bx, bs = bx.to(device, dtype=torch.float32), bs.to(device, dtype=torch.float32)
            opt_b.zero_grad(set_to_none=True)
            with torch.no_grad():
                s1, s2 = tok_ft_base.encode(bx, half=True)
            tout0, tout1 = s1[:, 1:].contiguous(), s2[:, 1:].contiguous()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                lg1, lg2 = model_base_ft(
                    s1[:, :-1].contiguous(), s2[:, :-1].contiguous(), bs[:, :-1, :].contiguous(),
                    use_teacher_forcing=True, s1_targets=tout0,
                )
                cl, _, _ = model_base_ft.head.compute_loss(
                    lg1[:, :-pred_len, :].contiguous(), lg2[:, :-pred_len, :].contiguous(),
                    tout0[:, :-pred_len].contiguous(), tout1[:, :-pred_len].contiguous(),
                )
                hl, _, _ = model_base_ft.head.compute_loss(
                    lg1[:, -pred_len:, :].contiguous(), lg2[:, -pred_len:, :].contiguous(),
                    tout0[:, -pred_len:].contiguous(), tout1[:, -pred_len:].contiguous(),
                )
                loss = 0.8 * hl + 0.2 * cl
            if scaler_b.is_enabled():
                scaler_b.scale(loss).backward()
                scaler_b.unscale_(opt_b)
                torch.nn.utils.clip_grad_norm_(model_base_ft.parameters(), 2.0)
                scaler_b.step(opt_b)
                scaler_b.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_base_ft.parameters(), 2.0)
                opt_b.step()
        vl = eval_base_hloss(model_base_ft)
        logger.info(f"[Kronos-base 102.3M 微调 Epoch {ep}/{base_epochs}] Val Horizon Loss={vl:.5f} (Best={best_b_vl:.5f})")
        if vl < best_b_vl:
            best_b_vl = vl
            model_base_ft.save_pretrained(str(ckpt_base_ft))
        update_state("stage3", "in_progress", 15 + ep * 11, f"Kronos-base (102.3M) 微调 Epoch {ep}/{base_epochs} (Val={vl:.4f})")

    del model_base_ft
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 依次评测 5 个规模/微调组合
    scaling_rows = []
    variants = [
        ("Kronos-mini (4.1M 未微调)", local_mod_mini, local_tok_2k, 2048),
        ("Kronos-small (24.7M 未微调)", local_mod_small, tok_orig_base, 512),
        ("Kronos-small-FT (24.7M 微调)", str(ckpt_small_ft), tok_ft_base, 512),
        ("Kronos-base (102.3M 未微调)", local_mod_base, tok_orig_base, 512),
        ("Kronos-base-FT (102.3M 微调)", str(ckpt_base_ft), tok_ft_base, 512),
    ]

    for idx, (vname, m_path, t_spec, m_ctx) in enumerate(variants):
        update_state("stage3", "in_progress", 62 + idx * 7, f"正在盲测对比模型 ({idx+1}/{len(variants)}): {vname}")
        tok_obj = KronosTokenizer.from_pretrained(t_spec).to(device).eval() if isinstance(t_spec, str) else t_spec
        mod_obj = Kronos.from_pretrained(m_path).to(device).eval()
        row = benchmark_variant(vname, mod_obj, tok_obj, m_ctx, splits["test"], device, use_amp, amp_dtype, mc_n=16)
        scaling_rows.append(row)
        logger.info(f"  [规模对比] {vname}: RankIC={row['样本外RankIC']:.4f}, 耗时={row['单标的采样耗时(ms)']:.1f}ms, Brier={row['Brier概率误差']:.4f}")
        del mod_obj
        if isinstance(t_spec, str):
            del tok_obj
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df_scaling = pd.DataFrame(scaling_rows)
    df_scaling.to_csv(OUTPUT_DIR / "kronos_scaling_comparison.csv", index=False, encoding="utf-8-sig")

    # 概率校准度检验 (ECE & 可靠性曲线)
    df_sig = pd.read_parquet(OUTPUT_DIR / "kronos_mc32_signals_full.parquet")
    df_sig_test = df_sig[df_sig["split"] == "test"].copy()
    ece_val, df_rel = compute_ece_and_reliability(
        df_sig_test["p_win_5d"].values,
        (df_sig_test["realized_ret_5d"].values > 0.0).astype(float),
        n_bins=8,
    )
    brier_32 = round(float(np.mean((df_sig_test["p_win_5d"].values - (df_sig_test["realized_ret_5d"].values > 0.0).astype(float)) ** 2)), 4)

    # 绘制图 4：参数规模效应 + 32路径胜率可靠性校准图
    plt = configure_chinese_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=300)
    short_lbls = ["mini\n4.1M\n(未微调)", "small\n24.7M\n(未微调)", "small-FT\n24.7M\n(微调)", "base\n102.3M\n(未微调)", "base-FT\n102.3M\n(微调)"]
    bar_cols = ["#94a3b8", "#f59e0b", "#16a34a", "#3b82f6", "#0d9488"]
    bars = ax1.bar(short_lbls, df_scaling["样本外RankIC"], color=bar_cols, width=0.52)
    ax1.axhline(0.0, color="#1e293b", linewidth=0.9)
    for b in bars:
        val = b.get_height()
        y_pos = val + 0.0025 if val >= 0 else val - 0.0075
        ax1.text(b.get_x() + b.get_width() / 2, y_pos, f"{val:.3f}", ha="center", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(min(-0.048, float(df_scaling["样本外RankIC"].min()) - 0.014), max(0.098, float(df_scaling["样本外RankIC"].max()) + 0.014))
    ax1.set_title("Kronos 不同参数规模与防泄露微调后的样本外 RankIC", fontsize=10.8, fontweight="bold")
    ax1.set_ylabel("样本外平均 RankIC")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

    ax2.plot([0, 1], [0, 1], linestyle="--", color="#64748b", linewidth=1.3, label="理想校准对角线")
    ax2.plot(df_rel["avg_pred_prob"], df_rel["empirical_win_freq"], marker="o", linewidth=2.3, color="#2563eb",
             label=f"Kronos-small-FT 32路径胜率 (ECE={ece_val:.3f})")
    ax2.set_title("32 路径预测上涨概率 vs. 样本外真实上涨频率", fontsize=10.8, fontweight="bold")
    ax2.set_xlabel("模型预测未来 5 日上涨概率 P(ret > 0)")
    ax2.set_ylabel("样本外实际发生上涨频率")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(frameon=False, loc="upper left", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig04_scaling_and_calibration.png", dpi=300)
    plt.close(fig)

    stage3_summary = {
        "ece_32path": ece_val,
        "brier_32path": brier_32,
        "calibration_bins": df_rel.to_dict(orient="records"),
        "scaling_table": scaling_rows,
    }
    (OUTPUT_DIR / "stage3_scaling_calibration.json").write_text(json.dumps(stage3_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(f"阶段 3 完成！32 路径胜率预期校准误差 ECE = {ece_val:.4f}, Brier = {brier_32:.4f}")
    update_state(
        stage_id="stage3", stage_status="done", stage_progress=100,
        stage_detail=f"完成 4.1M/24.7M/102.3M 五组对比 | 胜率校准误差 ECE={ece_val:.4f}",
        metrics_patch={"胜率预期校准误差 (ECE)": f"{ece_val:.4f} (Brier={brier_32:.4f})"},
        deliverable="kronos_scaling_comparison.csv",
    )


if __name__ == "__main__":
    run_stage3()
