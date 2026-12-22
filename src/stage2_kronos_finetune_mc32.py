# -*- coding: utf-8 -*-
"""
阶段 2（成员 2 模块）：Kronos 两阶段防泄露领域微调与 32 路径蒙特卡洛概率信号提取。
核心改进与 Bug 修复：
1. 仅使用历史回看窗口 (120 日) 计算均值与标准差，消除官方微调脚本将未来预测步纳入标准化统计量的前视泄露。
2. 修复微调阶段未开启 use_teacher_forcing=True 的问题，并修补 MultiHeadCrossAttentionWithRoPE 在 eval() 全序列验证时丢失因果掩码的漏洞。
3. 重写批量蒙特卡洛采样器：历史序列仅编码 1 次后复制 32 份并行解码，并显式截取最后 pred_len=5 步，修复原代码维度未切片导致的 reshape 崩溃。
"""
import sys
import json
import time
import math
import random
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.common import (
    VENDOR_KRONOS_DIR, DATA_RAW_DIR, DATA_ANON_DIR, CKPT_DIR, OUTPUT_DIR, FIG_DIR,
    configure_local_network, fetch_hf_mirror_repo, setup_logger, update_state, configure_chinese_matplotlib,
)

if str(VENDOR_KRONOS_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_KRONOS_DIR))

FEATURE_COLS = ["open", "high", "low", "close", "volume", "amount"]

STAGE2_CFG = {
    "seed": 42,
    "train_target_start": "2024-07-01",
    "train_target_end": "2025-09-30",
    "val_target_start": "2025-10-01",
    "val_target_end": "2026-03-31",
    "test_target_start": "2026-04-01",
    "test_target_end": "2026-11-30",
    "pretrained_tokenizer": "NeoQuasar/Kronos-Tokenizer-base",
    "pretrained_model": "NeoQuasar/Kronos-small",
    "max_context": 512,
    "lookback": 120,
    "pred_len": 5,
    "clip_val": 5.0,
    "tok_epochs": 3,
    "tok_lr": 1e-5,
    "pred_epochs": 8,
    "pred_lr": 3e-5,
    "batch_size": 32,
    "weight_decay": 0.01,
    "horizon_loss_weight": 0.80,
    "early_stop_patience": 3,
    "mc_samples": 32,
    "mc_temperature": 1.0,
    "mc_top_k": 0,
    "mc_top_p": 0.90,
    "mc_window_batch": 16,
    "cost_bps": 15.0,
}


def patch_kronos_causal_cross_attention():
    """
    修补上游 Kronos model/module.py 中 MultiHeadCrossAttentionWithRoPE 的因果掩码缺陷：
    上游写为 `is_causal_flag = self.training`，导致在 model.eval() 模式下输入整段序列计算验证集损失时，
    交叉注意力失去因果遮罩、提前看到未来时刻的隐藏状态。
    修补后：只要 query 与 key 等长且长度 > 1（全序列前向评估），无论 train/eval 均强制启用因果掩码；
    而在单步自回归解码 decode_s2 (q_len == 1) 时保持非因果跨全历史注意力。
    """
    import torch.nn.functional as F
    from model.module import MultiHeadCrossAttentionWithRoPE

    if getattr(MultiHeadCrossAttentionWithRoPE, "_causal_eval_patched", False):
        return

    def _patched_forward(self, query, key, value, key_padding_mask=None):
        batch_size, q_len, _ = query.shape
        _, seq_len, _ = key.shape

        q = self.q_proj(query).view(batch_size, q_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = self.rotary(q, k)

        if key_padding_mask is not None:
            attn_mask = key_padding_mask.unsqueeze(1).unsqueeze(2).expand(-1, self.n_heads, q_len, -1)
        else:
            attn_mask = None

        is_causal_flag = bool(self.training or (q_len == seq_len and q_len > 1))
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=is_causal_flag,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, q_len, self.d_model)
        return self.resid_dropout(self.out_proj(attn_output))

    MultiHeadCrossAttentionWithRoPE.forward = _patched_forward
    MultiHeadCrossAttentionWithRoPE._causal_eval_patched = True


def build_causal_windows(df_all, ticker_to_anon: dict, cfg: dict):
    import numpy as np
    import pandas as pd
    from model.kronos import calc_time_stamps

    lookback = cfg["lookback"]
    pred_len = cfg["pred_len"]
    clip_val = cfg["clip_val"]

    bounds = {
        "train": (pd.Timestamp(cfg["train_target_start"]), pd.Timestamp(cfg["train_target_end"])),
        "val":   (pd.Timestamp(cfg["val_target_start"]),   pd.Timestamp(cfg["val_target_end"])),
        "test":  (pd.Timestamp(cfg["test_target_start"]),  pd.Timestamp(cfg["test_target_end"])),
    }
    splits = {k: {"x_norm": [], "stamp": [], "x_mean": [], "x_std": [], "meta": []} for k in bounds}

    for tk, grp in df_all.groupby("ticker", sort=True):
        g = grp.sort_values("timestamps").reset_index(drop=True)
        vals = g[FEATURE_COLS].values.astype(np.float32)
        ts_series = pd.Series(pd.to_datetime(g["timestamps"])).reset_index(drop=True)
        stamps = calc_time_stamps(ts_series).values.astype(np.float32)
        dates = ts_series.tolist()
        n_bars = len(g)

        for t in range(lookback, n_bars - pred_len + 1):
            decision_date = dates[t - 1]
            target_start_date = dates[t]
            target_end_date = dates[t + pred_len - 1]
            assert decision_date < target_start_date

            assigned = None
            for sp_name, (sp_s, sp_e) in bounds.items():
                if target_start_date >= sp_s and target_end_date <= sp_e:
                    assigned = sp_name
                    break
            if assigned is None:
                continue

            raw_win = vals[t - lookback : t + pred_len]     # (125, 6)
            hist_only = vals[t - lookback : t]              # (120, 6)
            win_stamp = stamps[t - lookback : t + pred_len] # (125, 5)

            # 仅用 120 根历史回看 K 线计算标准化均值与标准差
            x_mean = hist_only.mean(axis=0)
            x_std = hist_only.std(axis=0)
            norm_win = np.clip((raw_win - x_mean) / (x_std + 1e-5), -clip_val, clip_val).astype(np.float32)

            spot_close = float(vals[t - 1, 3])
            future_close_5d = float(vals[t + pred_len - 1, 3])
            realized_close_ret_5d = (future_close_5d - spot_close) / max(spot_close, 1e-8)

            # T+1 开盘成交至 5 个交易日后开盘平仓的真实可执行收益
            entry_open = float(vals[t, 0])
            if t + pred_len < n_bars:
                exit_open = float(vals[t + pred_len, 0])
                exec_exit_dt = dates[t + pred_len]
            else:
                exit_open = future_close_5d
                exec_exit_dt = target_end_date
            exec_open_ret_5d = (exit_open - entry_open) / max(entry_open, 1e-8)
            avg_vol_20d = float(np.mean(vals[t - 20 : t, 4]))

            splits[assigned]["x_norm"].append(norm_win)
            splits[assigned]["stamp"].append(win_stamp)
            splits[assigned]["x_mean"].append(x_mean)
            splits[assigned]["x_std"].append(x_std)
            splits[assigned]["meta"].append({
                "decision_date": decision_date,
                "target_start_date": target_start_date,
                "target_end_date": target_end_date,
                "exec_exit_date": exec_exit_dt,
                "ticker": tk,
                "anon_ticker": ticker_to_anon[tk],
                "split": assigned,
                "spot_close": spot_close,
                "avg_vol_20d": avg_vol_20d,
                "realized_ret_5d": realized_close_ret_5d,
                "exec_open_ret_5d": exec_open_ret_5d,
            })

    for sp in splits:
        splits[sp]["x_norm"] = np.stack(splits[sp]["x_norm"], axis=0)
        splits[sp]["stamp"] = np.stack(splits[sp]["stamp"], axis=0)
        splits[sp]["x_mean"] = np.stack(splits[sp]["x_mean"], axis=0)
        splits[sp]["x_std"] = np.stack(splits[sp]["x_std"], axis=0)
    return splits


def fast_mc_sample_paths(
    tok_model, pred_model, split_dict: dict, cfg: dict, mc_samples: int,
    device: str, use_amp: bool, amp_dtype, progress_cb=None,
):
    """
    高效无崩溃批量蒙特卡洛路径采样：
    1. 每个历史窗口只执行 1 次 Tokenizer 编码，随后将离散 token 复制 mc_samples 份并行自回归采样；
    2. 解码后显式切片 [:, -pred_len:, :]，修复原笔记本直接 reshape 引发的维度崩溃。
    """
    import numpy as np
    import torch
    from model.kronos import sample_from_logits

    tok_model.eval()
    pred_model.eval()

    lookback = cfg["lookback"]
    pred_len = cfg["pred_len"]
    max_ctx = cfg["max_context"]
    clip_v = cfg["clip_val"]
    temp = cfg["mc_temperature"]
    top_k = cfg["mc_top_k"]
    top_p = cfg["mc_top_p"]
    win_bs = cfg["mc_window_batch"]

    x_hist_norm = split_dict["x_norm"][:, :lookback, :]
    x_stamp_all = split_dict["stamp"][:, :lookback, :]
    y_stamp_all = split_dict["stamp"][:, lookback:, :]
    x_mean_all = split_dict["x_mean"]
    x_std_all = split_dict["x_std"]

    n_total = x_hist_norm.shape[0]
    all_paths = np.zeros((n_total, mc_samples, pred_len, 6), dtype=np.float32)

    with torch.no_grad():
        for s_idx in range(0, n_total, win_bs):
            e_idx = min(s_idx + win_bs, n_total)
            b_cur = e_idx - s_idx

            bx = torch.from_numpy(x_hist_norm[s_idx:e_idx]).to(device, dtype=torch.float32)
            bx = torch.clip(bx, -clip_v, clip_v)
            bxs = torch.from_numpy(x_stamp_all[s_idx:e_idx]).to(device, dtype=torch.float32)
            bys = torch.from_numpy(y_stamp_all[s_idx:e_idx]).to(device, dtype=torch.float32)

            # 仅编码 1 次历史序列 (省去 32 倍重复编码)
            s1_hist, s2_hist = tok_model.encode(bx, half=True)
            s1_cur = s1_hist.repeat_interleave(mc_samples, dim=0)
            s2_cur = s2_hist.repeat_interleave(mc_samples, dim=0)
            full_stamp = torch.cat([bxs, bys], dim=1).repeat_interleave(mc_samples, dim=0)

            amp_dev = "cuda" if use_amp else "cpu"
            with torch.amp.autocast(amp_dev, enabled=use_amp, dtype=amp_dtype):
                for step in range(pred_len):
                    cur_len = lookback + step
                    in_s1 = s1_cur[:, -max_ctx:].contiguous()
                    in_s2 = s2_cur[:, -max_ctx:].contiguous()
                    in_st = full_stamp[:, max(0, cur_len - max_ctx):cur_len, :].contiguous()

                    s1_logits, ctx = pred_model.decode_s1(in_s1, in_s2, in_st)
                    next_s1 = sample_from_logits(
                        s1_logits[:, -1, :].float(), temperature=temp, top_k=top_k, top_p=top_p, sample_logits=True
                    )
                    s2_logits = pred_model.decode_s2(ctx, next_s1)
                    next_s2 = sample_from_logits(
                        s2_logits[:, -1, :].float(), temperature=temp, top_k=top_k, top_p=top_p, sample_logits=True
                    )
                    s1_cur = torch.cat([s1_cur, next_s1], dim=1)
                    s2_cur = torch.cat([s2_cur, next_s2], dim=1)

            z_full = tok_model.decode([s1_cur[:, -max_ctx:].contiguous(), s2_cur[:, -max_ctx:].contiguous()], half=True)
            # 关键修复：显式截取最后 pred_len 步预测区间
            z_pred = z_full[:, -pred_len:, :].float().cpu().numpy()
            preds_norm = z_pred.reshape(b_cur, mc_samples, pred_len, 6)

            if s_idx == 0 and mc_samples > 1:
                path_std = float(np.std(preds_norm[0, :, -1, 3]))
                assert path_std > 1e-6, f"蒙特卡洛路径方差异常为零: {path_std}"

            b_mean = x_mean_all[s_idx:e_idx][:, None, None, :]
            b_std = x_std_all[s_idx:e_idx][:, None, None, :]
            all_paths[s_idx:e_idx] = preds_norm * (b_std + 1e-5) + b_mean

            if progress_cb is not None:
                progress_cb(e_idx, n_total)

    return all_paths


def summarize_mc_paths(paths_price, meta_list: list):
    import numpy as np
    import pandas as pd

    n_win, m_samples, pred_len, _ = paths_price.shape
    rows = []
    fan_samples = {}

    for i in range(n_win):
        m = meta_list[i]
        spot = max(float(m["spot_close"]), 1e-8)
        close_paths = paths_price[i, :, :, 3]
        low_paths = paths_price[i, :, :, 2]
        vol_paths = np.maximum(paths_price[i, :, :, 4], 0.0)

        term_rets = (close_paths[:, -1] - spot) / spot
        sorted_rets = np.sort(term_rets)
        tail_k = max(1, int(math.ceil(0.05 * m_samples)))

        min_lows = np.min(low_paths, axis=1)
        intrawin_dds = np.minimum(0.0, (min_lows - spot) / spot)

        mu_5d = float(np.mean(term_rets))
        med_5d = float(np.median(term_rets))
        sig_5d = float(np.std(term_rets, ddof=1)) if m_samples > 1 else 0.0
        q25, q75 = np.percentile(term_rets, [25.0, 75.0])
        var_5 = float(np.percentile(term_rets, 5.0))
        cvar_5 = float(np.mean(sorted_rets[:tail_k]))
        up_95 = float(np.percentile(term_rets, 95.0))
        p_win = float(np.mean(term_rets > 0.0))

        avg_vol_20d = max(float(m["avg_vol_20d"]), 1.0)
        vol_surge = float(np.clip(np.mean(vol_paths) / avg_vol_20d, 0.0, 10.0))
        real_ret = float(m["realized_ret_5d"])
        in_90_pi = float(var_5 <= real_ret <= up_95)

        rows.append({
            "date": pd.Timestamp(m["decision_date"]),
            "target_end_date": pd.Timestamp(m["target_end_date"]),
            "exec_exit_date": pd.Timestamp(m["exec_exit_date"]),
            "ticker": m["ticker"],
            "anon_ticker": m["anon_ticker"],
            "split": m["split"],
            "spot_close": spot,
            "mu_5d": mu_5d,
            "median_5d": med_5d,
            "sigma_5d": sig_5d,
            "iqr_5d": float(q75 - q25),
            "p_win_5d": p_win,
            "var_5pct_5d": var_5,
            "cvar_5pct_5d": cvar_5,
            "upside_95pct_5d": up_95,
            "max_intrawindow_dd_mean": float(np.mean(intrawin_dds)),
            "vol_surge_ratio": vol_surge,
            "in_90pct_interval": in_90_pi,
            "realized_ret_5d": real_ret,
            "exec_open_ret_5d": float(m["exec_open_ret_5d"]),
        })

        if m["split"] == "test" and m["ticker"] in ("NVDA", "AAPL", "TSLA", "MSFT") and len(fan_samples) < 12:
            if sig_5d > 0.018 or len(fan_samples) < 3:
                key = f"{m['ticker']}_{pd.Timestamp(m['decision_date']).strftime('%Y-%m-%d')}"
                fan_samples[key] = {
                    "ticker": m["ticker"],
                    "anon_ticker": m["anon_ticker"],
                    "decision_date": pd.Timestamp(m["decision_date"]).strftime("%Y-%m-%d"),
                    "spot_close": spot,
                    "realized_close_5d": spot * (1.0 + real_ret),
                    "close_paths": close_paths.tolist(),
                }

    df_out = pd.DataFrame(rows)
    grp_s = df_out.groupby("date")["sigma_5d"]
    df_out["uncertainty_z"] = (df_out["sigma_5d"] - grp_s.transform("mean")) / (grp_s.transform("std").fillna(0.0) + 1e-6)
    df_out["high_uncertainty_flag"] = (
        (df_out["uncertainty_z"] > 0.85) | ((df_out["p_win_5d"] > 0.38) & (df_out["p_win_5d"] < 0.62))
    ).astype(int)
    return df_out, fan_samples


def evaluate_top5_strategy(df_eval, score_col: str, cost_bps: float = 15.0):
    """统一采用 T+1 开盘成交收益 (exec_open_ret_5d) 与标准单边换手计费评估单模块选股表现。"""
    import numpy as np
    import pandas as pd

    daily_ic = pd.Series([
        g[score_col].corr(g["realized_ret_5d"], method="pearson") for _, g in df_eval.groupby("date", sort=True)
    ]).dropna()
    daily_ric = pd.Series([
        g[score_col].corr(g["realized_ret_5d"], method="spearman") for _, g in df_eval.groupby("date", sort=True)
    ]).dropna()

    unique_dates = sorted(df_eval["date"].unique())
    rebal_dates = unique_dates[::5]
    prev_w = {}
    nav = [1.0]
    nav_dates = [rebal_dates[0]]
    rets = []

    for d in rebal_dates:
        sub = df_eval[df_eval["date"] == d].sort_values(score_col, ascending=False)
        top5 = sub.head(5)
        new_w = {tk: 0.20 for tk in top5["ticker"]}
        all_tks = set(prev_w) | set(new_w)
        turnover = 0.5 * sum(abs(new_w.get(tk, 0.0) - prev_w.get(tk, 0.0)) for tk in all_tks)
        gross_r = sum(w * float(top5.loc[top5["ticker"] == tk, "exec_open_ret_5d"].iloc[0]) for tk, w in new_w.items())
        net_r = gross_r - turnover * (cost_bps / 10000.0)
        rets.append(net_r)
        nav.append(nav[-1] * (1.0 + net_r))
        nav_dates.append(pd.Timestamp(top5["exec_exit_date"].iloc[0]))
        prev_w = new_w

    rets = np.array(rets, dtype=np.float64)
    ann_fac = 252.0 / 5.0
    ann_ret = float((nav[-1] ** (ann_fac / max(len(rets), 1))) - 1.0)
    ann_vol = float(np.std(rets, ddof=1) * math.sqrt(ann_fac)) if len(rets) > 1 else 0.0
    sharpe = float(ann_ret / max(ann_vol, 1e-8))
    nav_arr = np.array(nav)
    mdd = float(np.min((nav_arr - np.maximum.accumulate(nav_arr)) / np.maximum.accumulate(nav_arr)))

    metrics = {
        "IC_mean": round(float(daily_ic.mean()), 4),
        "RankIC_mean": round(float(daily_ric.mean()), 4),
        "RankIC_IR": round(float(daily_ric.mean() / (daily_ric.std() + 1e-8)), 4),
        "Directional_Acc": round(float(np.mean((df_eval[score_col] > 0) == (df_eval["realized_ret_5d"] > 0))), 4),
        "PI90_Coverage": round(float(df_eval["in_90pct_interval"].mean()), 4),
        "Cumulative_Return": round(float(nav[-1] - 1.0), 4),
        "Annualized_Return": round(ann_ret, 4),
        "Sharpe_Ratio": round(sharpe, 4),
        "Max_Drawdown": round(mdd, 4),
    }
    return metrics, pd.Series(nav, index=nav_dates)


def run_stage2():
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    from torch.utils.data import TensorDataset, DataLoader

    configure_local_network()
    logger = setup_logger("Stage2")
    patch_kronos_causal_cross_attention()

    from model import Kronos, KronosTokenizer

    cfg = STAGE2_CFG
    random.seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_amp = torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "CPU"
    logger.info(f"阶段 2 启动 | 运行设备: {device} ({gpu_name}) | 混合精度: {amp_dtype}")

    update_state(
        stage_id="stage2", stage_status="in_progress", stage_progress=3,
        stage_detail=f"构建仅用历史窗口标准化的滑动样本 ({gpu_name})...",
        current_banner=f"阶段 2/5：正在本机 {gpu_name} 上对 Kronos 进行防泄露微调与 32 路径概率采样...",
    )

    df_raw = pd.read_parquet(DATA_RAW_DIR / "us_tech20_ohlcv_raw.parquet")
    df_raw["timestamps"] = pd.to_datetime(df_raw["timestamps"]).dt.tz_localize(None)
    ticker_to_anon = json.loads((DATA_ANON_DIR / "anon_mapping_secret.json").read_text(encoding="utf-8"))["ticker_to_anon"]

    splits = build_causal_windows(df_raw, ticker_to_anon, cfg)
    for sp in ("train", "val", "test"):
        logger.info(f"  数据集 [{sp.upper():<5s}]: {len(splits[sp]['meta']):,} 个窗口, 形状 {splits[sp]['x_norm'].shape}")

    train_ds = TensorDataset(torch.from_numpy(splits["train"]["x_norm"]), torch.from_numpy(splits["train"]["stamp"]))
    val_ds = TensorDataset(torch.from_numpy(splits["val"]["x_norm"]), torch.from_numpy(splits["val"]["stamp"]))
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, drop_last=False)

    ckpt_tok_dir = CKPT_DIR / "kronos_tokenizer_ft"
    ckpt_pred_dir = CKPT_DIR / "kronos_small_ft"
    if (CKPT_DIR / "weights_manifest.json").exists():
        from src.download_weights import ensure_weights
        ensure_weights(keys=["kronos_tokenizer_ft", "kronos_small_ft", "NeoQuasar__Kronos-Tokenizer-base", "NeoQuasar__Kronos-small"])
    ckpt_tok_dir.mkdir(parents=True, exist_ok=True)
    ckpt_pred_dir.mkdir(parents=True, exist_ok=True)

    update_state("stage2", "in_progress", 8, "正在通过国内镜像高速拉取预训练 Kronos-Tokenizer-base 与 Kronos-small...")
    local_tok_dir = fetch_hf_mirror_repo(cfg["pretrained_tokenizer"], stage_id="stage2", base_pct=7)
    local_small_dir = fetch_hf_mirror_repo(cfg["pretrained_model"], stage_id="stage2", base_pct=9)
    base_model_zs = Kronos.from_pretrained(local_small_dir).to(device).eval()

    sig_path = OUTPUT_DIR / "kronos_mc32_signals_full.parquet"
    hist_cache_path = OUTPUT_DIR / "stage2_training_history.json"
    fan_cache_path = OUTPUT_DIR / "fan_chart_examples.json"

    if sig_path.exists() and hist_cache_path.exists() and fan_cache_path.exists() and (ckpt_pred_dir / "config.json").exists():
        logger.info("检测到微调权重与 32 路径蒙特卡洛信号表已完整落盘，直接复用进入对照评估与绘图...")
        history = json.loads(hist_cache_path.read_text(encoding="utf-8"))
        zs_tok_val = history["tokenizer_val_loss"][0]
        best_tok_val = min(history["tokenizer_val_loss"])
        zs_pred_val = history["predictor_val_horizon_loss"][0]
        best_pred_val = min(history["predictor_val_horizon_loss"])
        df_signals_all = pd.read_parquet(sig_path)
        df_signals_all["date"] = pd.to_datetime(df_signals_all["date"]).dt.tz_localize(None)
        df_signals_all["exec_exit_date"] = pd.to_datetime(df_signals_all["exec_exit_date"]).dt.tz_localize(None)
        df_test_ft = df_signals_all[df_signals_all["split"] == "test"].copy().reset_index(drop=True)
        fan_examples = json.loads(fan_cache_path.read_text(encoding="utf-8"))
    else:
        tokenizer = KronosTokenizer.from_pretrained(local_tok_dir).to(device)
        ft_model = Kronos.from_pretrained(local_small_dir).to(device)
        history = {"tokenizer_val_loss": [], "predictor_train_loss": [], "predictor_val_horizon_loss": []}

        # --- 阶段 2.1：Tokenizer 轻量领域自适应 ---
        def eval_tok_loss(tok_m):
            tok_m.eval()
            ls = []
            with torch.no_grad():
                for bx, _ in val_loader:
                    bx = bx.to(device, dtype=torch.float32)
                    (z_pre, z), bsq_loss, _, _ = tok_m(bx)
                    recon = F.mse_loss(z_pre, bx) + F.mse_loss(z, bx)
                    ls.append(float(((recon + bsq_loss) / 2.0).item()))
            return float(np.mean(ls))

        zs_tok_val = eval_tok_loss(tokenizer)
        best_tok_val = zs_tok_val
        history["tokenizer_val_loss"].append(zs_tok_val)
        tokenizer.save_pretrained(str(ckpt_tok_dir))
        logger.info(f"[阶段 2.1] 预训练 Tokenizer 初始验证损失: {zs_tok_val:.6f}")

        tok_opt = torch.optim.AdamW(tokenizer.parameters(), lr=cfg["tok_lr"], weight_decay=1e-4)
        tok_sched = torch.optim.lr_scheduler.CosineAnnealingLR(tok_opt, T_max=max(1, cfg["tok_epochs"] * len(train_loader)))

        for ep in range(1, cfg["tok_epochs"] + 1):
            tokenizer.train()
            ep_ls = []
            for bx, _ in train_loader:
                bx = bx.to(device, dtype=torch.float32)
                tok_opt.zero_grad(set_to_none=True)
                (z_pre, z), bsq_loss, _, _ = tokenizer(bx)
                loss = (F.mse_loss(z_pre, bx) + F.mse_loss(z, bx) + bsq_loss) / 2.0
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tokenizer.parameters(), 1.0)
                tok_opt.step()
                tok_sched.step()
                ep_ls.append(float(loss.item()))
            v_loss = eval_tok_loss(tokenizer)
            history["tokenizer_val_loss"].append(v_loss)
            logger.info(f"[Tokenizer 微调 Epoch {ep}/{cfg['tok_epochs']}] Train={np.mean(ep_ls):.6f} | Val={v_loss:.6f}")
            if v_loss < best_tok_val:
                best_tok_val = v_loss
                tokenizer.save_pretrained(str(ckpt_tok_dir))
            update_state("stage2", "in_progress", 10 + ep * 4, f"Tokenizer 微调 Epoch {ep}/{cfg['tok_epochs']} (Val Loss={v_loss:.5f})")

        tokenizer = KronosTokenizer.from_pretrained(str(ckpt_tok_dir)).to(device).eval()
        for p in tokenizer.parameters():
            p.requires_grad_(False)

        # --- 阶段 2.2：Kronos-small 预测器微调 (开启 Teacher Forcing + 因果验证掩码) ---
        pred_len = cfg["pred_len"]
        w_hor = cfg["horizon_loss_weight"]

        def compute_pred_losses(model_m, bx, bstamp):
            with torch.no_grad():
                s1_seq, s2_seq = tokenizer.encode(bx, half=True)
            tin0, tin1 = s1_seq[:, :-1].contiguous(), s2_seq[:, :-1].contiguous()
            tout0, tout1 = s1_seq[:, 1:].contiguous(), s2_seq[:, 1:].contiguous()
            stin = bstamp[:, :-1, :].contiguous()

            lg1, lg2 = model_m(tin0, tin1, stin, use_teacher_forcing=True, s1_targets=tout0)
            ctx_loss, _, _ = model_m.head.compute_loss(
                lg1[:, :-pred_len, :].contiguous(), lg2[:, :-pred_len, :].contiguous(),
                tout0[:, :-pred_len].contiguous(), tout1[:, :-pred_len].contiguous(),
            )
            hor_loss, _, _ = model_m.head.compute_loss(
                lg1[:, -pred_len:, :].contiguous(), lg2[:, -pred_len:, :].contiguous(),
                tout0[:, -pred_len:].contiguous(), tout1[:, -pred_len:].contiguous(),
            )
            return w_hor * hor_loss + (1.0 - w_hor) * ctx_loss, hor_loss

        def eval_pred_val_loss(model_m):
            model_m.eval()
            hls = []
            with torch.no_grad():
                for bx, bs in val_loader:
                    bx, bs = bx.to(device, dtype=torch.float32), bs.to(device, dtype=torch.float32)
                    amp_dev = "cuda" if use_amp else "cpu"
                    with torch.amp.autocast(amp_dev, enabled=use_amp, dtype=amp_dtype):
                        _, hl = compute_pred_losses(model_m, bx, bs)
                    hls.append(float(hl.item()))
            return float(np.mean(hls))

        zs_pred_val = eval_pred_val_loss(ft_model)
        best_pred_val = zs_pred_val
        history["predictor_val_horizon_loss"].append(zs_pred_val)
        ft_model.save_pretrained(str(ckpt_pred_dir))
        logger.info(f"[阶段 2.2] 预训练 Kronos-small 初始验证集未来 5 步交叉熵损失: {zs_pred_val:.5f}")

        pred_opt = torch.optim.AdamW(ft_model.parameters(), lr=cfg["pred_lr"], weight_decay=cfg["weight_decay"])
        tot_steps = max(1, cfg["pred_epochs"] * len(train_loader))
        warm_steps = max(1, int(0.10 * tot_steps))
        pred_sched = torch.optim.lr_scheduler.LambdaLR(
            pred_opt,
            lambda s: float(s + 1) / warm_steps if s < warm_steps else max(0.05, 0.5 * (1.0 + math.cos(math.pi * (s - warm_steps) / max(1, tot_steps - warm_steps)))),
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        no_imp = 0

        for ep in range(1, cfg["pred_epochs"] + 1):
            t0 = time.time()
            ft_model.train()
            tr_ls = []
            for bx, bs in train_loader:
                bx, bs = bx.to(device, dtype=torch.float32), bs.to(device, dtype=torch.float32)
                pred_opt.zero_grad(set_to_none=True)
                amp_dev = "cuda" if use_amp else "cpu"
                with torch.amp.autocast(amp_dev, enabled=use_amp, dtype=amp_dtype):
                    t_loss, _ = compute_pred_losses(ft_model, bx, bs)
                if scaler.is_enabled():
                    scaler.scale(t_loss).backward()
                    scaler.unscale_(pred_opt)
                    torch.nn.utils.clip_grad_norm_(ft_model.parameters(), 2.0)
                    scaler.step(pred_opt)
                    scaler.update()
                else:
                    t_loss.backward()
                    torch.nn.utils.clip_grad_norm_(ft_model.parameters(), 2.0)
                    pred_opt.step()
                pred_sched.step()
                tr_ls.append(float(t_loss.item()))

            vh_loss = eval_pred_val_loss(ft_model)
            tr_mean = float(np.mean(tr_ls))
            history["predictor_train_loss"].append(tr_mean)
            history["predictor_val_horizon_loss"].append(vh_loss)
            logger.info(f"[Kronos-small 微调 Epoch {ep}/{cfg['pred_epochs']}] Train={tr_mean:.5f} | Val Horizon={vh_loss:.5f} ({time.time()-t0:.1f}s)")

            pct = 24 + int((ep / cfg["pred_epochs"]) * 34)
            update_state(
                "stage2", "in_progress", pct,
                f"Kronos-small 微调 Epoch {ep}/{cfg['pred_epochs']} | Val Loss: {vh_loss:.4f} (Best: {min(best_pred_val, vh_loss):.4f})",
                metrics_patch={"Kronos验证集损失": f"{min(best_pred_val, vh_loss):.4f} (初值 {zs_pred_val:.4f})"},
            )

            if vh_loss < best_pred_val:
                best_pred_val = vh_loss
                no_imp = 0
                ft_model.save_pretrained(str(ckpt_pred_dir))
            else:
                no_imp += 1
                if no_imp >= cfg["early_stop_patience"]:
                    logger.info(f"连续 {no_imp} 轮验证集未继续下降，触发早停。")
                    break

        hist_cache_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        ft_model = Kronos.from_pretrained(str(ckpt_pred_dir)).to(device).eval()

        # --- 阶段 2.3：GPU 并行 32 路径蒙特卡洛采样 ---
        logger.info("开始在验证集与 2026 样本外盲测集上执行 32 路径蒙特卡洛采样...")
        val_paths = fast_mc_sample_paths(
            tokenizer, ft_model, splits["val"], cfg, mc_samples=cfg["mc_samples"],
            device=device, use_amp=use_amp, amp_dtype=amp_dtype,
            progress_cb=lambda d, t: update_state("stage2", "in_progress", 60 + int(12 * d / t), f"验证集 32 路径采样 ({d}/{t})"),
        )
        test_paths = fast_mc_sample_paths(
            tokenizer, ft_model, splits["test"], cfg, mc_samples=cfg["mc_samples"],
            device=device, use_amp=use_amp, amp_dtype=amp_dtype,
            progress_cb=lambda d, t: update_state("stage2", "in_progress", 72 + int(16 * d / t), f"2026 盲测集 32 路径采样 ({d}/{t})"),
        )

        df_val_ft, _ = summarize_mc_paths(val_paths, splits["val"]["meta"])
        df_test_ft, fan_examples = summarize_mc_paths(test_paths, splits["test"]["meta"])
        df_signals_all = pd.concat([df_val_ft, df_test_ft], ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)

        df_signals_all.to_parquet(sig_path, index=False)
        fan_cache_path.write_text(json.dumps(fan_examples, indent=2), encoding="utf-8")

    # 对照基线：预训练未微调 Zero-Shot 模型在盲测集上的表现
    update_state("stage2", "in_progress", 90, "正在评估未微调 Kronos-small Zero-Shot 对照基线...", overall_status="running")
    orig_tok = KronosTokenizer.from_pretrained(local_tok_dir).to(device).eval()
    test_paths_zs = fast_mc_sample_paths(
        orig_tok, base_model_zs, splits["test"], cfg, mc_samples=8,
        device=device, use_amp=use_amp, amp_dtype=amp_dtype,
        progress_cb=lambda d, t: update_state("stage2", "in_progress", 90 + int(8 * d / t), f"评估未微调 Zero-Shot 基线 ({d}/{t})"),
    )
    df_test_zs, _ = summarize_mc_paths(test_paths_zs, splits["test"]["meta"])

    df_test_ft["risk_adj_score"] = df_test_ft["mu_5d"] / (df_test_ft["sigma_5d"] + 0.01) + 0.25 * df_test_ft["cvar_5pct_5d"]
    m_zs, nav_zs = evaluate_top5_strategy(df_test_zs, "mu_5d", cfg["cost_bps"])
    m_ft_mean, nav_ft_mean = evaluate_top5_strategy(df_test_ft, "mu_5d", cfg["cost_bps"])
    m_ft_risk, nav_ft_risk = evaluate_top5_strategy(df_test_ft, "risk_adj_score", cfg["cost_bps"])

    # 纯粹等权买入持有基准 (Buy & Hold，仅建仓一次扣 7.5bps 单边成本，期间不频繁免费再平衡)
    unique_dates = sorted(df_test_ft["date"].unique())
    rebal_dates = unique_dates[::5]
    bh_weights = {tk: 1.0 / 20.0 for tk in sorted(df_test_ft["ticker"].unique())}
    bh_nav = [1.0 - 0.5 * (cfg["cost_bps"] / 10000.0)]
    bh_dates = [rebal_dates[0]]
    bh_rets = []
    cur_vals = dict(bh_weights)
    for d in rebal_dates:
        sub = df_test_ft[df_test_ft["date"] == d]
        rmap = dict(zip(sub["ticker"], sub["exec_open_ret_5d"]))
        prev_tot = sum(cur_vals.values())
        for tk in cur_vals:
            cur_vals[tk] *= (1.0 + float(rmap.get(tk, 0.0)))
        new_tot = sum(cur_vals.values())
        wk_r = (new_tot - prev_tot) / max(prev_tot, 1e-8)
        bh_rets.append(wk_r)
        bh_nav.append(bh_nav[-1] * (1.0 + wk_r))
        bh_dates.append(pd.Timestamp(sub["exec_exit_date"].iloc[0]))
    bh_series = pd.Series(bh_nav, index=bh_dates)
    bh_ann_ret = float((bh_nav[-1] ** ((252.0 / 5.0) / max(len(bh_rets), 1))) - 1.0)
    bh_ann_vol = float(np.std(bh_rets, ddof=1) * math.sqrt(252.0 / 5.0))
    bh_arr = np.array(bh_nav)
    m_ew = {
        "Cumulative_Return": round(float(bh_nav[-1] - 1.0), 4),
        "Annualized_Return": round(bh_ann_ret, 4),
        "Sharpe_Ratio": round(float(bh_ann_ret / max(bh_ann_vol, 1e-8)), 4),
        "Max_Drawdown": round(float(np.min((bh_arr - np.maximum.accumulate(bh_arr)) / np.maximum.accumulate(bh_arr))), 4),
    }

    # 绘制图 2：微调损失收敛曲线 + 32 路径蒙特卡洛扇形预测区间双联图
    plt = configure_chinese_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2), dpi=300)
    ep_x = list(range(len(history["predictor_val_horizon_loss"])))
    ax1.plot(ep_x, history["predictor_val_horizon_loss"], marker="o", linewidth=2.2, color="#2563eb", label="验证集未来5日预测损失")
    if history["predictor_train_loss"]:
        ax1.plot(range(1, len(history["predictor_train_loss"]) + 1), history["predictor_train_loss"],
                 marker="s", linestyle="--", linewidth=1.8, color="#64748b", label="训练集加权总损失")
    ax1.set_title("Kronos-small 防泄露微调收敛曲线", fontsize=11, fontweight="bold")
    ax1.set_xlabel("训练轮次 (Epoch 0 = 未微调预训练基线)")
    ax1.set_ylabel("交叉熵损失 (Cross-Entropy)")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(frameon=False, fontsize=8.5)

    if fan_examples:
        ex = next(iter(fan_examples.values()))
        paths_arr = np.array(ex["close_paths"])
        spot_p = ex["spot_close"]
        x_steps = np.arange(0, cfg["pred_len"] + 1)
        full_p = np.column_stack([np.full(paths_arr.shape[0], spot_p), paths_arr])
        for pid in range(full_p.shape[0]):
            ax2.plot(x_steps, full_p[pid], color="#3b82f6", alpha=0.16, linewidth=0.9)
        q05, q25, q50, q75, q95 = np.percentile(full_p, [5, 25, 50, 75, 95], axis=0)
        ax2.fill_between(x_steps, q05, q95, color="#3b82f6", alpha=0.14, label="90% 预测区间 (VaR 5% ~ Q95)")
        ax2.fill_between(x_steps, q25, q75, color="#3b82f6", alpha=0.28, label="50% 核心分位带 (Q25 ~ Q75)")
        ax2.plot(x_steps, q50, color="#1d4ed8", linewidth=2.3, marker="o", label="32路径预测中位数")
        ax2.scatter([cfg["pred_len"]], [ex["realized_close_5d"]], color="#dc2626", s=55, zorder=6, label="第5日真实收盘价")
        ax2.set_title(f"32路径蒙特卡洛价格分布 ({ex['anon_ticker']} @ {ex['decision_date']})", fontsize=11, fontweight="bold")
        ax2.set_xlabel("未来预测步长 (交易日)")
        ax2.set_ylabel("价格 ($)")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(frameon=False, fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig02_kronos_loss_and_mc_fan.png", dpi=300)
    plt.close(fig)

    # 绘制图 3：样本外盲测未微调 vs 微调均值 vs 微调风险调整净值曲线
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
    ax.plot(bh_series.index, bh_series.values, linestyle="--", linewidth=1.8, color="#64748b",
            label=f"20股等权买入持有 (Sharpe={m_ew['Sharpe_Ratio']:.2f})")
    ax.plot(nav_zs.index, nav_zs.values, linewidth=1.9, color="#d97706",
            label=f"Kronos-small 未微调均值选股 (Sharpe={m_zs['Sharpe_Ratio']:.2f})")
    ax.plot(nav_ft_mean.index, nav_ft_mean.values, linewidth=2.0, color="#2563eb",
            label=f"Kronos-small 防泄露微调均值选股 (Sharpe={m_ft_mean['Sharpe_Ratio']:.2f})")
    ax.plot(nav_ft_risk.index, nav_ft_risk.values, linewidth=2.5, color="#16a34a",
            label=f"Kronos-small 防泄露微调+32路径风险调整 (Sharpe={m_ft_risk['Sharpe_Ratio']:.2f})")
    ax.set_title("样本外盲测 (2026.04 - 2026.11)：Kronos 微调前后与路径风险调整净值对比", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("组合累计净值 (T+1 开盘成交, 扣 15bps)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, loc="best", fontsize=9)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig03_kronos_zeroshot_vs_ft.png", dpi=300)
    plt.close(fig)

    stage2_summary = {
        "gpu_name": gpu_name,
        "window_counts": {k: len(splits[k]["meta"]) for k in splits},
        "tokenizer_val_loss_init_vs_best": [round(zs_tok_val, 6), round(best_tok_val, 6)],
        "predictor_val_loss_init_vs_best": [round(zs_pred_val, 5), round(best_pred_val, 5)],
        "training_history": history,
        "system1_test_metrics": {
            "EqualWeight_BuyHold": m_ew,
            "Kronos_Small_ZeroShot": m_zs,
            "Kronos_Small_FT_Mean": m_ft_mean,
            "Kronos_Small_FT_MC32_RiskAdj": m_ft_risk,
        },
        "high_uncertainty_ratio_test": round(float(df_test_ft["high_uncertainty_flag"].mean()), 4),
    }
    (OUTPUT_DIR / "stage2_kronos_summary.json").write_text(json.dumps(stage2_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info(f"阶段 2 完成！微调后盲测 RankIC = {m_ft_mean['RankIC_mean']:.4f} (未微调 {m_zs['RankIC_mean']:.4f})，风险调整 Sharpe = {m_ft_risk['Sharpe_Ratio']:.2f}")
    update_state(
        stage_id="stage2", stage_status="done", stage_progress=100,
        stage_detail=f"微调与 32 路径采样完成 | RankIC: {m_zs['RankIC_mean']:.4f} -> {m_ft_mean['RankIC_mean']:.4f}",
        metrics_patch={
            "样本外 RankIC (未微调→微调)": f"{m_zs['RankIC_mean']:.4f} → {m_ft_mean['RankIC_mean']:.4f}",
            "90%预测区间真实覆盖率": f"{m_ft_mean['PI90_Coverage']*100:.1f}%",
            "纯K线概率选股夏普率": f"{m_ft_risk['Sharpe_Ratio']:.2f}",
        },
        deliverable="kronos_mc32_signals_full.parquet",
    )


if __name__ == "__main__":
    run_stage2()
