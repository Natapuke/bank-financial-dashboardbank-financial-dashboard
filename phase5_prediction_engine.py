"""
phase5_prediction_engine.py
=============================
Phase 5A — Prediction Engine

รัน 4 โมเดล (RF, XGB/HistGB, LSTM/MLP, Ensemble) ที่เทรนไว้แล้วใน
Phase 3 บนข้อมูล "ปัจจุบัน" (Latest (Predict), ปี 2026) เพื่อให้ได้
predicted return 1y/3y/5y ของหุ้นทั้ง 498 ตัว — เป็น "สัญญาณการลงทุน
สำหรับวันนี้" (ต่างจาก Phase 3 ที่ทำนายอดีตเพื่อวัดความแม่นยำ)

Input:
  sp500_clean_v2.pkl           — train_df (สำหรับสร้าง LSTM sequence
                                  history 2 ปีล่าสุดของแต่ละ ticker)
  sp500_predict_ready_v2.pkl   — predict_df (ข้อมูลปี 2026, scaled)
  rf_models.pkl, xgb_models.pkl, lstm_models.pkl, ensemble_models.pkl
  sp500_financials.xlsx        — sector/company mapping
  sp500_master_v2.xlsx         — valuation/dividend/risk metrics ปัจจุบัน

Output:
  sp500_predictions_2026.xlsx  — Master Screener Table
    Sheet "Predictions"  : ticker x (pred_return_1y/3y/5y x 4 models) + signal
    Sheet "Screener"     : รวม sector, valuation, risk metrics เข้าด้วยกัน
                            (พร้อมใช้กับ Phase 5B Screener UI)
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

CLEAN_FILE      = "sp500_clean_v2.pkl"
PREDICT_FILE    = "sp500_predict_ready_v2.pkl"
RF_MODEL_FILE   = "rf_models.pkl"
XGB_MODEL_FILE  = "xgb_models.pkl"
LSTM_MODEL_FILE = "lstm_models.pkl"
ENS_MODEL_FILE  = "ensemble_models.pkl"
FINANCIALS_FILE = "sp500_financials.xlsx"
MASTER_FILE     = "sp500_master_v2.xlsx"

OUTPUT_FILE     = "sp500_predictions_2026.xlsx"

PREDICT_YEAR = 2026


# ============================================================
# LOAD
# ============================================================
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_all():
    print("[1/5] Loading data & models...")
    clean   = load_pickle(CLEAN_FILE)
    predict = load_pickle(PREDICT_FILE)
    rf      = load_pickle(RF_MODEL_FILE)
    xgb     = load_pickle(XGB_MODEL_FILE)
    lstm    = load_pickle(LSTM_MODEL_FILE)
    ens     = load_pickle(ENS_MODEL_FILE)

    print(f"  Train df (history): {clean['train_df'].shape}")
    print(f"  Predict df (2026):  {predict['predict_df'].shape}")
    print(f"  Targets: {rf['targets']}")

    return clean, predict, rf, xgb, lstm, ens


# ============================================================
# RF / XGB PREDICTION (tabular — ใช้ predict_df ตรงๆ)
# ============================================================
def predict_tabular(predict_df: pd.DataFrame, model_bundle: dict,
                    targets: list, model_name: str) -> pd.DataFrame:
    print(f"\n  [{model_name}] Predicting...")
    out = predict_df[["ticker"]].copy()

    for target in targets:
        feats = model_bundle["per_target_features"][target]
        model = model_bundle["models"][target]

        missing = [f for f in feats if f not in predict_df.columns]
        if missing:
            print(f"    ⚠ {target}: missing {len(missing)} features "
                  f"(เติม 0): {missing[:5]}{'...' if len(missing)>5 else ''}")

        X = predict_df.reindex(columns=feats, fill_value=0).fillna(0).values
        out[f"pred_{target}"] = model.predict(X)
        print(f"    {target}: {len(feats)} features → "
              f"mean={out[f'pred_{target}'].mean():.2f}%, "
              f"std={out[f'pred_{target}'].std():.2f}%")

    return out


# ============================================================
# LSTM PREDICTION (sequence — ต้องใช้ history 2 ปีล่าสุด + ปี 2026)
# ============================================================
def build_predict_sequences(train_df: pd.DataFrame, predict_df: pd.DataFrame,
                            feature_cols: list, seq_len: int) -> tuple:
    """สำหรับแต่ละ ticker: หยิบ (seq_len-1) ปีล่าสุดจาก train_df
    + 1 row จาก predict_df (ปี 2026) มาต่อกันเป็น sequence

    คืนค่า: X (n, seq_len, n_features), tickers (list), skipped (list)
    ticker ที่มีประวัติไม่พอ (< seq_len-1 ปี) จะถูกข้าม"""

    train_sorted = train_df.sort_values(["ticker", "year"])
    X_list, ticker_list, skipped = [], [], []

    for _, prow in predict_df.iterrows():
        ticker = prow["ticker"]
        hist = train_sorted[train_sorted["ticker"] == ticker]

        if len(hist) < seq_len - 1:
            skipped.append(ticker)
            continue

        hist_recent = hist.tail(seq_len - 1)
        hist_feats  = hist_recent.reindex(columns=feature_cols, fill_value=0).fillna(0).values
        pred_feats  = prow.reindex(feature_cols).fillna(0).values.reshape(1, -1)

        seq = np.vstack([hist_feats, pred_feats])  # (seq_len, n_features)
        X_list.append(seq)
        ticker_list.append(ticker)

    if not X_list:
        return np.empty((0, seq_len, len(feature_cols))), [], skipped

    return np.stack(X_list), ticker_list, skipped


def predict_lstm(train_df: pd.DataFrame, predict_df: pd.DataFrame,
                model_bundle: dict, targets: list) -> pd.DataFrame:
    print(f"\n  [LSTM] Predicting...")
    seq_len = model_bundle["sequence_length"]
    out_rows = {}

    for target in targets:
        feats = model_bundle["per_target_features"][target]
        bundle = model_bundle["models"].get(target)

        if bundle is None:
            print(f"    ⚠ {target}: ไม่มีโมเดล (holdout ว่างตอนเทรน) — ข้าม")
            continue

        model  = bundle["model"]
        scaler = bundle["scaler"]

        missing = [f for f in feats if f not in train_df.columns or f not in predict_df.columns]
        if missing:
            print(f"    ⚠ {target}: missing {len(missing)} features (เติม 0)")

        X_seq, tickers, skipped = build_predict_sequences(train_df, predict_df, feats, seq_len)

        if skipped:
            print(f"    ⚠ {target}: ข้าม {len(skipped)} tickers "
                  f"(ประวัติ < {seq_len-1} ปี): {skipped[:5]}{'...' if len(skipped)>5 else ''}")

        if len(X_seq) == 0:
            continue

        X_flat = X_seq.reshape(X_seq.shape[0], -1)
        X_scaled = scaler.transform(X_flat)
        y_pred = model.predict(X_scaled)

        for t, p in zip(tickers, y_pred):
            out_rows.setdefault(t, {"ticker": t})[f"pred_{target}"] = p

        print(f"    {target}: {len(tickers)} tickers → "
              f"mean={np.mean(y_pred):.2f}%, std={np.std(y_pred):.2f}%")

    if not out_rows:
        return pd.DataFrame(columns=["ticker"] + [f"pred_{t}" for t in targets])

    return pd.DataFrame(list(out_rows.values()))


# ============================================================
# ENSEMBLE PREDICTION (stacking RF+XGB+LSTM predictions)
# ============================================================
def predict_ensemble(rf_pred: pd.DataFrame, xgb_pred: pd.DataFrame,
                     lstm_pred: pd.DataFrame, model_bundle: dict,
                     targets: list) -> pd.DataFrame:
    print(f"\n  [Ensemble] Predicting...")
    base_models = model_bundle["base_models"]
    base_cols   = model_bundle["base_cols"]

    pred_map = {"RF": rf_pred, "XGB": xgb_pred, "LSTM": lstm_pred}

    out = None
    for target in targets:
        meta = model_bundle["meta_models"].get(target)
        if meta is None:
            print(f"    ⚠ {target}: ไม่มี meta-model — ข้าม")
            continue

        merged = None
        for m in base_models:
            base_df = pred_map.get(m)
            col = f"pred_{target}"
            if base_df is None or base_df.empty or col not in base_df.columns:
                print(f"    ⚠ {target}: {m} ไม่มี prediction — ข้าม target นี้ทั้งหมด")
                merged = None
                break
            sub = base_df[["ticker", col]].rename(columns={col: f"pred_{m}"})
            merged = sub if merged is None else merged.merge(sub, on="ticker", how="inner")

        if merged is None or merged.empty:
            continue

        X = merged[base_cols].fillna(0).values
        merged[f"pred_{target}"] = meta.predict(X)
        result = merged[["ticker", f"pred_{target}"]]

        out = result if out is None else out.merge(result, on="ticker", how="outer")

        print(f"    {target}: {len(merged)} tickers → "
              f"mean={result[f'pred_{target}'].mean():.2f}%, "
              f"std={result[f'pred_{target}'].std():.2f}%")

    return out if out is not None else pd.DataFrame(columns=["ticker"])


# ============================================================
# SIGNAL (LONG/SHORT/NEUTRAL บน predicted return ปัจจุบัน)
# ============================================================
def add_signals(df: pd.DataFrame, targets: list,
               long_pct: float = 0.25, short_pct: float = 0.25) -> pd.DataFrame:
    df = df.copy()
    for target in targets:
        col = f"pred_{target}"
        if col not in df.columns:
            continue
        n = df[col].notna().sum()
        n_long  = max(1, int(n * long_pct))
        n_short = max(1, int(n * short_pct))

        rank_desc = df[col].rank(ascending=False, method="first")
        sig_col = f"signal_{target}"
        df[sig_col] = "NEUTRAL"
        df.loc[rank_desc <= n_long, sig_col] = "LONG"
        df.loc[rank_desc > (n - n_short), sig_col] = "SHORT"
    return df


# ============================================================
# BUILD SCREENER TABLE (merge sector/valuation/risk)
# ============================================================
def build_screener_table(predictions: pd.DataFrame) -> pd.DataFrame:
    print("\n[5/5] Building Screener table (merge sector/valuation/risk)...")

    # sector/company
    fin = pd.read_excel(FINANCIALS_FILE, sheet_name="Summary")[["Ticker", "Company", "Sector"]]
    fin.columns = ["ticker", "company", "sector"]

    # valuation/risk metrics ปีล่าสุด
    latest = pd.read_excel(MASTER_FILE, sheet_name="Latest (Predict)")

    risk_cols = ["ticker", "price_close", "market_cap_M", "pe_trailing", "pe_forward",
                 "pb_ratio", "ps_ratio", "dividend_yield_actual_pct", "beta",
                 "monthly_volatility_pct", "max_drawdown_pct", "monthly_return_avg_pct",
                 "ROE", "ROIC", "ROA", "Revenue Growth YoY", "Current Ratio",
                 "Debt / Equity", "ipo_year"]
    risk_cols = [c for c in risk_cols if c in latest.columns]
    latest_sub = latest[risk_cols]

    screener = predictions.merge(fin, on="ticker", how="left")
    screener = screener.merge(latest_sub, on="ticker", how="left")

    # จัดลำดับ columns: meta -> predictions -> risk/valuation
    meta_cols = ["ticker", "company", "sector"]
    pred_cols = [c for c in screener.columns if c.startswith("pred_") or c.startswith("signal_")]
    other_cols = [c for c in screener.columns if c not in meta_cols + pred_cols]
    screener = screener[meta_cols + pred_cols + other_cols]

    print(f"  Screener table: {screener.shape}")
    return screener


# ============================================================
# EXPORT
# ============================================================
def autofit_columns(ws, df, max_width=40):
    from openpyxl.utils import get_column_letter
    for i, col in enumerate(df.columns, 1):
        max_len = max(
            len(str(col)),
            df[col].apply(lambda x: len(str(x))).max() if len(df) > 0 else 0
        )
        ws.column_dimensions[get_column_letter(i)].width = min(max_len + 2, max_width)


def export(predictions: pd.DataFrame, screener: pd.DataFrame) -> None:
    print(f"\nExport → {OUTPUT_FILE}")
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as w:
        predictions.to_excel(w, sheet_name="Predictions", index=False)
        autofit_columns(w.sheets["Predictions"], predictions)

        screener.to_excel(w, sheet_name="Screener", index=False)
        autofit_columns(w.sheets["Screener"], screener)
    print(f"  ✅ {OUTPUT_FILE}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 65)
    print(f"  Phase 5A — Prediction Engine (ปี {PREDICT_YEAR})")
    print("=" * 65)

    clean, predict, rf, xgb, lstm, ens = load_all()
    train_df   = clean["train_df"]
    predict_df = predict["predict_df"]
    targets    = rf["targets"]

    print(f"\n[2/5] Tickers to predict: {predict_df['ticker'].nunique()}")

    # ── RF / XGB ──────────────────────────────────────────────
    print("\n[3/5] Tabular models (RF, XGB)...")
    rf_pred  = predict_tabular(predict_df, rf,  targets, "RF")
    xgb_pred = predict_tabular(predict_df, xgb, targets, "XGB")

    # ── LSTM ──────────────────────────────────────────────────
    print("\n[4/5] Sequence model (LSTM/MLP)...")
    lstm_pred = predict_lstm(train_df, predict_df, lstm, targets)

    # ── Ensemble ──────────────────────────────────────────────
    ens_pred = predict_ensemble(rf_pred, xgb_pred, lstm_pred, ens, targets)

    # ── Combine all model predictions into one table ─────────
    all_preds = predict_df[["ticker"]].copy()
    for name, df, suffix in [("RF", rf_pred, "RF"), ("XGB", xgb_pred, "XGB"),
                             ("LSTM", lstm_pred, "LSTM"), ("Ensemble", ens_pred, "")]:
        if df is None or df.empty:
            continue
        rename = {f"pred_{t}": (f"pred_{t}_{suffix}" if suffix else f"pred_{t}")
                  for t in targets}
        all_preds = all_preds.merge(df.rename(columns=rename), on="ticker", how="left")

    # signal โดยใช้ ensemble prediction ของแต่ละ target (pred_{target} ไม่มี suffix)
    ens_only = predict_df[["ticker"]].copy()
    for target in targets:
        col = f"pred_{target}"
        if ens_pred is not None and col in ens_pred.columns:
            ens_only = ens_only.merge(ens_pred[["ticker", col]], on="ticker", how="left")
    ens_only = add_signals(ens_only, targets)
    sig_cols = [c for c in ens_only.columns if c.startswith("signal_")]
    if sig_cols:
        all_preds = all_preds.merge(ens_only[["ticker"] + sig_cols], on="ticker", how="left")

    screener = build_screener_table(all_preds)

    export(all_preds, screener)

    # ── Summary ──────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("สรุป Phase 5A:")
    print(f"  Tickers predicted: {all_preds['ticker'].nunique()}")
    for target in targets:
        for suffix in ["RF", "XGB", "LSTM", ""]:
            col = f"pred_{target}_{suffix}" if suffix else f"pred_{target}"
            if col in all_preds.columns:
                n_valid = all_preds[col].notna().sum()
                print(f"  {col}: {n_valid} tickers")
    print(f"\n  Output: {OUTPUT_FILE}")
    print(f"    Sheet 'Predictions' — pred_return x 4 models + signals")
    print(f"    Sheet 'Screener'    — predictions + sector/valuation/risk")


if __name__ == "__main__":
    main()
 