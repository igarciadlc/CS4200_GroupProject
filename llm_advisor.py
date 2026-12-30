# Handles news loading, local Qwen2.5-1.5B-Instruct sentiment scoring,
# portfolio ranking/allocation, and plain-English trade plan explanations.

import json
from math import floor
import threading
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Thread-safe cache so the model and tokenizer are only loaded once per session
_llm_lock = threading.Lock()
_llm_model = None
_llm_tokenizer = None


def get_llm(model_name=DEFAULT_MODEL_NAME, status_callback=None):
    """Lazily load and cache the local LLM in a thread-safe way."""
    global _llm_model, _llm_tokenizer

    if _llm_model is not None and _llm_tokenizer is not None:
        return _llm_model, _llm_tokenizer

    with _llm_lock:
        if _llm_model is not None and _llm_tokenizer is not None:
            return _llm_model, _llm_tokenizer

        if status_callback:
            status_callback(f"Loading local LLM ({model_name})... first run may take a moment.")

        if torch.cuda.is_available():
            device = "cuda"
            dtype = torch.float16
        elif torch.backends.mps.is_available():
            device = "mps"
            dtype = torch.float16
        else:
            device = "cpu"
            dtype = torch.float32

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            ).to(device)
        except Exception:
            # Fallback if accelerate isn't installed
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
            ).to(device)

        model.eval()
        _llm_tokenizer = tokenizer
        _llm_model = model
        return _llm_model, _llm_tokenizer


def query_llm(messages, max_tokens=256, status_callback=None):
    model, tokenizer = get_llm(status_callback=status_callback)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_news(file_path):
    """Load and validate a CSV or JSON news file containing symbol and headline columns."""
    if file_path.lower().endswith(".json"):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            rows = []
            for symbol, items in data.items():
                if not isinstance(items, list):
                    items = [items]
                for item in items:
                    if isinstance(item, dict):
                        text = item.get("headline") or item.get("title", "")
                        rows.append({"symbol": symbol, "headline": text})
                    else:
                        rows.append({"symbol": symbol, "headline": str(item)})
            df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame(data)
    else:
        df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip().str.lower()
    if "title" in df.columns and "headline" not in df.columns:
        df = df.rename(columns={"title": "headline"})

    if "symbol" not in df.columns or "headline" not in df.columns:
        raise ValueError("News file needs 'symbol' and 'headline' columns.")

    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df["headline"] = df["headline"].astype(str).str.strip()
    df = df[(df["symbol"] != "") & (df["headline"] != "")].reset_index(drop=True)

    if df.empty:
        raise ValueError("News file has no valid rows.")
    return df


def parse_sentiment_response(reply_text):
    """Extract a clamped [-1.0, 1.0] sentiment score and short reason from LLM JSON output."""
    start = reply_text.find("{")
    end = reply_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(reply_text[start : end + 1])
            score = float(parsed.get("score", 0.0))
            score = max(-1.0, min(1.0, score))
            reason = str(parsed.get("reason", "")).strip().splitlines()[0]
            if reason:
                return score, reason
        except Exception:
            pass

    clean_text = " ".join(reply_text.split())
    return 0.0, clean_text[:120] if clean_text else "Could not parse sentiment."


def score_stock_news(symbol, headlines, status_callback=None):
    if not headlines:
        return 0.0, "No headlines found for this ticker."

    headline_text = "\n".join(f"- {h}" for h in headlines[:10])
    system_msg = (
        "You read stock headlines and rate overall sentiment. "
        'Reply with ONLY a JSON object like {"score": 0.4, "reason": "one short sentence"}. '
        "Score must be between -1.0 (very bad news) and 1.0 (very good news). "
        "Do not make up stock prices or dates."
    )
    user_msg = f"Stock: {symbol}\nRecent Headlines:\n{headline_text}"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    try:
        reply = query_llm(messages, max_tokens=120, status_callback=status_callback)
        return parse_sentiment_response(reply)
    except Exception as exc:
        return 0.0, f"LLM scoring skipped ({type(exc).__name__})"


def build_ranked_portfolio(
    candidates, news_df, use_llm, sentiment_weight, top_n, cash, fee, status_callback=None
):
    # Ensure we score the actual top predicted candidates regardless of incoming index order
    df = candidates.copy().sort_values(
        ["predicted_return", "symbol"], ascending=[False, True]
    ).reset_index(drop=True)

    news_lookup = {}
    if news_df is not None and not news_df.empty:
        for symbol, group in news_df.groupby("symbol"):
            news_lookup[symbol] = group["headline"].tolist()

    scores = []
    reasons = []
    # Cap LLM scoring to top candidates so CPU/MPS runs stay responsive
    max_to_score = max(top_n * 2, 8)
    total_to_score = min(len(df), max_to_score)

    for i, row in df.iterrows():
        symbol = row["symbol"]
        if use_llm and i < max_to_score:
            if status_callback:
                status_callback(f"Scoring headlines for {symbol} ({i + 1}/{total_to_score})...")
            score, reason = score_stock_news(symbol, news_lookup.get(symbol, []), status_callback)
        elif not use_llm:
            score, reason = 0.0, "LLM turned off"
        else:
            score, reason = 0.0, "Skipped (lower rank)"

        scores.append(score)
        reasons.append(reason)

    df["sentiment_score"] = scores
    df["sentiment_reason"] = reasons

    # Combine predicted return and sentiment into one ranking score
    df["final_score"] = df["predicted_return"] + (sentiment_weight * 0.05 * df["sentiment_score"])
    df = df.sort_values(["final_score", "symbol"], ascending=[False, True]).reset_index(drop=True)

    # Pick top N stocks with positive final scores and split cash proportionally
    top_picks = df.head(top_n)
    good_picks = top_picks[top_picks["final_score"] > 0]

    target_shares = {sym: 0 for sym in df["symbol"]}
    spent_cash = {sym: 0.0 for sym in df["symbol"]}

    if not good_picks.empty and cash > 0:
        usable_cash = max(0.0, cash - (len(good_picks) * fee))
        total_score = good_picks["final_score"].sum()

        for _, row in good_picks.iterrows():
            sym = row["symbol"]
            share_of_budget = row["final_score"] / total_score
            budget = usable_cash * share_of_budget
            num_shares = floor(budget / row["reference_price"])
            target_shares[sym] = int(num_shares)
            spent_cash[sym] = round(num_shares * row["reference_price"], 2)

    df["target_shares"] = df["symbol"].map(target_shares)
    df["allocated_dollars"] = df["symbol"].map(spent_cash)
    return df


def explain_trade_plan(plan_text, status_callback=None):
    system_msg = (
        "You explain stock trading plans in simple, clear English. "
        "Only use the exact tickers, share counts, prices, and fees provided below. "
        "Do not do any math or invent new numbers."
    )
    user_msg = (
        "Write one readable paragraph explaining why these stocks were chosen and what trades the plan makes:\n\n"
        + plan_text
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    raw_prompt = f"SYSTEM:\n{system_msg}\n\nUSER:\n{user_msg}"
    try:
        explanation = query_llm(messages, max_tokens=280, status_callback=status_callback)
    except Exception as exc:
        explanation = f"Could not generate explanation ({type(exc).__name__}: {exc})."
    return explanation, raw_prompt
