# Handles news loading, Phi-3 sentiment scoring, ranking/allocation, and plan explanation

import json
from math import floor
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Keep the loaded model and tokenizer cached so we don't reload them every run
llm_model = None
llm_tokenizer = None

def get_llm(status_callback=None):
    global llm_model, llm_tokenizer
    if llm_model is not None and llm_tokenizer is not None:
        return llm_model, llm_tokenizer

    if status_callback:
        status_callback("Loading local LLM (Qwen2.5-1.5B-Instruct)...")

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float16
    else:
        device = "cpu"
        dtype = torch.float32

    llm_tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
    ).to(device)
    llm_model.eval()
    return llm_model, llm_tokenizer


def query_llm(messages, max_tokens=256, status_callback=None):
    model, tokenizer = get_llm(status_callback)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_news(file_path):
    # Supports CSV or JSON files with symbol and headline columns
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
    # Try to grab the JSON object from the LLM response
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

    # Fallback if the model didn't give clean JSON
    clean_text = " ".join(reply_text.split())
    return 0.0, clean_text[:120] if clean_text else "Could not parse sentiment."


def score_stock_news(symbol, headlines, status_callback=None):
    if not headlines:
        return 0.0, "No headlines found for this ticker."

    headline_text = "\n".join(f"- {h}" for h in headlines[:10])
    system_msg = (
        "You read stock headlines and rate overall sentiment. "
        "Reply with ONLY a JSON object like {\"score\": 0.4, \"reason\": \"one short sentence\"}. "
        "Score must be between -1.0 (very bad news) and 1.0 (very good news). "
        "Do not make up stock prices or dates."
    )
    user_msg = f"Stock: {symbol}\nRecent Headlines:\n{headline_text}"

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    reply = query_llm(messages, max_tokens=120, status_callback=status_callback)
    score, reason = parse_sentiment_response(reply)
    return score, reason


def build_ranked_portfolio(
    candidates, news_df, use_llm, sentiment_weight, top_n, cash, fee, status_callback=None
):
    df = candidates.copy()

    # Group headlines by stock symbol
    news_lookup = {}
    if news_df is not None and not news_df.empty:
        for symbol, group in news_df.groupby("symbol"):
            news_lookup[symbol] = group["headline"].tolist()

    scores = []
    reasons = []
    # Only run the LLM on the top candidates so CPU runs don't take forever
    max_to_score = max(top_n * 2, 8)

    for i, row in df.iterrows():
        symbol = row["symbol"]
        if use_llm and i < max_to_score:
            if status_callback:
                status_callback(f"Scoring headlines for {symbol} ({i + 1}/{min(len(df), max_to_score)})...")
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
    explanation = query_llm(messages, max_tokens=280, status_callback=status_callback)
    return explanation, raw_prompt
