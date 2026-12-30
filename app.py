# Main GUI: connects data loading, neural network, LLM sentiment, and BFS trade planner

from collections import deque
from enum import Enum
from math import floor
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from data import load_prices
from pipeline import Config, run_pipeline
from llm_advisor import load_news, build_ranked_portfolio, explain_trade_plan


# --- Trade Planner classes & BFS search ---

class Portfolio:
    def __init__(self, cash, shares):
        if cash < 0:
            raise ValueError("Cash cannot be negative.")
        self.cash = cash
        self.shares = {}
        for symbol, quantity in shares.items():
            symbol = symbol.strip().upper()
            if quantity < 0:
                raise ValueError("Share quantity cannot be negative.")
            if quantity > 0:
                self.shares[symbol] = quantity


class Stock:
    def __init__(self, symbol, price_per_share, buy_allowed=True):
        if not symbol or not symbol.strip():
            raise ValueError("Stock symbol cannot be blank.")
        if price_per_share <= 0:
            raise ValueError("Price per share must be greater than zero.")
        self.symbol = symbol.strip().upper()
        self.price_per_share = price_per_share
        self.buy_allowed = buy_allowed


class TradeType(Enum):
    BUY = "BUY"
    SELL = "SELL"


class Trade:
    ALLOWED_QUANTITIES = {1, 10, 100}

    def __init__(self, trade_type, symbol, quantity, price_per_share, fee):
        self.trade_type = trade_type
        self.symbol = symbol.strip().upper()
        self.quantity = quantity
        self.price_per_share = price_per_share
        self.fee = fee

    def __str__(self):
        return (
            f"{self.trade_type.value} {self.quantity} shares of {self.symbol} "
            f"at ${self.price_per_share:.2f} (fee: ${self.fee:.2f})"
        )


class SearchResult:
    def __init__(self, found, trades=None, message=""):
        self.found = found
        self.trades = trades or []
        self.message = message


def legal_next_trades(portfolio, stocks, fee, lot_sizes=(1, 10, 100)):
    options = []
    for symbol, stock in stocks.items():
        symbol = symbol.upper()
        owned = portfolio.shares.get(symbol, 0)

        for quantity in lot_sizes:
            if owned >= quantity:
                new_cash = portfolio.cash + quantity * stock.price_per_share - fee
                if new_cash >= 0:
                    new_shares = dict(portfolio.shares)
                    new_shares[symbol] = owned - quantity
                    options.append((
                        Portfolio(new_cash, new_shares),
                        Trade(TradeType.SELL, symbol, quantity, stock.price_per_share, fee),
                    ))

            cost = quantity * stock.price_per_share + fee
            if stock.buy_allowed and portfolio.cash >= cost:
                new_shares = dict(portfolio.shares)
                new_shares[symbol] = owned + quantity
                options.append((
                    Portfolio(portfolio.cash - cost, new_shares),
                    Trade(TradeType.BUY, symbol, quantity, stock.price_per_share, fee),
                ))
    return options


def is_goal(portfolio, target_holdings, tolerance_percent=0):
    targets = {s.strip().upper(): q for s, q in target_holdings.items()}
    symbols = set(portfolio.shares) | set(targets)
    for symbol in symbols:
        held = portfolio.shares.get(symbol, 0)
        target = targets.get(symbol, 0)
        allowed_diff = floor(target * tolerance_percent / 100)
        if abs(held - target) > allowed_diff:
            return False
    return True


def find_plan(start, target_holdings, stocks, fee, lot_sizes=(1, 10, 100), tolerance_percent=0, max_nodes=10_000):
    targets = {s.strip().upper(): q for s, q in target_holdings.items()}
    symbols = sorted(set(start.shares) | set(targets))
    stocks = {s.upper(): st for s, st in stocks.items()}

    def key(portfolio):
        return tuple(portfolio.shares.get(symbol, 0) for symbol in symbols)

    start_key = key(start)
    queue = deque([start])
    visited = {start_key}
    parent = {start_key: (None, None)}
    expanded = 0

    if is_goal(start, targets, tolerance_percent):
        return SearchResult(True, [], "Already at the goal.")

    while queue and expanded < max_nodes:
        current = queue.popleft()
        expanded += 1

        for next_portfolio, trade in legal_next_trades(current, stocks, fee, lot_sizes):
            next_key = key(next_portfolio)
            if next_key in visited:
                continue

            visited.add(next_key)
            parent[next_key] = (key(current), trade)

            if is_goal(next_portfolio, targets, tolerance_percent):
                trades = []
                cursor = next_key
                while parent[cursor][0] is not None:
                    prev_key, prev_trade = parent[cursor]
                    trades.append(prev_trade)
                    cursor = prev_key
                trades.reverse()
                return SearchResult(True, trades, "Plan found.")

            queue.append(next_portfolio)

    if queue:
        return SearchResult(False, [], "Search reached its node limit.")
    return SearchResult(False, [], "No legal plan found.")


# --- Helper to build scrollable text widgets ---

def make_scrollable_text(parent):
    frame = ttk.Frame(parent)
    frame.pack(fill="both", expand=True)
    text = tk.Text(frame, wrap="word", padx=8, pady=6)
    scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
    text.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right", fill="y")
    text.pack(side="left", fill="both", expand=True)
    return text


# --- Global state ---
prices_df = None
news_df = None


def set_status(msg):
    root.after(0, lambda m=msg: status_var.set(m))


def set_running(is_running):
    def _update():
        if is_running:
            run_btn.config(state="disabled")
            progress.start(12)
        else:
            progress.stop()
            run_btn.config(state="normal")
    root.after(0, _update)


def load_prices_clicked():
    global prices_df
    path = filedialog.askopenfilename(
        title="Select Price History CSV",
        filetypes=[("CSV files", "*.csv")],
    )
    if not path:
        return
    try:
        prices_df = load_prices(path)
        prices_file_var.set(os.path.basename(path))
        set_status(f"Loaded {len(prices_df)} price rows ({prices_df['symbol'].nunique()} stocks).")
    except Exception as error:
        messagebox.showerror("Error loading prices", str(error))


def load_news_clicked():
    global news_df
    path = filedialog.askopenfilename(
        title="Select News CSV or JSON",
        filetypes=[("CSV or JSON", "*.csv *.json")],
    )
    if not path:
        return
    try:
        news_df = load_news(path)
        news_file_var.set(os.path.basename(path))
        set_status(f"Loaded {len(news_df)} headlines ({news_df['symbol'].nunique()} stocks).")
    except Exception as error:
        messagebox.showerror("Error loading news", str(error))


def parse_and_validate_inputs():
    hidden_layers = tuple(int(x.strip()) for x in hidden_var.get().split(",") if x.strip())
    if not hidden_layers or any(h <= 0 for h in hidden_layers):
        raise ValueError("Hidden layers must be positive integers separated by commas (e.g., 32,16).")

    lr = float(lr_var.get())
    epochs = int(epochs_var.get())
    sent_weight = float(weight_var.get())
    top_n = int(top_n_var.get())
    cash = float(cash_var.get())
    fee = float(fee_var.get())
    tolerance = float(tol_var.get())

    if lr <= 0 or epochs < 1:
        raise ValueError("Learning rate must be > 0 and epochs must be >= 1.")
    if top_n < 1 or cash < 0 or fee < 0 or tolerance < 0:
        raise ValueError("Top N must be >= 1, and cash/fee/tolerance cannot be negative.")

    cfg = Config(
        validation_start=val_start_var.get().strip(),
        test_start=test_start_var.get().strip(),
        hidden=hidden_layers,
        learning_rate=lr,
        epochs=epochs,
    )
    return cfg, sent_weight, top_n, cash, fee, tolerance, llm_on_var.get(), explain_on_var.get()


def run_clicked():
    if prices_df is None:
        messagebox.showwarning("Missing prices", "Load a price history CSV first.")
        return
    try:
        params = parse_and_validate_inputs()
    except ValueError as error:
        messagebox.showerror("Invalid input", str(error))
        return

    set_running(True)
    t = threading.Thread(target=run_pipeline_worker, args=(params,), daemon=True)
    t.start()


def run_pipeline_worker(params):
    try:
        cfg, sent_weight, top_n, cash, fee, tolerance, use_llm, do_explain = params

        # Stages 1-6: features, splits, normalization, neural net, evaluation
        set_status("Running ML pipeline (Stages 1-6)...")
        ml_out = run_pipeline(prices_df, config=cfg)
        report = ml_out["report"]

        # Stages 7-8: sentiment scoring, final score ranking, cash allocation
        ranked_df = build_ranked_portfolio(
            candidates=ml_out["candidates"],
            news_df=news_df,
            use_llm=use_llm,
            sentiment_weight=sent_weight,
            top_n=top_n,
            cash=cash,
            fee=fee,
            status_callback=set_status,
        )

        # Stage 9: BFS trade planner
        set_status("Running BFS trade planner (Stage 9)...")
        stocks = {}
        goal_shares = {}
        for _, row in ranked_df.iterrows():
            shares = int(row["target_shares"])
            if shares > 0:
                sym = row["symbol"]
                stocks[sym] = Stock(sym, float(row["reference_price"]), buy_allowed=True)
                goal_shares[sym] = shares

        start_portfolio = Portfolio(cash, {})
        plan_res = find_plan(start_portfolio, goal_shares, stocks, fee=fee, tolerance_percent=tolerance)

        lines = [
            f"Planner result: {plan_res.message}",
            f"Starting cash: ${cash:.2f} | Fee per trade: ${fee:.2f} | Tolerance: {tolerance}%",
            "\nGoal Portfolio:",
        ]
        for _, row in ranked_df[ranked_df["target_shares"] > 0].iterrows():
            lines.append(
                f"  {row['symbol']}: {int(row['target_shares'])} shares @ ${row['reference_price']:.2f} "
                f"(pred return: {row['predicted_return']:+.2%}, sentiment: {row['sentiment_score']:+.2f}, "
                f"final score: {row['final_score']:+.4f}) -> {row['sentiment_reason']}"
            )

        lines.append("\nTrade Sequence:")
        ending_cash = cash
        for idx, trade in enumerate(plan_res.trades, start=1):
            lines.append(f"  {idx}. {trade}")
            val = trade.quantity * trade.price_per_share
            if trade.trade_type == TradeType.BUY:
                ending_cash -= val + trade.fee
            else:
                ending_cash += val - trade.fee

        total_fees = sum(t.fee for t in plan_res.trades)
        lines.append(f"\nTotal trades: {len(plan_res.trades)}")
        lines.append(f"Total fees: ${total_fees:.2f}")
        lines.append(f"Cash remaining: ${ending_cash:.2f}")
        plan_summary = "\n".join(lines)

        # Stage 10: optional plain-English plan explanation
        explanation = "Explanation skipped (LLM off or unchecked)."
        raw_prompt = ""
        if use_llm and do_explain:
            set_status("Writing plain-English explanation (Stage 10)...")
            explanation, raw_prompt = explain_trade_plan(plan_summary, status_callback=set_status)

        root.after(
            0,
            lambda: show_results(report, ml_out["history"], ranked_df, plan_summary, explanation, raw_prompt),
        )
        set_status("Finished all stages.")
    except Exception as error:
        err_msg = str(error)
        root.after(0, lambda m=err_msg: messagebox.showerror("Error", m))
        set_status(f"Error: {err_msg}")
    finally:
        set_running(False)


def show_results(report, history_df, ranked_df, plan_summary, explanation, raw_prompt):
    # Tab 1: Data & normalization
    data_box.delete("1.0", tk.END)
    data_box.insert(tk.END, "=== Stage 1: Data Info ===\n")
    data_box.insert(tk.END, f"Prices: {report['source_rows']} rows, {report['stocks']} stocks ({report['source_start']} to {report['source_end']})\n")
    if news_df is not None:
        data_box.insert(tk.END, f"News: {len(news_df)} headlines across {news_df['symbol'].nunique()} stocks\n\n")
    else:
        data_box.insert(tk.END, "News: None loaded\n\n")

    data_box.insert(tk.END, f"=== Stages 2 & 3: Features & Splits (Horizon = {report['horizon_sessions']} days) ===\n")
    data_box.insert(tk.END, f"Features: {', '.join(report['features'])}\n")
    data_box.insert(tk.END, f"Audit: {report['audit']}\n")
    for s in report["splits"]:
        data_box.insert(tk.END, f"  {s['partition']}: {s['rows']} rows ({s['start']} to {s['end']})\n")

    data_box.insert(tk.END, "\n=== Stage 4: Training Normalization ===\n")
    for item in report["normalization"]:
        data_box.insert(tk.END, f"  {item['feature']:<18} mean = {item['training_mean']:+.5f}, std = {item['training_std']:.5f}\n")

    # Tab 2: NN loss & evaluation
    ml_box.delete("1.0", tk.END)
    ml_box.insert(tk.END, f"=== Stage 5: Training & Validation Loss (Best Epoch: {report['best_epoch']}) ===\n")
    step = max(1, len(history_df) // 10)
    for _, row in history_df.iterrows():
        ep = int(row["epoch"])
        if ep == 1 or ep == len(history_df) or ep % step == 0:
            ml_box.insert(tk.END, f"  Epoch {ep:>3}: train MSE = {row['train_mse']:.6f} | val MSE = {row['validation_mse']:.6f}\n")

    ml_box.insert(tk.END, "\n=== Stage 6: Test Set Evaluation ===\n")
    ml_box.insert(tk.END, f"{'Model':<34} {'MAE':>10} {'RMSE':>10} {'Dir Acc':>10}\n")
    ml_box.insert(tk.END, "-" * 66 + "\n")
    for m in report["metrics"]:
        mae = f"{m['mae']:.5f}" if m["mae"] is not None else "-"
        rmse = f"{m['rmse']:.5f}" if m["rmse"] is not None else "-"
        acc = f"{m['directional_accuracy']:.2%}"
        ml_box.insert(tk.END, f"{m['model']:<34} {mae:>10} {rmse:>10} {acc:>10}\n")

    # Tab 3: Sentiment & ranking table
    for row_id in rank_table.get_children():
        rank_table.delete(row_id)
    for _, r in ranked_df.iterrows():
        rank_table.insert("", "end", values=(
            r["symbol"],
            f"{r['reference_price']:.2f}",
            f"{r['predicted_return']:+.2%}",
            f"{r['sentiment_score']:+.2f}",
            f"{r['final_score']:+.4f}",
            int(r["target_shares"]),
            f"{r['allocated_dollars']:.2f}",
            r["sentiment_reason"],
        ))

    # Tab 4: BFS trade plan
    plan_box.delete("1.0", tk.END)
    plan_box.insert(tk.END, plan_summary)

    # Tab 5: LLM explanation + raw prompt
    explain_box.delete("1.0", tk.END)
    explain_box.insert(tk.END, explanation)
    prompt_box.delete("1.0", tk.END)
    prompt_box.insert(tk.END, raw_prompt)


# --- Tkinter GUI layout ---
root = tk.Tk()
root.title("CS 4200 - Stock Predictor & Trade Planner")
root.geometry("1120x820")

style = ttk.Style(root)
if "clam" in style.theme_names():
    style.theme_use("clam")

top_frame = ttk.Frame(root, padding=10)
top_frame.pack(fill="x")

prices_file_var = tk.StringVar(value="No file selected")
news_file_var = tk.StringVar(value="No file selected")
llm_on_var = tk.BooleanVar(value=True)
explain_on_var = tk.BooleanVar(value=True)

ttk.Button(top_frame, text="Load Price CSV", command=load_prices_clicked).grid(row=0, column=0, padx=4, pady=3, sticky="w")
ttk.Label(top_frame, textvariable=prices_file_var, width=24).grid(row=0, column=1, padx=4, sticky="w")

ttk.Button(top_frame, text="Load News CSV/JSON", command=load_news_clicked).grid(row=0, column=2, padx=4, pady=3, sticky="w")
ttk.Label(top_frame, textvariable=news_file_var, width=24).grid(row=0, column=3, padx=4, sticky="w")

ttk.Checkbutton(top_frame, text="Use LLM", variable=llm_on_var).grid(row=0, column=4, padx=8)
ttk.Checkbutton(top_frame, text="Explain Plan", variable=explain_on_var).grid(row=0, column=5, padx=8)

val_start_var = tk.StringVar(value="2022-01-03")
test_start_var = tk.StringVar(value="2022-07-01")
hidden_var = tk.StringVar(value="32,16")
lr_var = tk.StringVar(value="0.001")
epochs_var = tk.StringVar(value="60")

row1_inputs = [
    ("Val start", val_start_var, 11),
    ("Test start", test_start_var, 11),
    ("Hidden layers", hidden_var, 10),
    ("Learning rate", lr_var, 8),
    ("Epochs", epochs_var, 6),
]
for col, (label, var, width) in enumerate(row1_inputs):
    box = ttk.Frame(top_frame)
    box.grid(row=1, column=col, padx=4, pady=4, sticky="w")
    ttk.Label(box, text=label).pack(anchor="w")
    ttk.Entry(box, textvariable=var, width=width).pack(anchor="w")

weight_var = tk.StringVar(value="0.5")
top_n_var = tk.StringVar(value="3")
cash_var = tk.StringVar(value="5000.00")
fee_var = tk.StringVar(value="5.00")
tol_var = tk.StringVar(value="5")

row2_inputs = [
    ("Sentiment weight", weight_var, 8),
    ("Top N stocks", top_n_var, 6),
    ("Cash ($)", cash_var, 10),
    ("Fee ($)", fee_var, 6),
    ("Tolerance (%)", tol_var, 6),
]
for col, (label, var, width) in enumerate(row2_inputs):
    box = ttk.Frame(top_frame)
    box.grid(row=2, column=col, padx=4, pady=4, sticky="w")
    ttk.Label(box, text=label).pack(anchor="w")
    ttk.Entry(box, textvariable=var, width=width).pack(anchor="w")

run_btn = ttk.Button(top_frame, text="Run Pipeline", command=run_clicked)
run_btn.grid(row=2, column=5, padx=8, pady=4, sticky="e")

status_frame = ttk.Frame(root, padding=(12, 2))
status_frame.pack(fill="x")
status_var = tk.StringVar(value="Load a price CSV and news file to start.")
ttk.Label(status_frame, textvariable=status_var).pack(side="left", fill="x", expand=True)
progress = ttk.Progressbar(status_frame, mode="indeterminate", length=180)
progress.pack(side="right", padx=(8, 0))

notebook = ttk.Notebook(root)
notebook.pack(fill="both", expand=True, padx=10, pady=8)

tab1 = ttk.Frame(notebook, padding=8)
notebook.add(tab1, text="1-4: Data & Splits")
data_box = make_scrollable_text(tab1)

tab2 = ttk.Frame(notebook, padding=8)
notebook.add(tab2, text="5-6: NN & Evaluation")
ml_box = make_scrollable_text(tab2)

tab3 = ttk.Frame(notebook, padding=8)
notebook.add(tab3, text="7-8: Sentiment & Ranking")
table_frame = ttk.Frame(tab3)
table_frame.pack(fill="both", expand=True)
cols = ("symbol", "price", "pred", "sent", "score", "shares", "cash", "reason")
rank_table = ttk.Treeview(table_frame, columns=cols, show="headings", height=16)
headings = ("Ticker", "Price ($)", "Pred Return", "Sentiment", "Final Score", "Target Shares", "Allocated ($)", "Reason")
col_widths = (70, 80, 95, 80, 90, 95, 95, 420)
for c, h, w in zip(cols, headings, col_widths):
    rank_table.heading(c, text=h)
    rank_table.column(c, width=w, anchor="w" if c == "reason" else "center")
y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=rank_table.yview)
x_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=rank_table.xview)
rank_table.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
y_scroll.pack(side="right", fill="y")
x_scroll.pack(side="bottom", fill="x")
rank_table.pack(side="left", fill="both", expand=True)

tab4 = ttk.Frame(notebook, padding=8)
notebook.add(tab4, text="9: Trade Plan")
plan_box = make_scrollable_text(tab4)

tab5 = ttk.Frame(notebook, padding=8)
notebook.add(tab5, text="10: LLM Explanation")
pane = ttk.PanedWindow(tab5, orient="horizontal")
pane.pack(fill="both", expand=True)

left_frame = ttk.LabelFrame(pane, text="LLM Summary", padding=6)
right_frame = ttk.LabelFrame(pane, text="Raw Prompt Sent", padding=6)
pane.add(left_frame, weight=1)
pane.add(right_frame, weight=1)

explain_box = make_scrollable_text(left_frame)
prompt_box = make_scrollable_text(right_frame)

root.mainloop()
