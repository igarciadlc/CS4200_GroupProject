"""CS 4200 Unified End-to-End Portfolio Application (Stages 1-10)."""
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd

from data import load_prices
from pipeline import Config, run_pipeline
from llm_advisor import Phi3Advisor, load_news, rank_and_allocate
from PlannerGUI import Portfolio, Stock, TradeType, find_plan


class ProjectApp:
    def __init__(self, root):
        self.root = root
        self.root.title("CS 4200 - Neural Network + LLM Portfolio Planner")
        self.root.geometry("1120x820")

        self.prices_df = None
        self.news_df = None
        self.advisor = Phi3Advisor()

        self._build_controls()
        self._build_stage_tabs()

    def _build_controls(self):
        top = ttk.LabelFrame(self.root, text="Pipeline Controls & Hyperparameters", padding=10)
        top.pack(fill="x", padx=10, pady=6)

        # Row 0: Files & LLM Toggle
        self.prices_path_var = tk.StringVar(value="No price CSV loaded")
        self.news_path_var = tk.StringVar(value="No news file loaded")
        self.llm_enabled_var = tk.BooleanVar(value=True)
        self.explain_enabled_var = tk.BooleanVar(value=True)

        ttk.Button(top, text="1. Load Price CSV", command=self._load_prices).grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Label(top, textvariable=self.prices_path_var, width=28).grid(row=0, column=1, sticky="w", padx=4)

        ttk.Button(top, text="2. Load News CSV/JSON", command=self._load_news).grid(row=0, column=2, sticky="w", padx=4, pady=3)
        ttk.Label(top, textvariable=self.news_path_var, width=28).grid(row=0, column=3, sticky="w", padx=4)

        ttk.Checkbutton(top, text="Enable LLM (Phi-3)", variable=self.llm_enabled_var).grid(row=0, column=4, padx=8)
        ttk.Checkbutton(top, text="Generate Stage 10 Explanation", variable=self.explain_enabled_var).grid(row=0, column=5, padx=8)

        # Row 1: Split Dates & NN Hyperparameters
        self.val_start_var = tk.StringVar(value="2022-01-03")
        self.test_start_var = tk.StringVar(value="2022-07-01")
        self.hidden_var = tk.StringVar(value="32,16")
        self.lr_var = tk.StringVar(value="0.001")
        self.epochs_var = tk.StringVar(value="60")

        params_r1 = [
            ("Val Start:", self.val_start_var, 11),
            ("Test Start:", self.test_start_var, 11),
            ("Hidden Layers:", self.hidden_var, 10),
            ("Learning Rate:", self.lr_var, 8),
            ("Epochs:", self.epochs_var, 6),
        ]
        for col, (lbl, var, w) in enumerate(params_r1):
            f = ttk.Frame(top)
            f.grid(row=1, column=col, sticky="w", padx=4, pady=4)
            ttk.Label(f, text=lbl).pack(side="left")
            ttk.Entry(f, textvariable=var, width=w).pack(side="left", padx=3)

        # Row 2: Ranking, Portfolio & Run Button
        self.sent_weight_var = tk.StringVar(value="0.5")
        self.top_n_var = tk.StringVar(value="3")
        self.cash_var = tk.StringVar(value="5000.00")
        self.fee_var = tk.StringVar(value="5.00")
        self.tol_var = tk.StringVar(value="5")

        params_r2 = [
            ("Sentiment Weight:", self.sent_weight_var, 6),
            ("Top N Stocks:", self.top_n_var, 5),
            ("Cash ($):", self.cash_var, 10),
            ("Fee ($):", self.fee_var, 6),
            ("Tolerance (%):", self.tol_var, 5),
        ]
        for col, (lbl, var, w) in enumerate(params_r2):
            f = ttk.Frame(top)
            f.grid(row=2, column=col, sticky="w", padx=4, pady=4)
            ttk.Label(f, text=lbl).pack(side="left")
            ttk.Entry(f, textvariable=var, width=w).pack(side="left", padx=3)

        self.run_btn = ttk.Button(top, text="▶ Run Full Pipeline (Stages 1–10)", command=self._start_pipeline_thread)
        self.run_btn.grid(row=2, column=5, sticky="e", padx=6, pady=4)

        self.status_var = tk.StringVar(value="Ready. Load price history and news to begin.")
        ttk.Label(self.root, textvariable=self.status_var, foreground="#1f4e78").pack(fill="x", padx=12)

    def _build_stage_tabs(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=6)

        # Tab 1: Stages 1-4 (Data, Splits, Normalization)
        self.tab_data = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_data, text="Stages 1–4: Data & Normalization")
        self.data_text = tk.Text(self.tab_data, wrap="word")
        self.data_text.pack(fill="both", expand=True)

        # Tab 2: Stages 5-6 (Training Loss & Model Comparison)
        self.tab_ml = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_ml, text="Stages 5–6: Training & Evaluation")
        self.ml_text = tk.Text(self.tab_ml, wrap="word")
        self.ml_text.pack(fill="both", expand=True)

        # Tab 3: Stages 7-8 (Sentiment, Ranking & Allocation Table)
        self.tab_rank = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_rank, text="Stages 7–8: Sentiment & Allocation")
        cols = ("symbol", "price", "nn_ret", "sent_score", "final_score", "target_shares", "alloc_cash", "reason")
        self.rank_tree = ttk.Treeview(self.tab_rank, columns=cols, show="headings", height=18)
        headers = ("Ticker", "Price ($)", "NN Pred Ret", "Sentiment", "Final Score", "Target Shares", "Allocated ($)", "LLM Sentiment Reason")
        widths = (70, 80, 95, 80, 90, 95, 95, 420)
        for c, h, w in zip(cols, headers, widths):
            self.rank_tree.heading(c, text=h)
            self.rank_tree.column(c, width=w, anchor="w" if c == "reason" else "center")
        self.rank_tree.pack(fill="both", expand=True)

        # Tab 4: Stage 9 (BFS Trade Plan)
        self.tab_plan = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_plan, text="Stage 9: BFS Trade Plan")
        self.plan_text = tk.Text(self.tab_plan, wrap="word")
        self.plan_text.pack(fill="both", expand=True)

        # Tab 5: Stage 10 (LLM Explanation + Raw Prompt Side-by-Side)
        self.tab_explain = ttk.Frame(self.notebook, padding=8)
        self.notebook.add(self.tab_explain, text="Stage 10: LLM Explanation & Prompt")
        pane = ttk.PanedWindow(self.tab_explain, orient="horizontal")
        pane.pack(fill="both", expand=True)

        left_f = ttk.LabelFrame(pane, text="Plain-English LLM Explanation", padding=6)
        right_f = ttk.LabelFrame(pane, text="Raw Prompt Sent to LLM (Verification)", padding=6)
        pane.add(left_f, weight=1)
        pane.add(right_f, weight=1)

        self.explain_text = tk.Text(left_f, wrap="word")
        self.explain_text.pack(fill="both", expand=True)
        self.prompt_text = tk.Text(right_f, wrap="word")
        self.prompt_text.pack(fill="both", expand=True)

    def _set_status(self, msg):
        self.root.after(0, lambda: self.status_var.set(msg))

    def _load_prices(self):
        path = filedialog.askopenfilename(title="Select Price History CSV", filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            self.prices_df = load_prices(path)
            self.prices_path_var.set(path.split("/")[-1])
            self._set_status(f"Loaded {len(self.prices_df)} price rows across {self.prices_df['symbol'].nunique()} stocks.")
        except Exception as e:
            messagebox.showerror("Price Load Error", str(e))

    def _load_news(self):
        path = filedialog.askopenfilename(title="Select News CSV/JSON", filetypes=[("CSV/JSON", "*.csv *.json")])
        if not path:
            return
        try:
            self.news_df = load_news(path)
            self.news_path_var.set(path.split("/")[-1])
            self._set_status(f"Loaded {len(self.news_df)} headlines across {self.news_df['symbol'].nunique()} stocks.")
        except Exception as e:
            messagebox.showerror("News Load Error", str(e))

    def _start_pipeline_thread(self):
        if self.prices_df is None:
            messagebox.showwarning("Missing Data", "Load a price history CSV first.")
            return
        self.run_btn.config(state="disabled")
        threading.Thread(target=self._run_full_pipeline, daemon=True).start()

    def _run_full_pipeline(self):
        try:
            hidden = tuple(int(x.strip()) for x in self.hidden_var.get().split(",") if x.strip())
            cfg = Config(
                validation_start=self.val_start_var.get().strip(),
                test_start=self.test_start_var.get().strip(),
                hidden=hidden,
                learning_rate=float(self.lr_var.get()),
                epochs=int(self.epochs_var.get()),
            )
            sent_weight = float(self.sent_weight_var.get())
            top_n = int(self.top_n_var.get())
            cash = float(self.cash_var.get())
            fee = float(self.fee_var.get())
            tol = float(self.tol_var.get())
            llm_on = self.llm_enabled_var.get()
            explain_on = self.explain_enabled_var.get()

            # Stages 1-6: Features, Split, Normalization, NN Training & Evaluation
            self._set_status("Running Stages 1–6 (Features, Splits, Normalization, PyTorch NN)...")
            ml_out = run_pipeline(self.prices_df, config=cfg)
            report = ml_out["report"]

            # Stages 7-8: Sentiment Scoring, Ranking & Cash Allocation
            ranked_df = rank_and_allocate(
                candidates_df=ml_out["candidates"],
                news_df=self.news_df,
                advisor=self.advisor,
                llm_enabled=llm_on,
                sentiment_weight=sent_weight,
                top_n=top_n,
                available_cash=cash,
                fee_per_trade=fee,
                status_cb=self._set_status,
            )

            # Stage 9: Assignment 1 BFS Trade Planner (starting from 0 shares, available cash)
            self._set_status("Running Stage 9 (BFS Trade Planner)...")
            stocks = {
                row["symbol"]: Stock(row["symbol"], float(row["reference_price"]), buy_allowed=True)
                for _, row in ranked_df.iterrows()
                if row["target_shares"] > 0
            }
            target_holdings = {
                row["symbol"]: int(row["target_shares"])
                for _, row in ranked_df.iterrows()
                if row["target_shares"] > 0
            }
            start_portfolio = Portfolio(cash, {})
            plan_res = find_plan(start_portfolio, target_holdings, stocks, fee=fee, tolerance_percent=tol)

            # Build deterministic plan summary text for Stage 9 & Stage 10
            plan_lines = [
                f"Planner Status: {plan_res.message}",
                f"Starting Cash: ${cash:.2f} | Fee per Trade: ${fee:.2f} | Tolerance: {tol}%",
                "\nTarget Portfolio Picks:",
            ]
            for _, r in ranked_df[ranked_df["target_shares"] > 0].iterrows():
                plan_lines.append(
                    f"- {r['symbol']}: target {int(r['target_shares'])} shares @ ${r['reference_price']:.2f} "
                    f"(pred_return={r['predicted_return']:+.2%}, sentiment={r['sentiment_score']:+.2f}, "
                    f"final_score={r['final_score']:+.4f}) | Reason: {r['sentiment_reason']}"
                )
            plan_lines.append("\nTrade Sequence:")
            ending_cash = cash
            for i, tr in enumerate(plan_res.trades, 1):
                plan_lines.append(f"{i}. {tr}")
                cost = tr.quantity * tr.price_per_share
                ending_cash = ending_cash - cost - tr.fee if tr.trade_type == TradeType.BUY else ending_cash + cost - tr.fee
            total_fees = sum(t.fee for t in plan_res.trades)
            plan_lines.append(f"\nTotal Trades: {len(plan_res.trades)} | Total Fees: ${total_fees:.2f} | Ending Cash: ${ending_cash:.2f}")
            plan_summary = "\n".join(plan_lines)

            # Stage 10: Optional Plain-English Explanation
            explanation_text, raw_prompt_text = "Stage 10 skipped (LLM disabled or explanation unchecked).", ""
            if llm_on and explain_on:
                self._set_status("Running Stage 10 (LLM Plain-English Plan Explanation)...")
                explanation_text, raw_prompt_text = self.advisor.explain_plan(plan_summary, status_cb=self._set_status)

            self.root.after(0, lambda: self._render_results(report, ml_out["history"], ranked_df, plan_summary, explanation_text, raw_prompt_text))
            self._set_status("Pipeline complete across all stages.")
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Pipeline Error", str(e)))
            self._set_status(f"Error: {e}")
        finally:
            self.root.after(0, lambda: self.run_btn.config(state="normal"))

    def _render_results(self, report, history_df, ranked_df, plan_summary, explanation_text, raw_prompt_text):
        # Tab 1: Data & Normalization
        self.data_text.delete("1.0", tk.END)
        self.data_text.insert(tk.END, f"=== STAGE 1: DATA OVERVIEW ===\n")
        self.data_text.insert(tk.END, f"Prices: {report['source_rows']} rows, {report['stocks']} stocks ({report['source_start']} to {report['source_end']})\n")
        news_info = f"{len(self.news_df)} headlines across {self.news_df['symbol'].nunique()} stocks" if self.news_df is not None else "None loaded"
        self.data_text.insert(tk.END, f"News: {news_info}\n\n")

        self.data_text.insert(tk.END, f"=== STAGES 2–3: FEATURES & PURGED SPLITS (Horizon = {report['horizon_sessions']} sessions) ===\n")
        self.data_text.insert(tk.END, f"Features: {', '.join(report['features'])}\n")
        self.data_text.insert(tk.END, f"Audit: {report['audit']}\n")
        for s in report["splits"]:
            self.data_text.insert(tk.END, f"  - {s['partition'].upper()}: {s['rows']} rows ({s['start']} to {s['end']}, latest label {s['latest_label_end']})\n")

        self.data_text.insert(tk.END, f"\n=== STAGE 4: TRAINING NORMALIZATION STATS (StandardScaler) ===\n")
        for n in report["normalization"]:
            self.data_text.insert(tk.END, f"  - {n['feature']:<18} mean={n['training_mean']:+.6f}  std={n['training_std']:.6f}\n")

        # Tab 2: Training & Evaluation
        self.ml_text.delete("1.0", tk.END)
        self.ml_text.insert(tk.END, f"=== STAGE 5: NEURAL NETWORK TRAINING LOSS (Best Epoch: {report['best_epoch']}) ===\n")
        for _, row in history_df.iterrows():
            ep = int(row["epoch"])
            if ep == 1 or ep == len(history_df) or ep % max(1, len(history_df) // 10) == 0:
                self.ml_text.insert(tk.END, f"  Epoch {ep:>3}: train_mse={row['train_mse']:.6f} | val_mse={row['validation_mse']:.6f}\n")

        self.ml_text.insert(tk.END, f"\n=== STAGE 6: TEST SET EVALUATION (SIDE-BY-SIDE) ===\n")
        self.ml_text.insert(tk.END, f"{'Model':<34} {'MAE':>10} {'RMSE':>10} {'Dir Acc':>10}\n" + "-" * 68 + "\n")
        for m in report["metrics"]:
            mae = f"{m['mae']:.5f}" if m["mae"] is not None else "N/A"
            rmse = f"{m['rmse']:.5f}" if m["rmse"] is not None else "N/A"
            acc = f"{m['directional_accuracy']:.2%}"
            self.ml_text.insert(tk.END, f"{m['model']:<34} {mae:>10} {rmse:>10} {acc:>10}\n")

        # Tab 3: Sentiment, Ranking & Allocation
        for item in self.rank_tree.get_children():
            self.rank_tree.delete(item)
        for _, r in ranked_df.iterrows():
            self.rank_tree.insert("", "end", values=(
                r["symbol"],
                f"{r['reference_price']:.2f}",
                f"{r['predicted_return']:+.2%}",
                f"{r['sentiment_score']:+.2f}",
                f"{r['final_score']:+.4f}",
                int(r["target_shares"]),
                f"{r['allocated_dollars']:.2f}",
                r["sentiment_reason"],
            ))

        # Tab 4: BFS Trade Plan
        self.plan_text.delete("1.0", tk.END)
        self.plan_text.insert(tk.END, plan_summary)

        # Tab 5: Stage 10 Explanation + Raw Prompt
        self.explain_text.delete("1.0", tk.END)
        self.explain_text.insert(tk.END, explanation_text)
        self.prompt_text.delete("1.0", tk.END)
        self.prompt_text.insert(tk.END, raw_prompt_text)


if __name__ == "__main__":
    root = tk.Tk()
    ProjectApp(root)
    root.mainloop()