# Modern Dark-Mode Trade Planner GUI 
# Uses customtkinter + matplotlib while keeping your exact BFS Trade Planner logic.

import csv
from enum import Enum
from math import floor
from collections import deque
import tkinter as tk
from tkinter import filedialog, messagebox

import customtkinter as ctk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# --- Theme Palette (matches dark financial terminal screenshot) ---
BG_MAIN = "#000000"
BG_SIDEBAR = "#111214"
BG_CARD = "#1C1C1E"
BG_CARD_HOVER = "#262629"
BG_INPUT = "#242426"
BORDER_SUBTLE = "#2C2C2E"
TEXT_PRIMARY = "#FFFFFF"
TEXT_SECONDARY = "#8E8E93"
GREEN_ACCENT = "#30D158"
GREEN_PILL_BG = "#1A3A24"
RED_ACCENT = "#FF453A"
RED_PILL_BG = "#3E1E1D"
BLUE_ACCENT = "#0A84FF"

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("dark-blue")


# =====================================================================
# Core Trade Planner Classes & BFS Search (unchanged logic)
# =====================================================================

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

    def __repr__(self):
        return f"{self.symbol} (${self.price_per_share:.2f})"


class TradeType(Enum):
    BUY = "BUY"
    SELL = "SELL"


class Trade:
    ALLOWED_QUANTITIES = {1, 10, 100}

    def __init__(self, trade_type, symbol, quantity, price_per_share, fee):
        if trade_type not in (TradeType.BUY, TradeType.SELL):
            raise ValueError("Trade type must be BUY or SELL.")
        if not symbol or not symbol.strip():
            raise ValueError("Stock symbol cannot be blank.")
        if quantity not in self.ALLOWED_QUANTITIES:
            raise ValueError("Quantity must be 1, 10, or 100 shares.")
        if price_per_share <= 0:
            raise ValueError("Price per share must be greater than zero.")
        if fee < 0:
            raise ValueError("Fee cannot be negative.")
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


def plan_from_inputs(start_cash, fee, rows, tolerance_percent=0):
    stocks, starting_shares, target_shares = {}, {}, {}
    for row in rows:
        symbol = row["symbol"].strip().upper()
        stocks[symbol] = Stock(symbol, float(row["price"]), buy_allowed=row["buy_allowed"])
        starting_shares[symbol] = int(row["start_shares"])
        target_shares[symbol] = int(row["target_shares"])
    start = Portfolio(float(start_cash), starting_shares)
    return find_plan(start, target_shares, stocks, float(fee), tolerance_percent=float(tolerance_percent))


# =====================================================================
# Modern Dark-Mode GUI Application
# =====================================================================

class TradePlannerApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Trade Planner — CS 4200")
        self.geometry("1280x820")
        self.minsize(1080, 720)
        self.configure(fg_color=BG_MAIN)

        self.rows = []  # list of dicts: symbol, price, start_shares, target_shares, buy_allowed
        self.selected_symbol = None
        self.last_result = None
        self.last_cash = 3600.0
        self.last_fee = 5.0
        self.last_tolerance = 0.0

        self.cash_var = tk.StringVar(value="3600.00")
        self.fee_var = tk.StringVar(value="5.00")
        self.tolerance_var = tk.StringVar(value="0")
        self.search_var = tk.StringVar(value="")
        self.search_var.trace_add("write", lambda *_: self.render_watchlist())

        self._build_layout()
        self.load_example()  # pre-populate with demo data so it looks sharp on launch

    def _build_layout(self):
        self.grid_columnconfigure(0, weight=0)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- LEFT SIDEBAR (Watchlist & Settings) ---
        self.sidebar = ctk.CTkFrame(self, width=320, corner_radius=0, fg_color=BG_SIDEBAR, border_width=1, border_color=BORDER_SUBTLE)
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)

        # Search bar
        search_entry = ctk.CTkEntry(
            self.sidebar,
            textvariable=self.search_var,
            placeholder_text="Search tickers...",
            height=34,
            corner_radius=10,
            fg_color=BG_INPUT,
            border_color=BORDER_SUBTLE,
            text_color=TEXT_PRIMARY,
        )
        search_entry.pack(fill="x", padx=14, pady=(16, 10))

        header_row = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        header_row.pack(fill="x", padx=16, pady=(0, 6))
        ctk.CTkLabel(header_row, text="Portfolio Watchlist", font=ctk.CTkFont(size=15, weight="bold"), text_color=TEXT_PRIMARY).pack(side="left")
        ctk.CTkButton(
            header_row, text="+ Add", width=58, height=24, corner_radius=8,
            fg_color=BG_CARD, hover_color=BG_CARD_HOVER, text_color=BLUE_ACCENT,
            command=self.open_add_stock_dialog,
        ).pack(side="right")

        # Scrollable ticker list
        self.watchlist_frame = ctk.CTkScrollableFrame(self.sidebar, fg_color="transparent", height=320)
        self.watchlist_frame.pack(fill="both", expand=True, padx=8, pady=4)

        # Planner Settings Panel
        settings_card = ctk.CTkFrame(self.sidebar, fg_color=BG_CARD, corner_radius=12)
        settings_card.pack(fill="x", padx=12, pady=(8, 10))

        ctk.CTkLabel(settings_card, text="Planner Settings", font=ctk.CTkFont(size=12, weight="bold"), text_color=TEXT_SECONDARY).grid(row=0, column=0, columnspan=3, sticky="w", padx=12, pady=(8, 4))

        for col, (lbl, var) in enumerate([("Cash ($)", self.cash_var), ("Fee ($)", self.fee_var), ("Tol (%)", self.tolerance_var)]):
            ctk.CTkLabel(settings_card, text=lbl, font=ctk.CTkFont(size=11), text_color=TEXT_SECONDARY).grid(row=1, column=col, sticky="w", padx=10)
            ctk.CTkEntry(settings_card, textvariable=var, width=82, height=28, fg_color=BG_INPUT, border_color=BORDER_SUBTLE).grid(row=2, column=col, padx=10, pady=(0, 10))

        # Primary action button
        ctk.CTkButton(
            self.sidebar, text="Run BFS Trade Planner", height=38, corner_radius=10,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color=GREEN_ACCENT, hover_color="#28B94E", text_color="#000000",
            command=self.run_clicked,
        ).pack(fill="x", padx=12, pady=(2, 8))

        # Compact file buttons
        btn_grid = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        btn_grid.pack(fill="x", padx=12, pady=(0, 12))
        btn_grid.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(btn_grid, text="Load Start CSV", height=28, fg_color=BG_CARD, hover_color=BG_CARD_HOVER, command=self.load_starting_portfolio).grid(row=0, column=0, padx=(0, 4), pady=2, sticky="ew")
        ctk.CTkButton(btn_grid, text="Load Goal CSV", height=28, fg_color=BG_CARD, hover_color=BG_CARD_HOVER, command=self.load_goal_portfolio).grid(row=0, column=1, padx=(4, 0), pady=2, sticky="ew")
        ctk.CTkButton(btn_grid, text="Save Goal CSV", height=28, fg_color=BG_CARD, hover_color=BG_CARD_HOVER, command=self.save_portfolio).grid(row=1, column=0, padx=(0, 4), pady=2, sticky="ew")
        ctk.CTkButton(btn_grid, text="Load Demo", height=28, fg_color=BG_CARD, hover_color=BG_CARD_HOVER, command=self.load_example).grid(row=1, column=1, padx=(4, 0), pady=2, sticky="ew")

        # --- MAIN CONTENT AREA ---
        self.main_area = ctk.CTkFrame(self, fg_color=BG_MAIN, corner_radius=0)
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=24, pady=18)
        self.main_area.grid_rowconfigure(1, weight=1)
        self.main_area.grid_columnconfigure(0, weight=1)

        # Header Row (selected ticker + price)
        header = ctk.CTkFrame(self.main_area, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        left_hdr = ctk.CTkFrame(header, fg_color="transparent")
        left_hdr.pack(side="left")
        self.hdr_symbol = ctk.CTkLabel(left_hdr, text="AAPL", font=ctk.CTkFont(size=30, weight="bold"), text_color=TEXT_PRIMARY)
        self.hdr_symbol.pack(side="left")
        self.hdr_subtitle = ctk.CTkLabel(left_hdr, text="  Selected Portfolio Position", font=ctk.CTkFont(size=14), text_color=TEXT_SECONDARY)
        self.hdr_subtitle.pack(side="left", pady=(6, 0))

        right_hdr = ctk.CTkFrame(header, fg_color="transparent")
        right_hdr.pack(side="right")
        self.hdr_price = ctk.CTkLabel(right_hdr, text="$180.00", font=ctk.CTkFont(size=24, weight="bold"), text_color=TEXT_PRIMARY)
        self.hdr_price.pack(anchor="e")
        self.hdr_badge = ctk.CTkLabel(right_hdr, text="Ready to plan", font=ctk.CTkFont(size=12, weight="bold"), text_color=GREEN_ACCENT)
        self.hdr_badge.pack(anchor="e")

        # Matplotlib Dark-Mode Chart
        self.chart_card = ctk.CTkFrame(self.main_area, fg_color=BG_MAIN, corner_radius=12)
        self.chart_card.grid(row=1, column=0, sticky="nsew", pady=(0, 12))

        self.fig = Figure(figsize=(8, 3.6), dpi=100, facecolor=BG_MAIN)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.chart_card)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        # Stats Grid (3 columns like Apple Stocks fundamentals row)
        self.stats_frame = ctk.CTkFrame(self.main_area, fg_color=BG_SIDEBAR, corner_radius=12, border_width=1, border_color=BORDER_SUBTLE)
        self.stats_frame.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        self.stats_frame.grid_columnconfigure((0, 1, 2, 3, 4, 5), weight=1)

        self.stat_labels = {}
        stat_keys = [
            ("start_cash", "Start Cash"),
            ("end_cash", "Cash After Plan"),
            ("total_trades", "Total Trades"),
            ("total_fees", "Total Fees"),
            ("tolerance", "Tolerance"),
            ("status", "BFS Status"),
        ]
        for idx, (key, title) in enumerate(stat_keys):
            cell = ctk.CTkFrame(self.stats_frame, fg_color="transparent")
            cell.grid(row=0, column=idx, padx=14, pady=10, sticky="w")
            ctk.CTkLabel(cell, text=title, font=ctk.CTkFont(size=11), text_color=TEXT_SECONDARY).pack(anchor="w")
            val_lbl = ctk.CTkLabel(cell, text="—", font=ctk.CTkFont(size=15, weight="bold"), text_color=TEXT_PRIMARY)
            val_lbl.pack(anchor="w")
            self.stat_labels[key] = val_lbl

        # Bottom Trade Sequence Feed (styled like the dark cards at bottom of screenshot)
        ctk.CTkLabel(self.main_area, text="Execution Plan (BFS Trade Sequence)", font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_PRIMARY).grid(row=3, column=0, sticky="w", pady=(2, 6))
        self.trades_scroll = ctk.CTkScrollableFrame(self.main_area, fg_color="transparent", height=165)
        self.trades_scroll.grid(row=4, column=0, sticky="ew")
        self.trades_scroll.grid_columnconfigure((0, 1), weight=1)

    # --- UI Rendering ---

    def render_watchlist(self):
        for w in self.watchlist_frame.winfo_children():
            w.destroy()

        query = self.search_var.get().strip().upper()
        filtered = [r for r in self.rows if query in r["symbol"]]

        for row in filtered:
            sym = row["symbol"]
            diff = row["target_shares"] - row["start_shares"]
            is_selected = sym == self.selected_symbol

            card = ctk.CTkFrame(
                self.watchlist_frame,
                fg_color=BG_CARD_HOVER if is_selected else BG_CARD,
                corner_radius=10,
                border_width=1,
                border_color=BLUE_ACCENT if is_selected else BORDER_SUBTLE,
            )
            card.pack(fill="x", padx=4, pady=4)
            card.bind("<Button-1>", lambda _e, s=sym: self.select_symbol(s))

            left = ctk.CTkFrame(card, fg_color="transparent")
            left.pack(side="left", padx=10, pady=8)
            t_lbl = ctk.CTkLabel(left, text=sym, font=ctk.CTkFont(size=14, weight="bold"), text_color=TEXT_PRIMARY)
            t_lbl.pack(anchor="w")
            s_lbl = ctk.CTkLabel(left, text=f"{row['start_shares']} → {row['target_shares']} sh", font=ctk.CTkFont(size=11), text_color=TEXT_SECONDARY)
            s_lbl.pack(anchor="w")

            right = ctk.CTkFrame(card, fg_color="transparent")
            right.pack(side="right", padx=10, pady=8)
            p_lbl = ctk.CTkLabel(right, text=f"${row['price']:.2f}", font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_PRIMARY)
            p_lbl.pack(anchor="e")

            pill_color = GREEN_PILL_BG if diff >= 0 else RED_PILL_BG
            text_color = GREEN_ACCENT if diff >= 0 else RED_ACCENT
            badge_text = f"+{diff} sh" if diff > 0 else f"{diff} sh"
            pill = ctk.CTkLabel(right, text=f" {badge_text} ", font=ctk.CTkFont(size=11, weight="bold"), text_color=text_color, fg_color=pill_color, corner_radius=5)
            pill.pack(anchor="e", pady=(2, 0))

            for widget in (left, right, t_lbl, s_lbl, p_lbl, pill):
                widget.bind("<Button-1>", lambda _e, s=sym: self.select_symbol(s))

    def select_symbol(self, symbol):
        self.selected_symbol = symbol
        row = next((r for r in self.rows if r["symbol"] == symbol), None)
        if row:
            diff = row["target_shares"] - row["start_shares"]
            self.hdr_symbol.configure(text=row["symbol"])
            buy_txt = "Buy Allowed" if row["buy_allowed"] else "Sell Only"
            self.hdr_subtitle.configure(text=f"  {row['start_shares']} → {row['target_shares']} shares  •  {buy_txt}")
            self.hdr_price.configure(text=f"${row['price']:.2f}")
            self.hdr_badge.configure(
                text=f"Target Delta: {'+' if diff >= 0 else ''}{diff} shares",
                text_color=GREEN_ACCENT if diff >= 0 else RED_ACCENT,
            )
        self.render_watchlist()
        self.render_chart()

    def render_chart(self):
        self.ax.clear()
        self.ax.set_facecolor(BG_MAIN)

        if not self.last_result or not self.last_result.found:
            # Show baseline trajectory of portfolio value by symbol
            xs = [0, 1]
            start_val = self.last_cash + sum(r["price"] * r["start_shares"] for r in self.rows)
            goal_val = start_val
            color = GREEN_ACCENT
            labels = ["Start", "Goal"]
        else:
            cash = self.last_cash
            holdings = {r["symbol"]: r["start_shares"] for r in self.rows}
            prices = {r["symbol"]: r["price"] for r in self.rows}
            ys = [cash + sum(prices[s] * q for s, q in holdings.items())]
            labels = ["Start"]
            for idx, trade in enumerate(self.last_result.trades, start=1):
                val = trade.quantity * trade.price_per_share
                if trade.trade_type == TradeType.BUY:
                    cash -= val + trade.fee
                    holdings[trade.symbol] = holdings.get(trade.symbol, 0) + trade.quantity
                else:
                    cash += val - trade.fee
                    holdings[trade.symbol] = holdings.get(trade.symbol, 0) - trade.quantity
                ys.append(cash + sum(prices[s] * q for s, q in holdings.items()))
                labels.append(f"Step {idx}")
            xs = list(range(len(ys)))
            color = GREEN_ACCENT if ys[-1] >= ys[0] else RED_ACCENT
            start_val, goal_val = ys[0], ys[-1]

        if not (self.last_result and self.last_result.found):
            ys = [start_val, goal_val]

        self.ax.plot(xs, ys, color=color, linewidth=2.4)
        self.ax.fill_between(xs, ys, min(ys) * 0.995, color=color, alpha=0.18)

        self.ax.grid(True, axis="y", color="#1F2024", linestyle="--", linewidth=0.8)
        self.ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
        self.ax.set_xticks(xs)
        self.ax.set_xticklabels(labels)
        self.ax.yaxis.tick_right()
        for spine in self.ax.spines.values():
            spine.set_visible(False)

        self.ax.set_title("Portfolio Equity Across BFS Trade Steps ($)", loc="left", color=TEXT_SECONDARY, fontsize=10, pad=10)
        self.fig.tight_layout()
        self.canvas.draw()

    def render_trades(self, result, cash):
        for w in self.trades_scroll.winfo_children():
            w.destroy()

        if not result.found:
            card = ctk.CTkFrame(self.trades_scroll, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=RED_ACCENT)
            card.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
            ctk.CTkLabel(card, text=result.message, text_color=RED_ACCENT, font=ctk.CTkFont(size=13, weight="bold")).pack(padx=14, pady=12)
            return

        if not result.trades:
            card = ctk.CTkFrame(self.trades_scroll, fg_color=BG_CARD, corner_radius=12)
            card.grid(row=0, column=0, columnspan=2, sticky="ew", padx=4, pady=4)
            ctk.CTkLabel(card, text="Already at goal portfolio — 0 trades needed.", text_color=GREEN_ACCENT, font=ctk.CTkFont(size=13, weight="bold")).pack(padx=14, pady=12)
            return

        for idx, trade in enumerate(result.trades):
            r, c = divmod(idx, 2)
            is_buy = trade.trade_type == TradeType.BUY
            accent = GREEN_ACCENT if is_buy else RED_ACCENT
            pill_bg = GREEN_PILL_BG if is_buy else RED_PILL_BG

            card = ctk.CTkFrame(self.trades_scroll, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color=BORDER_SUBTLE)
            card.grid(row=r, column=c, sticky="ew", padx=6, pady=5)

            top = ctk.CTkFrame(card, fg_color="transparent")
            top.pack(fill="x", padx=12, pady=(10, 2))
            ctk.CTkLabel(top, text=f"  {trade.trade_type.value}  ", font=ctk.CTkFont(size=11, weight="bold"), text_color=accent, fg_color=pill_bg, corner_radius=5).pack(side="left")
            ctk.CTkLabel(top, text=f"Step {idx + 1}", font=ctk.CTkFont(size=11), text_color=TEXT_SECONDARY).pack(side="right")

            ctk.CTkLabel(
                card,
                text=f"{trade.quantity} shares of {trade.symbol} @ ${trade.price_per_share:.2f}",
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color=TEXT_PRIMARY,
            ).pack(anchor="w", padx=12, pady=(2, 0))

            cost = trade.quantity * trade.price_per_share + (trade.fee if is_buy else -trade.fee)
            ctk.CTkLabel(
                card,
                text=f"Total {'Cost' if is_buy else 'Proceeds'}: ${cost:,.2f}  •  Fee: ${trade.fee:.2f}",
                font=ctk.CTkFont(size=11),
                text_color=TEXT_SECONDARY,
            ).pack(anchor="w", padx=12, pady=(0, 10))

    # --- Actions ---

    def run_clicked(self):
        try:
            cash = float(self.cash_var.get())
            fee = float(self.fee_var.get())
            tolerance = float(self.tolerance_var.get())
            if fee < 0:
                raise ValueError("Fee cannot be negative.")
            if not 0 <= tolerance <= 100:
                raise ValueError("Tolerance must be from 0 to 100.")
            if not self.rows:
                raise ValueError("Add at least one stock row.")

            result = plan_from_inputs(cash, fee, self.rows, tolerance)
            self.last_result = result
            self.last_cash = cash
            self.last_fee = fee
            self.last_tolerance = tolerance

            ending_cash = cash
            total_fees = sum(t.fee for t in result.trades) if result.found else 0.0
            for t in result.trades:
                val = t.quantity * t.price_per_share
                ending_cash = ending_cash - (val + t.fee) if t.trade_type == TradeType.BUY else ending_cash + (val - t.fee)

            self.stat_labels["start_cash"].configure(text=f"${cash:,.2f}")
            self.stat_labels["end_cash"].configure(text=f"${ending_cash:,.2f}" if result.found else "—")
            self.stat_labels["total_trades"].configure(text=str(len(result.trades)) if result.found else "0")
            self.stat_labels["total_fees"].configure(text=f"${total_fees:,.2f}")
            self.stat_labels["tolerance"].configure(text=f"{tolerance:g}%")
            self.stat_labels["status"].configure(
                text="Found" if result.found else "No Plan",
                text_color=GREEN_ACCENT if result.found else RED_ACCENT,
            )

            self.render_chart()
            self.render_trades(result, cash)
        except ValueError as err:
            messagebox.showerror("Check your inputs", str(err))

    def load_example(self):
        self.cash_var.set("3600.00")
        self.fee_var.set("5.00")
        self.tolerance_var.set("0")
        self.rows = [
            {"symbol": "AAPL", "price": 180.0, "start_shares": 40, "target_shares": 20, "buy_allowed": True},
            {"symbol": "MSFT", "price": 340.0, "start_shares": 0, "target_shares": 20, "buy_allowed": True},
        ]
        self.select_symbol("AAPL")
        self.run_clicked()

    def open_add_stock_dialog(self):
        win = ctk.CTkToplevel(self)
        win.title("Add / Edit Stock")
        win.geometry("320x320")
        win.configure(fg_color=BG_SIDEBAR)
        win.grab_set()

        entries = {}
        for lbl in ("Ticker", "Price ($)", "Start shares", "Target shares"):
            ctk.CTkLabel(win, text=lbl, text_color=TEXT_SECONDARY).pack(anchor="w", padx=20, pady=(10, 0))
            e = ctk.CTkEntry(win, fg_color=BG_INPUT, border_color=BORDER_SUBTLE)
            e.pack(fill="x", padx=20, pady=(2, 0))
            entries[lbl] = e

        buy_var = tk.BooleanVar(value=True)
        ctk.CTkCheckBox(win, text="Buying allowed", variable=buy_var).pack(anchor="w", padx=20, pady=12)

        def save():
            try:
                sym = entries["Ticker"].get().strip().upper()
                if not sym:
                    raise ValueError("Enter a ticker symbol.")
                price = float(entries["Price ($)"].get())
                start_sh = int(entries["Start shares"].get())
                target_sh = int(entries["Target shares"].get())
                if price <= 0 or start_sh < 0 or target_sh < 0:
                    raise ValueError("Price must be > 0 and shares >= 0.")
                self.rows = [r for r in self.rows if r["symbol"] != sym]
                self.rows.append({
                    "symbol": sym, "price": price,
                    "start_shares": start_sh, "target_shares": target_sh,
                    "buy_allowed": buy_var.get(),
                })
                self.select_symbol(sym)
                win.destroy()
            except ValueError as err:
                messagebox.showerror("Invalid stock row", str(err), parent=win)

        ctk.CTkButton(win, text="Save Stock", fg_color=GREEN_ACCENT, text_color="#000", command=save).pack(fill="x", padx=20, pady=6)

    def save_portfolio(self):
        if not self.rows:
            messagebox.showinfo("No portfolio", "Add stocks before saving.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="goal_portfolio.csv", filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        with open(file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["symbol", "quantity"])
            for r in self.rows:
                writer.writerow([r["symbol"], r["target_shares"]])
        messagebox.showinfo("Saved", f"Goal portfolio saved to:\n{file_path}")

    def load_goal_portfolio(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            with open(file_path, "r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                headers = {h.strip().lower(): h for h in (reader.fieldnames or [])}
                if "symbol" not in headers or "quantity" not in headers:
                    raise ValueError("CSV needs 'symbol' and 'quantity' columns.")
                goals = {row[headers["symbol"]].strip().upper(): int(row[headers["quantity"]]) for row in reader}
            for r in self.rows:
                if r["symbol"] in goals:
                    r["target_shares"] = goals[r["symbol"]]
            self.render_watchlist()
            messagebox.showinfo("Loaded", "Goal shares loaded from CSV.")
        except Exception as err:
            messagebox.showerror("Could not load portfolio", str(err))

    def load_starting_portfolio(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if not file_path:
            return
        try:
            with open(file_path, "r", newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                headers = {h.strip().lower(): h for h in (reader.fieldnames or [])}
                if not {"symbol", "price", "start_shares"}.issubset(headers):
                    raise ValueError("CSV needs columns: symbol, price, start_shares")
                new_rows = []
                for row in reader:
                    sym = row[headers["symbol"]].strip().upper()
                    buy_text = row.get(headers.get("buy_allowed", ""), "true").strip().lower()
                    new_rows.append({
                        "symbol": sym,
                        "price": float(row[headers["price"]]),
                        "start_shares": int(row[headers["start_shares"]]),
                        "target_shares": 0,
                        "buy_allowed": buy_text not in ("false", "no", "0"),
                    })
            if not new_rows:
                raise ValueError("The CSV contains no portfolio rows.")
            self.rows = new_rows
            self.select_symbol(new_rows[0]["symbol"])
            messagebox.showinfo("Loaded", "Starting portfolio loaded from CSV.")
        except Exception as err:
            messagebox.showerror("Could not load portfolio", str(err))


if __name__ == "__main__":
    app = TradePlannerApp()
    app.mainloop()
