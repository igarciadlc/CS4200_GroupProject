# Trade Planner GUI: collect portfolio data, show the plan, and allow to save portfolio

import csv
from enum import Enum
from math import floor
from collections import deque
import tkinter as tk
from tkinter import ttk
from tkinter import filedialog, messagebox

# Keep the information used by planner together.
class Portfolio:
	def __init__(self, cash, shares):
		if cash < 0:
			raise ValueError("Cash cannot be negative.")

		# stores the cash and ticker/symbol dictionary
		self.cash = cash
		self.shares = {}

		for symbol, quantity in shares.items():
			symbol = symbol.strip().upper()

			if quantity < 0:
				raise ValueError("Share quantity cannot be negative.")
			if quantity > 0:
				self.shares[symbol] = quantity

# Price and buying rules for ticker/symbol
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

# limits the trade to a buy or sell action only
class TradeType(Enum):
	BUY = "BUY"
	SELL = "SELL"

# A step in a plan, includes the quantities, prices, and fees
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
		return(
			f"{self.trade_type.value} {self.quantity} shares of {self.symbol} "
			f"at ${self.price_per_share:.2f} (fee: ${self.fee:.2f})"
		)

# returns this object so the GUI can display success or failure
class SearchResult:
	def __init__(self, found, trades=None, message=""):
		self.found = found
		self.trades = trades or []
		self.message = message

def legal_next_trades(portfolio, stocks, fee, lot_sizes=(1,10,100)):
	# Return each legal next step as (new_portfolio, trade).
	options = []

	# Try each stock and each allowed lot size as a possible next action
	for symbol, stock in stocks.items():
		symbol = symbol.upper()
		owned = portfolio.shares.get(symbol, 0)

		for quantity in lot_sizes:
			# allows selling if theres enough shares and money to cover fee
			if owned >= quantity:
				new_cash = (
					portfolio.cash + quantity * stock.price_per_share - fee
				)
				if new_cash >= 0:
					new_shares = dict(portfolio.shares)
					new_shares[symbol] = owned - quantity

					next_portfolio = Portfolio(new_cash, new_shares)
					trade = Trade(
						TradeType.SELL, symbol, quantity,
						stock.price_per_share, fee
					)
					options.append((next_portfolio, trade))

			# checks if buying is allowed and theres enough money
			cost = quantity * stock.price_per_share + fee
			if stock.buy_allowed and portfolio.cash >= cost:
				new_shares = dict(portfolio.shares)
				new_shares[symbol] = owned + quantity

				next_portfolio = Portfolio(portfolio.cash - cost, new_shares)
				trade = Trade(
					TradeType.BUY, symbol, quantity,
					stock.price_per_share, fee
				)
				options.append((next_portfolio, trade))

	return options

def is_goal(portfolio, target_holdings, tolerance_percent=0):
	# checks that every holding is within the allowed target tolerance
	targets = {symbol.strip().upper(): quantity
			for symbol, quantity in target_holdings.items()}
	symbols = set(portfolio.shares) | set(targets)

	# missing tickers count as zero shares in either portfolio
	for symbol in symbols:
		held = portfolio.shares.get(symbol, 0)
		target = targets.get(symbol, 0)
		allowed_difference = floor(target * tolerance_percent / 100)

		if abs(held - target) > allowed_difference:
			return False
	return True

# uses breadth-first search (from assignment 1) just to have a method to find the fewest-trade path to goal
def find_plan(start, target_holdings, stocks, fee, lot_sizes=(1,10,100), tolerance_percent=0, max_nodes=10_000):
	targets = {symbol.strip().upper(): quantity
				for symbol, quantity in target_holdings.items()}
	symbols = sorted(set(start.shares) | set(targets))
	stocks = {symbol.upper(): stock for symbol, stock in stocks.items()}

	def key(portfolio):
		return tuple(portfolio.shares.get(symbol, 0) for symbol in symbols)

	# queue explores portfolio in increasing number of trades
	# visited avoids searching the same share 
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
					previous_key, previous_trade = parent[cursor]
					trades.append(previous_trade)
					cursor = previous_key

				trades.reverse()
				return SearchResult(True, trades, "Plan found.")

			queue.append(next_portfolio)

	if queue:
		return SearchResult(False, [], "Search reached its node limit.")
	return SearchResult(False, [], "No legal plan found.")

# converts the rows in GUI to planner objects to run the search
def plan_from_inputs(start_cash, fee, rows, tolerance_percent=0):
	stocks = {}
	starting_shares = {}
	target_shares = {}

	for row in rows:
		symbol = row["symbol"].strip().upper()

		stocks[symbol] = Stock(
			symbol,
			float(row["price"]),
			buy_allowed = row["buy_allowed"],
		)
		starting_shares[symbol] = int(row["start_shares"])
		target_shares[symbol] = int(row["target_shares"])

	start = Portfolio(float(start_cash), starting_shares)

	return find_plan(
		start=start,
		target_holdings=target_shares,
		stocks=stocks,
		fee=float(fee),
		tolerance_percent=float(tolerance_percent),
	)

# Builds the window and shared controls for cash, fees, and tolerance
root = tk.Tk()
root.title("Trade Planner - Standalone Demo")
root.geometry("850x750")
root.minsize(800, 650)

settings = ttk.Frame(root, padding=12)
settings.pack(fill="x")

# default values
cash_var = tk.StringVar(value="2000.00")
fee_var = tk.StringVar(value="5.00")
tolerance_var = tk.StringVar(value="0")

ttk.Label(settings, text="Starting cash ($)").grid(row=0, column=0, sticky="w")
ttk.Entry(settings, textvariable=cash_var, width=12).grid(row=1, column=0, padx=(0, 16))

ttk.Label(settings, text="Fee per trade ($)").grid(row=0, column=1, sticky="w")
ttk.Entry(settings, textvariable=fee_var, width=12).grid(row=1, column=1, padx=(0, 16))

ttk.Label(settings, text="Tolerance (%)").grid(row=0, column=2, sticky="w")
ttk.Entry(settings, textvariable=tolerance_var, width=10).grid(row=1, column=2)

# the entry form collects one stock row at a time
stock_form = ttk.Frame(root, padding=(12, 8))
stock_form.pack(fill="x")

symbol_entry = ttk.Entry(stock_form, width=10)
price_entry = ttk.Entry(stock_form, width=10)
start_shares_entry = ttk.Entry(stock_form, width=10)
target_shares_entry = ttk.Entry(stock_form, width=10)
buy_allowed_var = tk.BooleanVar(value=True)

for column, (label, entry) in enumerate([
	("Ticker", symbol_entry),
	("Price ($)", price_entry),
	("Start shares", start_shares_entry),
	("Target shares (manual demo)", target_shares_entry),
]):
	ttk.Label(stock_form, text=label).grid(row=0, column=column, sticky="w", padx=4)
	entry.grid(row=1, column=column, padx=4)

ttk.Checkbutton(
	stock_form, text="Buying allowed", variable=buy_allowed_var
).grid(row=1, column=4, padx=8)

columns = ("symbol", "price", "start", "goal", "buy")
stock_table = ttk.Treeview(root, columns=columns, show="headings", height=8)

for column, heading in zip(
	columns, ("Ticker", "Price ($)", "Start shares", "Target shares", "Buying allowed")
):
	stock_table.heading(column, text=heading)

stock_table.pack(fill="both", expand=True, padx=12, pady=8)

# validates stock entry, adds it to table and clears the form
def add_stock_rows():
	symbol = symbol_entry.get().strip().upper()

	try:
		if not symbol:
			raise ValueError("Enter a ticker symbol.")

		price = float(price_entry.get())
		start_shares = int(start_shares_entry.get())
		target_shares = int(target_shares_entry.get())

		if price <= 0:
			raise ValueError("Price must be greater than zero.")
		if start_shares < 0 or target_shares < 0:
			raise ValueError("Share counts cannot be negative.")

		existing_symbols = {
			stock_table.item(row_id, "values")[0]
			for row_id in stock_table.get_children()
		}
		if symbol in existing_symbols:
			raise ValueError(f"{symbol} is already in the table.")
	except ValueError as error:
		messagebox.showerror("Check stock row", str(error))
		return

	stock_table.insert(
		"", "end",
		values=(symbol, price, start_shares, target_shares, buy_allowed_var.get())
	)

	for entry in (symbol_entry, price_entry, start_shares_entry, target_shares_entry):
		entry.delete(0, tk.END)
	buy_allowed_var.set(True)

ttk.Button(stock_form, text="Add stock", command=add_stock_rows).grid(
	row=1, column=5, padx=8
)

# read all controls, runs the planner and displays the results
def run_clicked():
	try:
		cash = float(cash_var.get())
		fee = float(fee_var.get())
		tolerance = float(tolerance_var.get())

		if fee < 0:
			raise ValueError("Fee cannot be negative.")
		if not 0 <= tolerance <= 100:
			raise ValueError("Tolerance must be from 0 to 100.")

		rows = []
		seen = set()

		for item_id in stock_table.get_children():
			symbol, price, start, goal, buy_allowed = stock_table.item(
				item_id, "values"
			)
			symbol = symbol.strip().upper()

			if symbol in seen:
				raise ValueError(f"{symbol} appears more than once.")
			seen.add(symbol)

			rows.append({
				"symbol": symbol,
				"price": float(price),
				"start_shares": int(start),
				"target_shares": int(goal),
				"buy_allowed": buy_allowed == "True",
			})
		if not rows:
			raise ValueError("Add at least one stock row.")
		
		result = plan_from_inputs(cash, fee, rows, tolerance)

		result_box.config(state="normal")
		result_box.delete("1.0", tk.END)
		result_box.insert(tk.END, result.message + "\n")

		# recalculates cash from the returned trades
		if result.found:
			ending_cash = cash

			for number, trade in enumerate(result.trades, start=1):
				result_box.insert(tk.END, f"{number}. {trade}\n")

				trade_value = trade.quantity * trade.price_per_share
				if trade.trade_type == TradeType.BUY:
					ending_cash -= trade_value + trade.fee
				else:
					ending_cash += trade_value - trade.fee

			total_fees = sum(trade.fee for trade in result.trades)

			result_box.insert(tk.END, f"\nTotal trades: {len(result.trades)}")
			result_box.insert(tk.END, f"\nTotal fees: ${total_fees:.2f}")
			result_box.insert(tk.END, f"\nCash after plan: ${ending_cash:.2f}")

		result_box.config(state="disabled")

	except ValueError as error:
		messagebox.showerror("Check your inputs", str(error))

ttk.Button(root, text="Find plan", command=run_clicked).pack(pady=6)

result_box = tk.Text(root, height=8, wrap="word", state="disabled")
result_box.pack(fill="both", expand=True, padx=12, pady=8)

# removes the selected table row or show a message if no row was selected
def remove_selected_stock():
	selected_rows = stock_table.selection()

	if not selected_rows:
		messagebox.showinfo("No row selected", "Select a stock row to remove.")
		return
	for row_id in selected_rows:
		stock_table.delete(row_id)

ttk.Button(
	root,
	text="Remove selected stock",
	command=remove_selected_stock
).pack(pady=4)

# fills the GUI with an example for a demo run
def load_example():
	cash_var.set("3600.00")
	fee_var.set("5.00")
	tolerance_var.set("0")

	for row_id in stock_table.get_children():
		stock_table.delete(row_id)

	stock_table.insert("", "end", values=("AAPL", 180, 40, 20, True))
	stock_table.insert("", "end", values=("MSFT", 340, 0, 20, True))

ttk.Button(root, text="Load example", command=load_example).pack(pady=4)

# export the goal portfolio as a simple symbol, quantity CSV
def save_portfolio():
	rows = stock_table.get_children()
	if not rows:
		messagebox.showinfo("No portfolio", "Add stocks before saving.")
		return

	file_path = filedialog.asksaveasfilename(
		title="Save goal portfolio",
		defaultextension=".csv",
		initialfile="goal_portfolio.csv",
		filetypes=[("CSV files", "*.csv")],
	)
	if not file_path:
		return

	with open(file_path, "w", newline="", encoding="utf-8") as file:
		writer = csv.writer(file)
		writer.writerow(["symbol", "quantity"])

		for row_id in rows:
			values = stock_table.item(row_id, "values")
			writer.writerow([values[0], values[3]])

	messagebox.showinfo("Saved", f"Goal portfolio saved to:\n{file_path}")

ttk.Button(root, text="Save goal portfolio", command=save_portfolio).pack(pady=4)

# load goal quantities and replace the table's current goal values
def load_goal_portfolio():
	file_path = filedialog.askopenfilename(
		title="Load goal portfolio",
		filetypes=[("CSV files", "*.csv")],
	)
	if not file_path:
		return

	try:
		imported_goals ={}

		with open(file_path, "r", newline="", encoding="utf-8-sig") as file:
			reader = csv.DictReader(file)
			headers = {
				header.strip().lower(): header
				for header in (reader.fieldnames or [])
			}
			if "symbol" not in headers or "quantity" not in headers:
				raise ValueError("CSV needs 'symbol' and 'quantity' columns.")

			for line_number, row in enumerate(reader, start=2):
				symbol = row[headers["symbol"]].strip().upper()
				quantity = int(row[headers["quantity"]])

				if not symbol:
					raise ValueError(f"Row {line_number}: ticker is blank.")
				if quantity < 0:
					raise ValueError(f"Row {line_number}: shares cannot be negative.")
				if symbol in imported_goals:
					raise ValueError(f"Ticker {symbol} appears more than once.")

				imported_goals[symbol] = quantity

		table_rows = stock_table.get_children()
		row_by_symbol = {
			str(stock_table.item(row_id, "values")[0]).strip().upper(): row_id
			for row_id in table_rows
		}
		missing = set(imported_goals) - set(row_by_symbol)
		if missing:
			raise ValueError(
				"Add these tickers to the table first, including their prices "
				"and starting shares: " + ", ".join(sorted(missing))
			)
		for row_id in table_rows:
			values = list(stock_table.item(row_id, "values"))
			values[3] = 0
			stock_table.item(row_id, values=values)

		for symbol, quantity in imported_goals.items():
			row_id = row_by_symbol[symbol]
			values = list(stock_table.item(row_id, "values"))
			values[3] = quantity
			stock_table.item(row_id, values=values)

		messagebox.showinfo("Loaded", "Goal shares loaded from CSV.")

	except (OSError, csv.Error, ValueError) as error:
		messagebox.showerror("Could not load portfolio", str(error))

ttk.Button(
	root,
	text="Load goal portfolio",
	command=load_goal_portfolio,
).pack(pady=4)

# load starting shares and prices, cash reamins in its separate field
def load_starting_portfolio():
	file_path = filedialog.askopenfilename(
		title="Load starting portfolio CSV",
		filetypes=[("CSV files", "*.csv")],
	)
	if not file_path:
		return

	try:
		imported = {}

		with open(file_path, "r", newline="", encoding="utf-8-sig") as file:
			reader = csv.DictReader(file)
			headers = {
				header.strip().lower(): header
				for header in (reader.fieldnames or [])
			}

			required = {"symbol", "price", "start_shares"}
			missing = required - set(headers)
			if missing:
				raise ValueError(
					"CSV needs these columns: "
					+ ", ".join(sorted(required))
				)
			for line_number, row in enumerate(reader, start=2):
				symbol = row[headers["symbol"]].strip().upper()
				if not symbol:
					raise ValueError(f"Row {line_number}: ticker is blank.")

				price = float(row[headers["price"]])
				start_shares = int(row[headers["start_shares"]])

				if price <= 0:
					raise ValueError(f"Row {line_number}: price must be positive.")
				if start_shares < 0:
					raise ValueError(f"Row {line_number}: shares cannot be negative.")
				if symbol in imported:
					raise ValueError(f"Row {line_number}: duplicate ticker for {symbol}.")

				buy_text = row.get(headers.get("buy_allowed", ""), "").strip().lower()
				if buy_text in ("", "true", "yes", "1"):
					buy_allowed = True if buy_text else None
				elif buy_text in ("false", "no", "0"):
					buy_allowed = False
				else:
					raise ValueError(f"Row {line_number}: buy_allowed must be true or false.")

				imported[symbol] = {
					"price": price,
					"start_shares": start_shares,
					"buy_allowed": buy_allowed,
				}
		if not imported:
			raise ValueError("The CSV contains no portfolio rows.")
		existing_rows = {
			str(stock_table.item(row_id, "values")[0]).strip().upper(): row_id
			for row_id in stock_table.get_children()
		}
		for row_id in stock_table.get_children():
			values = list(stock_table.item(row_id, "values"))
			values[2] = 0
			stock_table.item(row_id, values=values)
		for symbol, data in imported.items():
			row_id = existing_rows.get(symbol)

			if row_id:
				values = list(stock_table.item(row_id, "values"))
				values[1] = data["price"]
				values[2] = data["start_shares"]
				if data["buy_allowed"] is not None:
					values[4] = data["buy_allowed"]
				stock_table.item(row_id, values=values)
			else:
				stock_table.insert(
					"", "end",
					values=(
						symbol,
						data["price"],
						data["start_shares"],
						0,
						data["buy_allowed"] if data ["buy_allowed"] is not None else True,
					),
				)
		messagebox.showinfo("Loaded", "Starting portfolio loaded from the CSV.")
	except (OSError, csv.Error, ValueError) as error:
		messagebox.showerror("Could not load portfolio", str(error))

ttk.Button(
	root,
	text="Load starting portfolio",
	command=load_starting_portfolio
).pack(pady=4)


root.mainloop()