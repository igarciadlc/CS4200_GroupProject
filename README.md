# CS4200_GroupProject — Stock Predictor & Trade Planner

<img width="1273" height="846" alt="Trader Planner Screenshot" src="https://github.com/user-attachments/assets/dfc7b103-6081-4a81-960f-94dc759012b6" />

An end-to-end portfolio planning desktop application that combines the trade-sequencing logic of **Assignment 1** (finding the cheapest/fewest-trade path between portfolios) with the target-portfolio selection of **Assignment 2** into a single application, upgraded with local LLM news sentiment scoring and plain-English trade plan explanations.


## Features
- **Neural Network Return Predictor (`pipeline.py`, `data.py`):** Feature engineering, chronological train/validation/test splits, training-only normalization, and evaluation against baselines.
- **Local LLM Sentiment & Explanation (`llm_advisor.py`):** Uses the local Hugging Face model `Qwen/Qwen2.5-1.5B-Instruct` via `transformers` to score stock headlines and generate plain-English summaries of the recommended trade plan.
- **BFS Trade Planner (`app.py`, `PlannerGUI.py`):** Searches for the fewest-trade sequence to reach the target portfolio while enforcing lot sizes, per-trade fees, non-negative cash, and tolerance rules.
- **Modern Dark-Mode Dashboard (`PlannerGUI.py`):** CustomTkinter + Matplotlib financial terminal UI featuring a searchable watchlist, green/red share delta badges, portfolio equity chart, and trade execution cards.

## Requirements
- Python 3
- Packages listed in `requirements.txt` (including `customtkinter` and `matplotlib` if running the dark-mode `PlannerGUI.py`)
- Local Hugging Face model: `Qwen/Qwen2.5-1.5B-Instruct` (downloaded automatically on first run when `Use LLM` is enabled)

## Setup & Run
Open a terminal in the project folder, install the dependencies, and launch the GUI:

```bash
python -m pip install -r requirements.txt
python app.py
