# CS4200_GroupProject
Assignment 1 found the cheapest way to get from one portfolio to another. Assignment 2 decided which portfolio to aim for. This assignment puts the two together into a single application, and upgrades the decision-making in two ways.

Requirements:
-Install the packages listed in `requirements.txt`.
-The LLM uses the local Hugging Face model `Qwen/Qwen2.5-1.5B-Instruct`.

Setup and run:
-Open terminal, install the dependencies and launch the GUI
  python -m pip install -r requirements.txt
  python app.py
(Some systems may require python3 instead of python)

Input Files:
-A price-history CSV with these columns: date,symbol,close,volume (date should be YYYY-MM-DD format)
-Load news as either a CSV with `symbol,headline` columns or a JSON file containing ticker symbols and headline text

API Keys:
No API key is required by the current version. The LLM runs locally through Transformers.

Offline Use:
Ensure Python dependencies are installed and have the input CSV files available. In GUI, turn off 'Use LLM'.

Team: Isabel Garcia, Andrew Fisher, and Ahmad Sawalha
