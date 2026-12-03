# Tata Play Subscriber Retention & Support Copilot

## Project Overview

The Tata Play Subscriber Retention & Support Copilot is a data-driven project designed to analyze subscriber behaviour, recharge patterns, revenue performance, and customer support data.

The project establishes a data foundation for subscriber retention analysis and support automation.

## Project Objectives

- Audit and clean raw subscriber and recharge data.
- Build a structured SQLite database.
- Analyze revenue by subscription plan.
- Identify subscribers without successful recharges.
- Rank subscribers by revenue within each city using SQL window functions.
- Calculate running recharge totals for individual subscribers.

## Technology Stack

- Python 3.11
- Pandas
- SQLite
- SQL
- Git and GitHub
- VS Code

## Project Structure

```text
tata-play-retention-copilot/
├── data/
│   ├── raw/
│   ├── clean/
│   └── policies/
├── sql/
│   └── queries.sql
├── audit_raw.py
├── clean_data.py
├── build_database.py
├── generate_data.py
├── mock_llm.py
├── run_sql.py
├── .gitignore
└── README.md
```

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/Vijay2147/tata-play-retention-copilot.git
cd tata-play-retention-copilot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install pandas
```

## Data Pipeline

Run the following scripts in order:

```bash
python generate_data.py
python audit_raw.py
python clean_data.py
python build_database.py
```

## SQL Analysis

The project includes four core SQL analyses:

1. Revenue by subscription plan.
2. Subscribers who have never successfully recharged.
3. Subscriber revenue ranking within each city using window functions.
4. Running recharge total for subscriber TP00010.

Validation note: The city-level revenue ranking matches the project reference for six cities. Kolkata has two subscribers tied at rank 1 in the generated database, whereas the project reference expects three. The SQL ranking logic and recharge records for the two top-ranked Kolkata subscribers were checked. The actual result has been retained without modification rather than forcing the expected reference count.

## Database

The SQLite database is generated at:

```text
data/tataplay.db
```

Run SQL queries using:

```bash
python run_sql.py
```

## Project Status

- [x] Raw data audit
- [x] Data cleaning and normalization
- [x] SQLite database creation
- [x] Four core SQL analyses
- [ ] Support Copilot implementation
- [ ] Retention workflow and evaluation
- [ ] Final project validation

## Author

Vijay Pothala