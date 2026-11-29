<<<<<<< HEAD
# LIMEN Web Federated Learning Platform

## Project Overview

LIMEN is a research platform for class‑wise damage‑constrained federated aggregation applied to intrusion detection in non‑IID IoT networks. This repository contains a **FastAPI** backend, a lightweight **Bootstrap**‑based frontend, and the full experimental pipeline.

## Directory Structure
```
limen_app/
├─ backend/            # Core FL logic, models, data handling
├─ templates/          # Jinja2 HTML templates
├─ static/
│   ├─ css/style.css
│   └─ js/app.js
├─ uploads/            # User‑uploaded datasets
├─ results/            # Stored experiment outputs
├─ tests/              # Unit / integration tests
├─ main.py             # FastAPI entry point
├─ requirements.txt    # Python dependencies
└─ README.md           # This file
```

## Setup (Windows PowerShell)
```powershell
# 1. Clone / navigate to the project folder
cd "D:\M TECH FINAL PROJECT\limen_app"

# 2. Create a virtual environment (optional but recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

## Run the application
```powershell
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
Open a browser and navigate to `http://127.0.0.1:8000` to see the home page.

---
*The rest of the project (dataset handling, model definition, aggregation algorithms, etc.) will be added in subsequent phases.*
=======
# LIMEN-FINAL
>>>>>>> origin/main
