# AI Personal Finance Analyser

AI Personal Finance Analyser is a full-stack finance analysis project that helps users record transactions, review spending dashboards, detect unusual transactions, and generate machine-learning explanations for anomaly decisions.

The project contains a FastAPI backend, a React frontend, ML/anomaly-detection code, optional Redis/RQ background processing, database models, Docker support, and many experiment/report scripts used during model development.

## What This Project Does

- User registration and login with JWT authentication.
- Transaction CRUD for each authenticated user.
- Dashboard APIs for weekly spending, monthly spending, category breakdown, and overall financial summary.
- ML anomaly prediction endpoints using the optimized XGBoost/SHAP stack under `ml_final2/`.
- Explainability support through SHAP and optional natural-language explanations.
- Feedback endpoints so users can label or review suspicious transactions.


## Project Structure

```text
.
|-- app/                         # FastAPI backend, DB, auth, ML routers, services
|   |-- main.py                  # Main API entry point
|   |-- api_routes.py            # Authentication routes and JWT helpers
|   |-- db.py                    # SQLAlchemy database connection
|   |-- models.py                # Database models
|   |-- schemas.py               # Pydantic schemas
|   |-- optimized_model/         # /ml prediction router
|   |-- anomaly/                 # Anomaly detection pipeline code
|   |-- explainability/          # SHAP/LIME explainability services
|   `-- tasks/                   # Redis/RQ worker tasks
|-- frontend/                    # React frontend
|   |-- src/
|   `-- package.json
|-- docker/                      # Dockerfiles and docker compose files
|-- ml_final2/                   # Essential deployed ML model/runtime files
|-- scripts/                     # Utility, validation, and worker scripts
|-- tests/                       # Python tests
|-- requirements.txt             # Main Python dependencies
|-- requirements_worker.txt      # Worker-specific dependencies
|-- start_backend.sh             # Local helper to start Redis, worker, and API
`-- .gitignore                   # Defines generated files and local-only artifacts
```

## Files Ignored by Git

The `.gitignore` is important for this project because many files are generated during training, testing, and local runs.

Ignored local/runtime files include:

- Python virtual environments such as `venv*/`, `env*/`, and `venv_ml/`.
- Python cache files such as `__pycache__/` and `*.pyc`.
- Logs such as `*.log` and `logs/`.
- Local databases such as `*.db`, `*.sqlite`, and `dev.db`.
- Redis dump files such as `dump.rdb`.
- Frontend dependencies and builds such as `frontend/node_modules/` and `frontend/build/`.
- Environment files such as `.env` and `.env.*`, except `.env.example`.
- Generated reports, images, PDFs, and large data files.
- Most ML artifacts such as `*.pkl`, `*.keras`, `*.npz`, `*.h5`, `*.joblib`, and CatBoost/Keras tuner folders.

The project keeps a few essential ML deployment files even though most model artifacts are ignored:

```text
ml_final2/xgb_v7_basic.pkl
ml_final2/gru_v4_best.keras
ml_final2/ae_v3_scaler.npz
ml_final2/shap_xgb_v7.py
```

Because the `.gitignore` ignores most root-level `.py`, `.md`, `.json`, `.png`, `.pdf`, `.sh`, and `.sql` files, keep important source code inside structured folders such as `app/`, `frontend/`, `docker/`, `scripts/`, and `tests/`.

## Prerequisites

Install these before running the project locally:

- Python 3.11 recommended
- Node.js and npm
- Redis, if running background jobs locally
- PostgreSQL, if using the Docker/PostgreSQL setup
- Docker Desktop, if using Docker

## Environment Variables

Create a local `.env` file in the project root. This file is intentionally ignored by git.

For a simple local SQLite setup:

```env
DATABASE_URL=sqlite:///./dev.db
SECRET_KEY=change-this-secret-key
REDIS_URL=redis://127.0.0.1:6379/0
DISABLE_ML=0
APP_DISABLE_MODEL_IN_API=0
```

For PostgreSQL:

```env
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/finance_analyzer
SECRET_KEY=change-this-secret-key
REDIS_URL=redis://127.0.0.1:6379/0
DISABLE_ML=0
APP_DISABLE_MODEL_IN_API=0
```

If Gemini-based natural-language explanations are used, also configure the required Google AI API key expected by the Gemini service code.

## Backend Setup

From the project root:

```bash
python3.11 -m venv venv_ml
source venv_ml/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Run the FastAPI backend:

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```




## Frontend Setup

From the frontend folder:

```bash
cd frontend
npm install
npm start
```

The React app runs at:

```text
http://localhost:3000
```

By default, the frontend calls the backend at:

```text
http://localhost:8000
```

You can override the API URL with:

```env
REACT_APP_API_BASE_URL=http://localhost:8000
```

Some frontend files also check `REACT_APP_API_URL`, so keep both values aligned if you create frontend environment files.



## Main API Areas

Common endpoints include:

- `GET /` - API status
- `GET /health` - health check
- `POST /auth/register` - register user
- `POST /auth/login` - login and receive JWT token
- `GET /transactions/` - list user transactions
- `POST /transactions/` - create transaction
- `GET /dashboard/overall-summary` - dashboard totals
- `GET /dashboard/weekly-spending` - weekly spending
- `GET /dashboard/monthly-spending` - monthly spending by year
- `GET /dashboard/category-breakdown` - category spending breakdown
- `POST /ml/predict` - predict anomaly without saving
- `POST /ml/predict_and_save` - predict, explain, and save ML output

Protected endpoints require:

```text
Authorization: Bearer <access_token>
```

## Testing

Run Python tests from the project root:

```bash
source venv_ml/bin/activate
pytest
```

Run frontend tests:

```bash
cd frontend
npm test
```

## Typical Local Workflow

1. Create `.env`.
2. Create and activate `venv_ml`.
3. Install Python dependencies.
4. Start Redis if worker jobs are needed.
5. Start the FastAPI backend.
6. Start the React frontend.
7. Register a user, log in, add transactions, and review dashboard/anomaly results.

## Notes for Development

- Do not commit `.env`, local databases, logs, generated reports, or temporary model outputs.
- Keep permanent backend code under `app/`.
- Keep permanent frontend code under `frontend/src/`.
- Keep utility scripts under `scripts/`.
- Most root-level generated experiment files are ignored by design.
- If a model file is required for deployment, update `.gitignore` with a clear exception.

## Troubleshooting

If the backend fails with database errors, check that `DATABASE_URL` is set and the database service is running.

If ML endpoints fail, verify that the required files under `ml_final2/` exist and that all ML dependencies from `requirements.txt` installed successfully.

If the frontend cannot reach the backend, confirm that FastAPI is running on port `8000` and that `REACT_APP_API_BASE_URL` or `REACT_APP_API_URL` points to the same backend.

