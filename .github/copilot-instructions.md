# AI Personal Finance Analyser - AI Agent Instructions

## Project Architecture

This is a FastAPI-based personal finance analysis system with ML-powered anomaly detection:

### Key Components

- **FastAPI Backend** (`app/main.py`): Core API with authentication, transaction management, and ML integration
- **Database Layer** (`app/db.py`): SQLAlchemy models for transactions, anomalies, explanations, and user feedback
- **ML Pipeline** (`app/optimized_model/`): Ensemble anomaly detection with automated retraining
- **Explainability** (`app/explainability/`): SHAP/LIME explanations for model predictions

### Data Flow

1. User transactions are stored in PostgreSQL/SQLite (`transactions` table)
2. ML model scores transactions asynchronously via background workers
3. Anomalies trigger explanations generation and user notifications
4. User feedback is collected to improve model performance

## Development Workflows

### Environment Setup

```bash
# Required environment variables
DATABASE_URL="sqlite:///./app.db"  # or PostgreSQL URL
REDIS_URL="redis://localhost:6379/0"  # Optional for caching
```

### Key Entry Points

- `app/main.py`: FastAPI application entry point
- `etl_pipeline.py`: Data ingestion and preprocessing
- `ensemble_analysis_report.py`: Model performance analysis

### Testing

Run targeted tests by component:
```bash
python -m pytest tests/test_api/  # API tests
python -m pytest tests/test_ml/   # ML model tests
```

## Project Conventions

### API Structure
- RESTful endpoints grouped by domain (`/transactions`, `/anomalies`, etc.)
- JWT authentication required for all endpoints except health checks
- Rate limiting and concurrency controls via semaphores

### ML Model Patterns
- Models lazy-load at startup (`get_app_model()`)
- Async scoring via background workers
- Model retraining triggered via `/ml/retrain` endpoint
- Model versioning tracked in retraining logs

### Data Access Patterns
- Always use SQLAlchemy session from `get_db()` dependency
- User scoping enforced on all database queries
- Cache expensive aggregations (configurable TTL)
- Background tasks for heavy processing

## Integration Points

### External Services
- Redis (optional): Dashboard caching
- RQ: Background task queue
- Gemini: Enhanced NLP analysis (`gemini_integration.py`)

### Cross-Component Communication
- `background_score_and_persist`: ML scoring → DB updates
- `MLRetrainService`: Model retraining pipeline orchestration
- Event-driven anomaly notifications

## Performance Considerations

- Use `_heavy_sem` for compute-intensive endpoints
- Dashboard endpoints implement tiered caching:
  - In-memory cache (`_summary_cache`)
  - Redis cache (if configured)
- Batch operations limited by `MAX_IDS` environment variable

## Example Patterns

### Adding New ML Features
```python
# 1. Add feature to feature_preparation.py
# 2. Update ML model in optimized_model/
# 3. Add explanation support in explainability/
# 4. Trigger retraining via API
```

### Transaction Processing
```python
# Background scoring pattern
@app.post("/transactions")
async def create_transaction():
    tx = crud.create_transaction(db, transaction)
    await background_score_and_persist(tx.id, tx.user_id)
```