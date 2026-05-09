# Docker Setup for AI Personal Finance Analyzer

## Prerequisites
- Docker Desktop installed and running
- Ensure ports 5432, 6379, and 8000 are available

## Quick Start

1. **Stop any local PostgreSQL/Redis services:**
   ```bash
   brew services stop postgresql redis || true
   pkill postgres redis-server || true
   ```

2. **Start the stack:**
   ```bash
   cd docker
   ./run.sh
   ```

3. **Verify services:**
   ```bash
   docker ps
   curl http://localhost:8000/health
   ```

## Services
- **API**: http://localhost:8000
- **PostgreSQL**: localhost:5432
- **Redis**: localhost:6379

## Configuration
- API has ML disabled (`APP_DISABLE_MODEL_IN_API=1`)
- Worker has ML enabled (`DISABLE_ML=0`, `APP_DISABLE_MODEL_IN_API=0`)
- Models are mounted from `../models` directory

## Troubleshooting

If Docker shows filesystem errors:
1. Restart Docker Desktop
2. Run `docker system prune -f`
3. Try again

## Environment Variables
All containers use:
- `POSTGRES_HOST=postgres`
- `REDIS_HOST=redis`
- `MODEL_PATH=/app/models/optimized_ensemble/v1_optimized_20250903_120452/`
