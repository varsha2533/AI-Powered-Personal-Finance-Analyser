#!/bin/bash

# Docker run script for AI Personal Finance Analyzer
set -e

echo "Starting AI Personal Finance Analyzer with Docker..."

# Check if models directory exists
if [ ! -d "../models" ]; then
    echo "Warning: models directory not found at ../models"
    echo "Please ensure the models directory is present before running"
fi

# Build and start services
docker-compose down
docker-compose build --no-cache
docker-compose up -d

echo "Services are starting..."
echo "API will be available at: http://localhost:8000"
echo "PostgreSQL: localhost:5432"
echo "Redis: localhost:6379"
echo ""
echo "To view logs: docker-compose logs -f"
echo "To stop: docker-compose down"
