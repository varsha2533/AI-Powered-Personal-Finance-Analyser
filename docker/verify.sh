#!/bin/bash

# Verification script for Docker setup
set -e

echo "=== Verifying Docker Services ==="

# Check if containers are running
echo "1. Checking running containers:"
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"

echo ""
echo "2. Testing API health:"
curl -s http://localhost:8000/health | jq '.' || echo "API not responding"

echo ""
echo "3. Testing PostgreSQL connection:"
docker exec docker-postgres-1 pg_isready -U postgres || echo "PostgreSQL not ready"

echo ""
echo "4. Testing Redis connection:"
docker exec docker-redis-1 redis-cli ping || echo "Redis not responding"

echo ""
echo "5. Checking worker logs (last 10 lines):"
docker logs docker-worker-1 --tail 10 2>/dev/null || echo "Worker not found"

echo ""
echo "=== Verification Complete ==="
