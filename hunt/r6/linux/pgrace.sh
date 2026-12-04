#!/bin/bash
# runs inside the container on the compose network; $1 = database name, $2 = workers
export TIKTOKEN_CACHE_DIR=/c/work/tk
cd /work2 2>/dev/null || mkdir -p /work2 && cd /work2
rm -rf rag_storage inputs; mkdir -p rag_storage inputs
export HOST=127.0.0.1 PORT=9700 WORKERS=$2 WORKING_DIR=/work2/rag_storage INPUT_DIR=/work2/inputs
export LLM_BINDING=openai LLM_BINDING_HOST=http://127.0.0.1:1/v1 LLM_BINDING_API_KEY=x LLM_MODEL=fake
export EMBEDDING_BINDING=openai EMBEDDING_BINDING_HOST=http://127.0.0.1:1/v1 EMBEDDING_BINDING_API_KEY=x EMBEDDING_MODEL=fake EMBEDDING_DIM=64 EMBEDDING_SEND_DIM=false
export LIGHTRAG_KV_STORAGE=PGKVStorage LIGHTRAG_VECTOR_STORAGE=PGVectorStorage LIGHTRAG_GRAPH_STORAGE=PGGraphStorage LIGHTRAG_DOC_STATUS_STORAGE=PGDocStatusStorage
export POSTGRES_HOST=host.docker.internal POSTGRES_PORT=15432 POSTGRES_USER=hunt POSTGRES_PASSWORD=hunt POSTGRES_DATABASE=$1
timeout 90 lightrag-gunicorn --workers $2 > /work2/g_$1.log 2>&1 &
G=$!
for i in $(seq 1 80); do curl -s -o /dev/null -w '%{http_code}' localhost:9700/health 2>/dev/null | grep -q 200 && break; kill -0 $G 2>/dev/null || break; sleep 1; done
sleep 3
echo "health=$(curl -s -o /dev/null -w '%{http_code}' localhost:9700/health) gunicorn_alive=$(kill -0 $G 2>/dev/null && echo yes || echo no) workers=$(pgrep -f 'gunicorn' | wc -l)"
grep -c "UniqueViolation\|DuplicateTable\|already exists" /work2/g_$1.log
grep -m3 "Worker failed to boot\|Failed to create table\|Shutting down: Master\|Reason:" /work2/g_$1.log
pkill -f lightrag-gunicorn; pkill -f gunicorn; sleep 2
