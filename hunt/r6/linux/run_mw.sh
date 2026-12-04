#!/bin/bash
# runs inside the container
cd /app
python hunt/r5/corpus.py > /work/vocab.json
python hunt/r5/fake_openai.py --port 18950 --vocab /work/vocab.json > /work/fake.log 2>&1 &
sleep 3
python hunt/r6/mw.py "$@"
