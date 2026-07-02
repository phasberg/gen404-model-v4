# gen404-model-v4

404-GEN subnet miner implementation.

This implementation turns an image prompt into a compact low-poly relief model. It
samples the prompt into a luminance grid, converts high-salience cells into
layered cuboids, and emits deterministic Three.js module code.

## Run

```bash
docker build -f docker/Dockerfile -t gen404-model-v4 .
docker run --rm -p 10006:10006 gen404-model-v4
```

## Verify

```bash
python3 -m py_compile miner_service.py generator.py verify_local.py
python3 verify_local.py
```
