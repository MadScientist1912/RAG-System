## Contributing

### Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

### Run
```bash
docker compose up -d
lrag ingest --source data/source_docs
lrag serve
lrag dashboard
```

### Testing
```bash
pytest -q
```
