# Contributing

Issues and pull requests are welcome.

1. Fork the repo and create a branch.
2. `pip install -e ".[dev]"`
3. Add tests for new behaviour; run `pytest -q`.
4. Open a pull request that describes the problem and the change.

Please keep the core dependency-light (NumPy / pandas / scikit-learn) so the
toolkit stays easy to reuse in teaching, government and NGO settings.
