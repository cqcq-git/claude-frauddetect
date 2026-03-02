# tests/

Unit and integration tests for `src/` modules.

## Conventions

- Mirror the `src/` structure: `tests/features/`, `tests/models/`, etc.
- Use `pytest` as the test runner
- Fixtures and shared utilities go in `conftest.py`
- Aim for coverage on all public functions in `src/`

## Running Tests

```bash
pytest tests/
```
