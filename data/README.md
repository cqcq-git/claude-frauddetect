# data/

Root data directory. Contains raw inputs and (future) processed/transformed outputs.

## Structure

```
data/
├── raw/        # Immutable raw source data — never modified directly
└── processed/  # (future) Cleaned and feature-engineered datasets
```

Do not commit large files to version control. Use `.gitignore` to exclude CSVs and other binary data.
