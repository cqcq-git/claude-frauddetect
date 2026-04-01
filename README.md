# claude-frauddetect

> Fraud detection example code built with Claude — demonstrating how AI-assisted development can be applied to financial crime prevention.

## Overview

This repository contains an end-to-end fraud detection pipeline built as a reference implementation. It covers data preprocessing, model training, evaluation, and reporting, organized as a clean Python project with Jupyter notebooks for exploration.

## Repository Structure

```
claude-frauddetect/
├── data/           # Raw and processed datasets
├── models/         # Trained model artifacts
├── notebooks/      # Jupyter notebooks for exploration and analysis
├── reports/        # Generated reports and evaluation outputs
├── src/            # Source code (pipeline, features, model logic)
├── tests/          # Unit and integration tests
├── CLAUDE.md       # Instructions for Claude Code when working in this repo
├── requirements.txt
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
git clone https://github.com/cqcq-git/claude-frauddetect.git
cd claude-frauddetect
pip install -r requirements.txt
```

### Running the Notebooks

```bash
jupyter notebook notebooks/
```

### Running Tests

```bash
pytest tests/
```

## Usage with Claude Code

This repo includes a `CLAUDE.md` file that gives Claude Code context about the project structure, conventions, and workflows. If you're using Claude Code to work on this repo:

```bash
cd claude-frauddetect
claude
```

Claude will automatically pick up `CLAUDE.md` and understand the project layout, making it easier to ask it to add features, debug issues, or extend the pipeline.

## Contributing

Pull requests are welcome. For significant changes, please open an issue first to discuss what you'd like to change. Make sure to update tests as appropriate.

## License

This project is intended as example/reference code. See the repository for license details.
