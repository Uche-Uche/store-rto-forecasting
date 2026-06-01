# Data Access

This project expects the competition training file at:

```text
train_2.csv
```

The file is intentionally not committed to this public portfolio repository because it may be covered by the competition's data-sharing terms. To reproduce the full final submission, place the original `train_2.csv` in the project root and run:

```bash
python solution.py
```

For a quick code-path check without regenerating the full official submission:

```bash
python solution.py --fast --output-path smoke_submission.csv --no-test-copy
```
