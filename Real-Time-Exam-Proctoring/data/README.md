# Data

- `proctoring.db`: SQLite database (created by `python main.py setup`).
- `processed/evidence/`: encrypted event snapshots, deleted under the retention policy.
- `registered_faces/`: reserved. Face photos are **not** stored; only encrypted templates are kept in the database.
- `raw/`: put your own consented test images here for the notebooks.

Everything in this folder except these READMEs is git-ignored.
