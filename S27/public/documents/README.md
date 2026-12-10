# S27 Course Documents

Canonical storage for Spring 2027 (`S27`) static course materials. All paths referenced in `S27/pages/tables_data/*.yaml` resolve relative to `S27/`.

## Directory Structure

- `slides/` — Published lecture slide PDFs (e.g. `lec01_intro.pdf`).
- `slides/inbox/` — Discord bot / automation intake queue before approval.
- `readings/` — Supplemental reading PDFs referenced in `lectures.yaml`.
- `labs/` — Lab/recitation notebooks and handouts.
- `bootcamps/` — Bootcamp materials.
- `recitation_0/` — Recitation 0 topic folders (`0.1`–`0.27`).

## DevEx & Verification

1. **Slide Naming**: Use `lec01_...pdf` or `lecture_01_...pdf` so automated slide ingestion matches the lecture number.
2. **Rebuild & Validate**: After adding files or updating `S27/pages/tables_data/*.yaml`, run:

   ```bash
   python S27/pages/tables_data/generate_table.py
   ```

   To fail on any missing `documents/...` target, pass `--strict-docs`:

   ```bash
   python S27/pages/tables_data/generate_table.py --strict-docs
   ```
