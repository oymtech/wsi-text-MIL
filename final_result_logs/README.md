# Final Result Logs

- Root-level `*.log`: canonical best logs for our main methods used in `docs/compare.md`.
- `baselines/<CANCER>/`: curated comparison-method logs aligned to `docs/compare.md`.
- `log_index.csv`: quick lookup table for paper writing and result tracing.

## Notes

- All tables should default to 5-fold sample standard deviation (`n-1`) when reporting `mean ± std`.
- KIRC/LIHC/LUAD/LUSC columns in `docs/compare.md` already match the selected logs directly on final `Mean c-index` with 5-fold sample std.
- UCEC rows in `docs/compare.md` currently match the selected logs on final `Mean c-index`; if their displayed `std` is revised later, it should also follow 5-fold sample std.
- `PatchGCN` was synchronized to the `baseline_logs/expanded_compare_queue/` and `baseline_logs/ucec_compare_queue/` sources used by `docs/compare.md`, not the later `final_weight_runs/` replay logs.
