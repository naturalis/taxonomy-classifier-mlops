# Scripts

- [generate_sample_data.py](generate_sample_data.py) generates the deterministic, synthetic
  sample dataset under `samples/` (reference, query, and ground-truth tables) used by the
  blueprint's golden path. See [samples/README.md](../samples/README.md).

  ```bash
  python scripts/generate_sample_data.py --out samples
  ```

- [gitleaks-scan.sh](gitleaks-scan.sh) scans the repository for secrets and Azure identifiers using Gitleaks and the rules in [.gitleaks.toml](../.gitleaks.toml):
	- By default scans the current working-tree contents of git-tracked files (respects `.gitignore`), so uncommitted/staged changes are included while local-only files such as `*.tfvars` do not produce findings.
	- `--history` scans the full commit history instead.
	- `--report PATH` writes a JSON report to `PATH`.
	- Exits non-zero when findings are detected.

	- How to run:

		```bash
		scripts/gitleaks-scan.sh                 # tracked working tree (default)
		scripts/gitleaks-scan.sh --history       # full git history
		scripts/gitleaks-scan.sh --report gitleaks-report.json
		```

- [register_run_assets.py](register_run_assets.py) registers a completed pipeline run's folder outputs as [ADR 004](../docs/adr/adr_004_dataset_versioning.md)-tagged Azure ML data assets, so lineage is visible in the Data catalog as registry tags, complementing the in-artifact `lineage.json` sidecars:
	- Reads the marker, reference DB, split seed, and deterministic output paths from the pipeline job YAML; adds `aml_run_id`, `pipeline_git_commit`, `created_at`, and an `upstream_dataset` link for derived assets.
	- Registers via `az ml data create --tags`; requires an authenticated `az ml` CLI (defaults or `--subscription`/`--resource-group`/`--workspace`).

	- How to run:

		```bash
		# Preview the az commands
		python scripts/register_run_assets.py --job jobs/mlops_smoke.yml \
			--aml-run-id <parent-run-id> --dry-run

		# Register the tagged assets for a completed run
		python scripts/register_run_assets.py --job jobs/mlops_smoke.yml \
			--aml-run-id <parent-run-id>
		```
