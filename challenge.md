# Individualized engineering exercise — 22I-1065

> Exercise text: not received by the time of this commit. If issued later, it will be added here.
> Below: a real incident diagnosed and fixed during the lab, using the same method.

## Incident: CI/CD image publication failed
### Diagnosis
- Symptom: GitHub Actions job "Build, smoke-test and publish image" failed; tests job passed.
- Evidence: log of step "Push versioned image": layers "Pushed", then `error from registry: denied`,
  `Process completed with exit code 1`. Build and smoke-test steps were green.
- Hypothesis: image is fine; the workflow token lacks permission to write packages to GHCR.
- Root cause: repository "Workflow permissions" were read-only, so GITHUB_TOKEN could not push to ghcr.io
  (workflow already requests `packages: write`, but the repository setting overrides it).

### Fix / verification
- Change: Settings -> Actions -> General -> Workflow permissions -> "Read and write"; re-ran failed jobs.
  No source change needed (commit 213b4f6 unchanged).
- Verification: re-run of CI/CD #1 green; image ghcr.io/samiyasaleem/nvda-22i-1065 published with tags
  1.0.0, sha-213b4f6, latest.
- Prevention: README documents the required setting; workflow uses least-privilege `packages: write`
  and lowercase image names; no registry secrets in source.

## Second incident: training failed on host
- Symptom: `python -m nvda.train` -> `FileNotFoundError: /data/nvda.csv`.
- Root cause: DATASET_PATH default is the container mount path (/data); on the host the DVC file is data/nvda.csv.
- Fix/verification: `export DATASET_PATH=data/nvda.csv` -> nvda-v1 (data-v1, MLflow run b501c123...) and
  nvda-v2 (data-v2, run acf83baf...) PROMOTED.
- Prevention: README/Makefile run training inside the container (`make train`) where the path is correct.
