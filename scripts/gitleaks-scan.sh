#!/usr/bin/env bash
# Scan the repository for secrets and Azure identifiers using Gitleaks.
#
# By default this scans only git-tracked files (respecting .gitignore), so
# local-only files such as *.tfvars do not produce findings. Use --history to
# scan the full commit history instead.
#
# Usage:
#   scripts/gitleaks-scan.sh [--history] [--report PATH]
#
# Examples:
#   scripts/gitleaks-scan.sh                 # tracked working tree (default)
#   scripts/gitleaks-scan.sh --history       # full git history
#   scripts/gitleaks-scan.sh --report gitleaks-report.json
#
# Exit code is non-zero when findings are detected (Gitleaks default).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CONFIG="${REPO_ROOT}/.gitleaks.toml"
MODE="tracked"
REPORT_PATH=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --history) MODE="history"; shift ;;
    --report) REPORT_PATH="${2:?--report requires a path}"; shift 2 ;;
    -h | --help)
      sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! command -v gitleaks >/dev/null 2>&1; then
  echo "gitleaks is not installed or not on PATH." >&2
  echo "It is installed by .devcontainer/post-create.sh; rebuild the dev container or install it manually." >&2
  exit 127
fi

REPORT_ARGS=()
if [[ -n "${REPORT_PATH}" ]]; then
  REPORT_ARGS=(--report-format json --report-path "${REPORT_PATH}")
fi

if [[ "${MODE}" == "history" ]]; then
  echo "==> Scanning full git history..."
  exec gitleaks detect --source . --config "${CONFIG}" --redact -v "${REPORT_ARGS[@]}"
fi

# Tracked-only scan: copy the *current working-tree contents* of git-tracked
# files into a temp dir and scan that.
#
# Why not 'git archive HEAD'? That exports the last commit, so it would miss
# uncommitted/staged changes (including secrets newly introduced in a PR).
# Why not '--no-git --source .'? That walks the filesystem ignoring .gitignore,
# so local-only files (e.g. *.tfvars, .env) would show up.
#
# 'git ls-files' yields exactly the tracked paths (committed files plus staged
# additions), and piping them through tar copies their live on-disk contents.
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> Copying current contents of git-tracked files..."
git ls-files -z | tar --null --files-from=- -cf - | tar -xf - -C "${TMP_DIR}"

echo "==> Scanning tracked working tree (gitignored files excluded)..."
gitleaks detect --source "${TMP_DIR}" --no-git --config "${CONFIG}" --redact -v "${REPORT_ARGS[@]}"
