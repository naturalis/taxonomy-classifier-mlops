#!/usr/bin/env bash
set -euo pipefail

###############################################################################
# migrate-embeddings.sh
#
# Copies all embeddings blobs from stolargefilesdeva8usci (referencedata and
# sequences containers) to stoembedaiseqdevdl31x0 (embeddings container).
#
# The redundant /embeddings/ path component is stripped in the destination
# because the target container is already named "embeddings".
#
# Usage:
#   ./migrate-embeddings.sh              # dry-run (prints planned copies)
#   ./migrate-embeddings.sh --execute    # perform the actual copy
###############################################################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SRC_ACCOUNT="stolargefilesdeva8usci"
DST_ACCOUNT="stoembedaiseqdevdl31x0"
DST_CONTAINER="embeddings"

SRC_BASE="https://${SRC_ACCOUNT}.blob.core.windows.net"
DST_BASE="https://${DST_ACCOUNT}.blob.core.windows.net/${DST_CONTAINER}"

DRY_RUN=true
if [[ "${1:-}" == "--execute" ]]; then
    DRY_RUN=false
fi

# Ensure Azure CLI is authenticated
if ! az account show &>/dev/null; then
    echo "ERROR: Not logged in to Azure. Run 'az login' first."
    exit 1
fi

export AZCOPY_AUTO_LOGIN_TYPE=AZCLI

# Each entry: "<source-container> <source-blob-path> <dest-blob-path>"
# The dest path strips the /embeddings/ component and prepends the source container name.
COPY_MANIFEST=(
    "referencedata UNITE/20250219/embeddings/barcodemamba/UNITE_public_all_19.02.2025.npz referencedata/UNITE/20250219/barcodemamba/UNITE_public_all_19.02.2025.npz"
    "referencedata UNITE/20250219/embeddings/omni-dna-20m/UNITE_public_all_19.02.2025.npz referencedata/UNITE/20250219/omni-dna-20m/UNITE_public_all_19.02.2025.npz"
    "referencedata samples/BOLD/20260327/embeddings/omni-dna-20m/BOLD_10k_sample.npz referencedata/samples/BOLD/20260327/omni-dna-20m/BOLD_10k_sample.npz"
    "referencedata samples/UNITE/20250219/embeddings/omni-dna-20m/unite_sample_1k.npz referencedata/samples/UNITE/20250219/omni-dna-20m/unite_sample_1k.npz"
    "sequences ITS/20260212/embeddings/barcodemamba/ITS_2026-02-12.npz sequences/ITS/20260212/barcodemamba/ITS_2026-02-12.npz"
    "sequences ITS/20260212/embeddings/omni-dna-20m/ITS_2026-02-12.npz sequences/ITS/20260212/omni-dna-20m/ITS_2026-02-12.npz"
    "sequences samples/ITS/20260212/embeddings/omni-dna-20m/its_query_sample_1k.npz sequences/samples/ITS/20260212/omni-dna-20m/its_query_sample_1k.npz"
)

total=${#COPY_MANIFEST[@]}
passed=0
failed=0

echo "==========================================="
echo " Embeddings migration: ${SRC_ACCOUNT} -> ${DST_ACCOUNT}/${DST_CONTAINER}"
if $DRY_RUN; then
    echo " MODE: DRY-RUN (pass --execute to copy)"
else
    echo " MODE: EXECUTE"
fi
echo " Total blobs: ${total}"
echo "==========================================="
echo ""

for entry in "${COPY_MANIFEST[@]}"; do
    read -r src_container src_blob dst_blob <<< "$entry"

    src_url="${SRC_BASE}/${src_container}/${src_blob}"
    dst_url="${DST_BASE}/${dst_blob}"

    echo "--- [$((passed + failed + 1))/${total}] ---"
    echo "  SRC: ${src_url}"
    echo "  DST: ${dst_url}"

    if $DRY_RUN; then
        echo "  STATUS: SKIPPED (dry-run)"
        echo ""
        continue
    fi

    if azcopy copy "$src_url" "$dst_url" --put-md5; then
        # Verify destination blob exists and get its size
        dst_size=$(az storage blob show \
            --account-name "$DST_ACCOUNT" \
            --container-name "$DST_CONTAINER" \
            --name "$dst_blob" \
            --auth-mode login \
            --query "properties.contentLength" \
            -o tsv 2>/dev/null || echo "0")

        src_size=$(az storage blob show \
            --account-name "$SRC_ACCOUNT" \
            --container-name "$src_container" \
            --name "$src_blob" \
            --auth-mode login \
            --query "properties.contentLength" \
            -o tsv 2>/dev/null || echo "-1")

        if [[ "$dst_size" -eq "$src_size" && "$dst_size" -gt 0 ]]; then
            echo "  STATUS: PASS (${dst_size} bytes)"
            passed=$((passed + 1))
        else
            echo "  STATUS: FAIL (size mismatch: src=${src_size}, dst=${dst_size})"
            failed=$((failed + 1))
        fi
    else
        echo "  STATUS: FAIL (azcopy error)"
        failed=$((failed + 1))
    fi
    echo ""
done

echo "==========================================="
echo " Results: ${passed} passed, ${failed} failed, ${total} total"
if $DRY_RUN; then
    echo " (dry-run — no data was copied)"
fi
echo "==========================================="

if [[ $failed -gt 0 ]]; then
    exit 1
fi
