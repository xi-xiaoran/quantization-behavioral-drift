#!/usr/bin/env bash
#SBATCH --job-name=ovm_A80_release
#SBATCH --partition=YOUR_PARTITION
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=/path/to/root/workspace/open_vocab_v1/a10080_causal_sidecar_20260816/logs/release_%j.out
#SBATCH --error=/path/to/root/workspace/open_vocab_v1/a10080_causal_sidecar_20260816/logs/release_%j.err

set -euo pipefail

CJOB=8254042

echo "AUTO_RELEASE_START=$(date -Is)"

for i in $(seq 52 74); do
    echo "RELEASE ${CJOB}_${i}"
    scontrol release "${CJOB}_${i}" || true
done

echo
echo "VERIFY_RELEASE:"

BAD=0

for i in $(seq 52 74); do
    x="$(scontrol show job "${CJOB}_${i}" -o 2>/dev/null || true)"

    if [[ -z "$x" ]]; then
        # It may already have completed/reused extremely quickly.
        echo "${CJOB}_${i} NOT_ACTIVE"
        continue
    fi

    state="$(sed -n 's/.*JobState=\([^ ]*\).*/\1/p' <<<"$x")"
    reason="$(sed -n 's/.*Reason=\([^ ]*\).*/\1/p' <<<"$x")"

    echo "${CJOB}_${i} $state $reason"

    if [[ "$reason" == "JobHeldUser" ]]; then
        BAD=1
    fi
done

if [[ "$BAD" -ne 0 ]]; then
    echo "AUTO_RELEASE_VERIFY_FAIL=true"
    exit 2
fi

echo "A10080_SIDECAR_ORIGINAL_RELEASE_PASS=true"
