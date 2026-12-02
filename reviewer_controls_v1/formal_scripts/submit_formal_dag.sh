#!/usr/bin/env bash
echo "ERROR: legacy formal DAG submitter disabled after 2026-08-12 recovery." >&2
echo "It used an invalid CPU partition and over-coupled A/B/C dependencies." >&2
echo "Do not resubmit the original DAG." >&2
exit 64
