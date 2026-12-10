#!/usr/bin/env bash
# The LTOM tests the place-preferences work touches (HumanBook, file, memory-graph sync, recall publisher).
set -euo pipefail
cd "$(dirname "$0")/${LTOM_TEST_BUILD:-build}"
for t in test_human test_repertory_io test_repertory test_human_graph test_recall_publisher test_pref_publisher; do ./$t; done
