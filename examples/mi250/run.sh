#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
test -r examples/mi250/mi250_gate.so || { echo "Run prepare.py first" >&2; exit 1; }
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MI250_DSV41_GATE_LIB="$PWD/examples/mi250/mi250_gate.so"
export MI250_DSV41_STAGE1=1 MI250_DSV41_WIDE=1 MI250_DSV41_KV_K2=1
export MI250_DSV41_LOCAL_ACT=1 MI250_DSV41_DRAFT_SPLIT=1 MI250_DSV41_COMPACT=1
export MI250_DSV41_PACK=1 MI250_DSV41_TILES=1 MI250_DSV41_POST=1
export MI250_DSV41_WAVES=1 MI250_DSV41_PREFILL=1
export HSA_NO_SCRATCH_RECLAIM=1 VLLM_NO_USAGE_STATS=1
exec python examples/mi250/serve.py --long-context --dspark --candidate-index \
    --grouped-experts --draft-update --max-images 64 "$@"
