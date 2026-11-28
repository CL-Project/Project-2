#!/usr/bin/env bash
# X1.6: retrain w2v and ft at seeds 43, 44, 45 into their own roots.
#
# D09 says gensim is not bit-exact with workers=8 and promised the run-to-run
# spread instead of a reproduction claim.  Each root is separate so nothing can
# overwrite the frozen vectors (X0.4).  Run sequentially: a fastText model holds
# a 2.4 GB n-gram table and AGENTS.md section 4 forbids two at once.
set -euo pipefail
cd "$(dirname "$0")/../.."

for seed in 43 44 45; do
  for system in w2v ft; do
    for lang in hi en; do
      root="$HOME/x16-seed-$seed"
      echo "=== seed=$seed system=$system lang=$lang root=$root ==="
      systemd-inhibit --what=idle:sleep:handle-lid-switch \
        uv run python scripts/train_static.py \
          --system "$system" --lang "$lang" --seed "$seed" \
          --static-root "$root" --log-level INFO
    done
  done
done
echo "X1.6 training complete"
