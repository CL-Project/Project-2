#!/usr/bin/env bash
# X1.6: retrain w2v and ft at seeds 43, 44, 45 into their own roots.
#
# D09 says gensim is not bit-exact with workers=8 and promised the run-to-run
# spread instead of a reproduction claim.  Each root is separate so nothing can
# overwrite the frozen vectors (X0.4).  Run sequentially: a fastText model holds
# a 2.4 GB n-gram table and AGENTS.md section 4 forbids two at once.
#
# A trained root is 12 GB, but 9 GB of that is the n-gram tables, which
# evaluation never loads (D26: it uses the exported `*.vocab.kv` instead).  Each
# root is therefore trimmed to the evaluation-relevant files right after its
# four models finish, which keeps three roots inside the 22 GB left on this
# machine.  The full model is kept so `*_ngrams*` can be regenerated if a future
# step genuinely needs subword lookups.
set -euo pipefail
cd "$(dirname "$0")/../.."

for seed in 43 44 45; do
  root="$HOME/x16-seed-$seed"
  for system in w2v ft; do
    for lang in hi en; do
      if [ -f "$root/$system.$lang.summary.json" ]; then
        echo "=== skip seed=$seed $system.$lang (exists) ==="
        continue
      fi
      echo "=== seed=$seed system=$system lang=$lang ==="
      systemd-inhibit --what=idle:sleep:handle-lid-switch \
        uv run python scripts/train_static.py \
          --system "$system" --lang "$lang" --seed "$seed" \
          --static-root "$root" --log-level INFO
    done
  done
  # Drop the n-gram tables; evaluation loads `*.vocab.kv` (D26).
  if compgen -G "$root/ft.*.summary.json" > /dev/null; then
    rm -f "$root"/*ngrams*
    echo "=== trimmed $root to $(du -sh "$root" | cut -f1) ==="
  fi
done
echo "X1.6 training complete"

