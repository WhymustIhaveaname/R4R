#!/bin/bash
# Tasks of contact_speed.py, one process per (scene, method), one at a time: the timing wants the machine to itself.
# Run from exp5_cloth:  bash runs/contact_speed_all.sh [scene:method ...] > logs/contact_speed.log 2>&1
# (default: every scene and method; e.g. "drape:gs drape:mjw" for two of them, as split over two machines)
set -u
PY=${PY:-../.venv/bin/python}
pairs=${@:-lift:gs lift:mj lift:mjw lift:mjw0 drape:gs drape:mj drape:mjw drape:mjw0}
for pair in $pairs; do
  scene=${pair%%:*}; method=${pair##*:}
  ids=$($PY - "$scene" "$method" <<'PYEOF'
import sys
sys.path.insert(0, ".")
from runs.contact_speed import tasks
print(" ".join(str(i) for i, t in enumerate(tasks()) if t[0] == sys.argv[1] and t[1] == sys.argv[2]))
PYEOF
)
  echo "== $scene $method: $(echo $ids | wc -w) tasks, $(date -u +%H:%M:%S)"
  $PY runs/contact_speed.py --task $ids
done
echo "== all done $(date -u +%H:%M:%S)"
