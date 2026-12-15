#!/usr/bin/env bash
# Local release gate: 0 clean, 2 forbidden content, 3 invocation or scan error.
set -u
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
wheel=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --root|--wheel)
      [ "$#" -ge 2 ] && [ -n "$2" ] || { echo "Missing argument: $1" >&2; exit 3; }
      if [ "$1" = --root ]; then root="$2"; else wheel="$2"; fi
      shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 3 ;;
  esac
done
command -v rg >/dev/null 2>&1 || { echo 'Missing rg' >&2; exit 3; }
[ -d "$root/src" ] && [ -d "$root/tests" ] || { echo 'Missing source directories' >&2; exit 3; }
# Strict substring match by design: also catches embedded references such as
# OPOS_Daily. Consequence: harmless words containing the substring (e.g.
# 'proposed') would also fail the gate in src/, tests/ and wheel content;
# keep this strict for release checks and adjust only deliberately.
pattern='DATEV|OPOS|Alexander'
scan() {
  local rc
  rg --no-config -n -i --text --hidden --no-ignore -g '!**/__pycache__/**' -g '!*.pyc' -g '!*.pyo' -- "$pattern" "$@"
  rc=$?
  case "$rc" in 0) return 2 ;; 1) return 0 ;; *) return 3 ;; esac
}
scan "$root/src" "$root/tests"
rc=$?
[ "$rc" -eq 0 ] || exit "$rc"
if [ -n "$wheel" ]; then
  [ -f "$wheel" ] || { echo 'Missing wheel' >&2; exit 3; }
  tmp="$(mktemp -d)" || exit 3
  trap 'rm -rf "$tmp"' EXIT
  python_tmp="$tmp"
  python_wheel="$wheel"
  if command -v cygpath >/dev/null 2>&1; then
    python_tmp="$(cygpath -w "$tmp")"
    python_wheel="$(cygpath -w "$wheel")"
  fi
  "${AUDIOANALYSIS_CI_PYTHON:-python3}" -I - "$python_wheel" "$python_tmp" <<'PY'
import sys, zipfile
from pathlib import PurePosixPath
try:
    with zipfile.ZipFile(sys.argv[1]) as archive:
        names = archive.namelist()
        for name in names:
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name:
                raise ValueError('unsafe wheel member')
            if '.private' in path.parts or '.local' in path.name or path.name.endswith('.private.json'):
                print(f'Private wheel member: {name}', file=sys.stderr)
                sys.exit(2)
        if not names or archive.testzip() is not None:
            raise ValueError('empty or corrupt wheel')
        archive.extractall(sys.argv[2])
except (OSError, ValueError, zipfile.BadZipFile, RuntimeError) as exc:
    print(f'Invalid wheel: {exc}', file=sys.stderr)
    sys.exit(3)
PY
  rc=$?
  [ "$rc" -eq 0 ] || exit "$rc"
  rg --no-config -n -i --text --hidden --no-ignore -- "$pattern" "$tmp"
  rc=$?
  case "$rc" in 0) exit 2 ;; 1) ;; *) exit 3 ;; esac
fi
echo 'check_forbidden_strings: OK'
