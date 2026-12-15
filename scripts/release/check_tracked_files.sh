#!/usr/bin/env bash
# check_tracked_files.sh — Release gate for issue #9 (REL-01):
# fails if tracked files contain disallowed classes (media, archives,
# runtime data, local env files, symlinks) or deviate from the export manifest.
set -uo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || exit 1

fail=0

# 1) Disallowed extensions among tracked files.
while IFS= read -r f; do
  case "$f" in
    *[Mm][Pp]3|*[Mm]4[Aa]|*[Ww][Aa][Vv]|*[Ff][Ll][Aa][Cc]|*[Oo][Gg][Gg]|*[Oo][Pp][Uu][Ss]|*[Aa][Aa][Cc]|*[Mm][Pp]4|*[Mm]4[Vv]|*[Mm][Oo][Vv]|*[Ww][Ee][Bb][Mm]|*[Mm][Kk][Vv]|*[Zz][Ii][Pp]|*[Tt][Gg][Zz])
      echo "DISALLOWED media/archive tracked: $f"; fail=1 ;;
  esac
done < <(git ls-files)

# 2) Disallowed path prefixes.
while IFS= read -r f; do
  case "$f" in
    data/*|.private/*|.batch-tmp/*|output/*|output-*/*|*.env|*.private.json|*.local.json)
      echo "DISALLOWED runtime/private path tracked: $f"; fail=1 ;;
    .env.*)
      case "$f" in
        .env.example) ;;
        *) echo "DISALLOWED env file tracked: $f"; fail=1 ;;
      esac ;;
  esac
done < <(git ls-files)

# 3) No tracked symlinks (mode 120000).
if git ls-files -s | awk '$1=="120000"{print "TRACKED SYMLINK: " $4; f=1} END{exit !f}'; then
  fail=1
fi

# 4) Every tracked file must appear in the export manifest (as `path` or `path/`).
manifest="docs/release/export-manifest.md"
while IFS= read -r f; do
  if [ ! -e "$f" ]; then
    echo "MISSING TRACKED FILE: $f"; fail=1
  fi
  if ! grep -qF -- "\`$f\`" "$manifest"; then
    top="${f%%/*}"
    if [ "$top" != "$f" ] && grep -qF -- "\`$top/\`" "$manifest"; then
      continue
    fi
    echo "NOT IN EXPORT MANIFEST: $f"; fail=1
  fi
done < <(git ls-files)

if [ "$fail" -ne 0 ]; then
  echo "check_tracked_files: FAIL"
  exit 1
fi
echo "check_tracked_files: OK ($(git ls-files | wc -l | tr -d ' ') tracked files)"
