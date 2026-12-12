#!/usr/bin/env bash
# Optional isolated CPython bootstrap for hosts whose system Python is too old.
set -euo pipefail
: "${AICUP_DATA_ROOT:?Set a task data root}"
root=$(realpath -m -- "$AICUP_DATA_ROOT")
[[ "$root" != / ]] || exit 2
[[ $(uname -m) == x86_64 && $(uname -s) == Linux ]] || {
    echo 'This pinned Python artifact is Linux x86-64 only'; exit 2;
}
target="$root/python/cpython-3.11.18-20261110"
archive="$root/bootstrap/cpython-3.11.18-linux.tar.gz"
sha=3288c54cea3db350052019b3f8b558dd8a3da8afa6fda573f5fd2bcb37635b4a
url='https://github.com/astral-sh/python-build-standalone/releases/download/20261110/cpython-3.11.18%2B20261110-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz'
[[ ! -e "$target" ]] || { echo 'Refusing to overwrite existing Python target'; exit 2; }
mkdir -p -- "$root/bootstrap" "$root/python"
if [[ ! -f "$archive" ]]; then
    curl --fail --location --limit-rate 3000000 "$url" -o "$archive.part"
    printf '%s  %s\n' "$sha" "$archive.part" | sha256sum --check
    mv -- "$archive.part" "$archive"
fi
printf '%s  %s\n' "$sha" "$archive" | sha256sum --check
mkdir -- "$target"
tar -xzf "$archive" --strip-components=1 -C "$target"
"$target/bin/python3.11" --version
echo "PYTHON_BIN=$target/bin/python3.11"
