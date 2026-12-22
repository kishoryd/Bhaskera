#!/usr/bin/env bash
# Copy this host's C headers into <install>/c-headers for compute nodes that have none.
#
#     bash install-c-headers.sh <install folder>
set -euo pipefail
PREFIX="${1:?usage: install-c-headers.sh <install prefix>}"
if [[ ! -e /usr/include/stdlib.h ]]; then
    echo "   this host has no C headers either (/usr/include/stdlib.h): nothing to copy"
    exit 0
fi
dest="$PREFIX/c-headers"
tmp="$(mktemp -d "$PREFIX/.c-headers.XXXXXX")"
cp -a /usr/include "$tmp/include"
getconf GNU_LIBC_VERSION > "$tmp/GLIBC"
chmod -R a+rX "$tmp"
rm -rf "$dest.old"; [[ -d "$dest" ]] && mv "$dest" "$dest.old"
mv "$tmp" "$dest"; rm -rf "$dest.old"
echo "   C headers of $(cat "$dest/GLIBC") copied to $dest ($(du -sh "$dest" | cut -f1))"
