#!/usr/bin/env bash
# Keep a copy of this host's C headers in <install>/c-headers, for compute nodes whose image has none.
#
#     bash install-c-headers.sh /home/apps/bhaskera/1.0.0
#
# Triton compiles a small C module with gcc when a GPU kernel first runs (Liger kernels, bitsandbytes, torch.compile). On a node
# without /usr/include that fails with "stdlib.h: No such file or directory". Run this on a login node of the same OS release
# as the compute nodes; scripts/job_env.sh points gcc at the copy only on nodes that lack headers and run the same C library.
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
