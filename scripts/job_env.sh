# Sourced by bhaskera-activate.sh at the start of every job: what a compute node needs and does not have itself.
# Sourced at the start of every job: uses the install's copy of C headers on nodes that have none.
_bh_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
_bh_hdr="${BHASKERA_HOME:-$_bh_root}/c-headers"
if [[ ! -e /usr/include/stdlib.h && -e "$_bh_hdr/include/stdlib.h" ]]; then
    if [[ "$(getconf GNU_LIBC_VERSION 2>/dev/null)" == "$(cat "$_bh_hdr/GLIBC" 2>/dev/null)" ]]; then
        export C_INCLUDE_PATH="$_bh_hdr/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
    else
        echo "warning: this node has no C headers and runs $(getconf GNU_LIBC_VERSION 2>/dev/null), but the copy in $_bh_hdr is for" \
             "$(cat "$_bh_hdr/GLIBC" 2>/dev/null); GPU kernels built by Triton (Liger) cannot be compiled here" >&2
    fi
fi
unset _bh_root _bh_hdr
