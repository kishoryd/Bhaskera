# Sourced by bhaskera-activate.sh at the start of every job: what a compute node needs and does not have itself.
#
# C headers. Triton (used by the Liger kernels, bitsandbytes and torch.compile) builds a small C module with gcc the first time a
# GPU kernel runs. Some clusters strip /usr/include from the compute-node image, and gcc then stops at "stdlib.h: No such file".
# The install keeps a copy of the login node's headers in <install>/c-headers (slurm/install-c-headers.sh); it is used only
# on a node that has no headers of its own and runs the same C library version the copy was taken from.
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
