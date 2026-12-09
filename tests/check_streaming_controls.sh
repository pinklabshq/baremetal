#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Usage: check_streaming_controls.sh [check_streaming.sh]
#
# The three listings beside this script say what check_streaming.sh must catch:
# SVE under an `smstart za` alone, SVE after the `smstop sm` that leaves
# streaming mode, and SVE between the two, which is the one it must accept.
# Assembling them is enough; nothing runs, since a stray SVE instruction faults
# this CPU only on the path that reaches it. Exits 77 when clang or otool is
# missing.
set -u
here=$(dirname "$0")
check=${1:-$here/check_streaming.sh}
clang=$(xcrun --find clang 2>/dev/null) || exit 77
[ -x "$clang" ] || exit 77

out=$(mktemp -d "${TMPDIR:-/tmp}/streaming-controls.XXXXXX") || exit 1
trap 'rm -rf "$out"' EXIT

status=0
expect() {
    listing=$1
    want=$2
    object=$out/$(basename "$listing" .s).o
    if ! "$clang" -c "$here/sme/$listing" -o "$object"; then
        echo "$listing: does not assemble"
        status=1
        return
    fi
    sh "$check" "$object"
    got=$?
    if [ "$got" -eq 77 ]; then
        exit 77
    fi
    if [ "$got" -ne "$want" ]; then
        echo "$listing: check_streaming.sh exited $got, want $want"
        status=1
    fi
}

expect streaming.s 0
expect za-only.s 1
expect after-smstop.s 1
exit $status
