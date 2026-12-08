#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Usage: check_isb.sh <library>
#
# A counter read without the barrier before it still returns plausible
# numbers, so no timing test can catch one. This reads the built library's
# instructions instead: bm_cpu_ticks must be an isb followed by the mrs of
# CNTVCT_EL0, and so must every copy of that read the compiler inlined
# elsewhere. Exits 77, which ctest reads as a skip, when otool is missing.

lib=$1
otool=$(xcrun --find otool 2>/dev/null) || exit 77
[ -x "$otool" ] || exit 77

"$otool" -tV "$lib" | awk '
    /^_bm_cpu_ticks:$/ { in_ticks = 1; next }
    /^_[A-Za-z0-9_]+:$/ { in_ticks = 0 }
    {
        op = $2
        if (op == "mrs" && $NF == "CNTVCT_EL0") {
            reads++
            if (previous != "isb") {
                printf "counter read without isb before it: %s\n", $0
                bad++
            } else if (in_ticks) {
                ticks_ok = 1
            }
        }
        previous = op
    }
    END {
        if (!ticks_ok) {
            print "bm_cpu_ticks holds no isb followed by mrs of CNTVCT_EL0"
            exit 1
        }
        printf "%d counter reads, each behind an isb\n", reads
        exit bad != 0
    }'
