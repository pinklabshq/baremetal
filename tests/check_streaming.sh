#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Usage: check_streaming.sh <binary>...
#
# This CPU runs SVE and SME instructions only in streaming mode, and a stray
# one outside it faults only on the path that reaches it. This reads the built
# instructions instead, function by function and in instruction order: state
# starts off, `smstart` and `smstart sm` turn it on, `smstop` and `smstop sm`
# turn it off, and `smstart za` on its own turns on nothing but ZA. Every
# z-register, predicate or vector-length instruction seen while streaming is
# off is reported, so SVE before the smstart of a function, after its smstop,
# or under an `smstart za` alone all fail. ZA saves and the streaming vector
# length (str za, ldr za, addsvl, rdsvl) are left out: SME runs them in normal
# mode too, and the compiler's own ZA save routines rely on that.
#
# Every function that needs streaming mode enters it itself, which is what the
# library's routines do; a hand-written streaming function that assumes
# streaming mode is already on would be reported. Exits 77, which ctest reads
# as a skip, when otool is missing.
#
# Four binaries are read at a time, started in argument order, so list the
# largest first. Each binary's output is held until all are done and then
# printed in argument order, the same as reading them one after another.
otool=$(xcrun --find otool 2>/dev/null) || exit 77
[ -x "$otool" ] || exit 77

program='
        # Every line sve() matches must also match the first pattern rule
        # below, which skips all other lines before the per-line work.
        function sve(line) {
            return line ~ /[ ,{]z[0-9]+\./ ||
                   line ~ /[ ,]z[0-9]+(,| *$)/ ||
                   line ~ /[ ,]p[0-9]+(\/[zm]|\.[bhsd]|[ ,\]])/ ||
                   line ~ /[ ,]pn[0-9]+/ ||
                   line ~ /^(ptrue|pfalse|whilel[ot]|cnt[bhwd]|addvl|rdvl)[ \t]/
        }
        function enters(args) {
            return args == "" || args ~ /sm/
        }
        function finish() {
            if (name == "") {
                return
            }
            if (entered) {
                streaming++
            }
            if (bad != "") {
                printf "%s: %s runs %s outside streaming mode\n", binary, name, bad
                bad_count++
            }
        }
        # Only labels, smstart, smstop and lines sve() can match change
        # the result; this matches a superset of them.
        !/[zp][0-9]|pn[0-9]|smst|^_|ptrue|pfalse|whilel|cnt[bhwd]|addvl|rdvl/ {
            next
        }
        /^_[A-Za-z0-9_$.]+:$/ {
            finish()
            name = $1
            bad = ""
            entered = 0
            on = 0
            next
        }
        {
            line = $0
            sub(/^[0-9a-f]+[ \t]+/, "", line)
            split(line, field, /[ \t]+/)
            mnemonic = field[1]
            args = substr(line, length(mnemonic) + 1)
            if (mnemonic == "smstart") {
                if (enters(args)) {
                    on = 1
                    entered = 1
                }
            } else if (mnemonic == "smstop") {
                if (enters(args)) {
                    on = 0
                }
            } else if (on == 0 && bad == "" && sve(line)) {
                bad = line
            }
        }
        END {
            finish()
            printf "%s: %d functions enter streaming mode, %d run SVE outside it\n", binary, streaming, bad_count
            exit bad_count != 0
        }'

out=$(mktemp -d "${TMPDIR:-/tmp}/streaming.XXXXXX") || exit 1
trap 'rm -rf "$out"' EXIT

status=0
i=0
for binary in "$@"; do
    i=$((i + 1))
    printf '%s\0%s\0' "$i" "$binary"
done | xargs -0 -n 2 -P 4 sh -c '
    { "$1" -tV "$5" | awk -v binary="$5" "$2"; } >"$3/$4.out" 2>"$3/$4.err"
' sh "$otool" "$program" "$out" || status=1

i=0
while [ $i -lt $# ]; do
    i=$((i + 1))
    [ -f "$out/$i.err" ] && cat "$out/$i.err" >&2
    [ -f "$out/$i.out" ] && cat "$out/$i.out"
done
exit $status
