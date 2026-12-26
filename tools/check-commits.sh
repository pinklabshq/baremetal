#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
#
# Usage: tools/check-commits.sh [options] [base]
#
# Checks that every commit in base..HEAD builds alone with no warnings and
# passes its tests, and prints one line per commit:
#
#   <hash> <subject> build=<rc> warnings=<n> tests=<n> ctest=<rc>
#
# The commits are checked out in turn into one scratch worktree with one build
# directory, so each step recompiles only the files that commit touched. A tree
# extracted afresh per commit gets new timestamps on every file and rebuilds
# the whole library each time.
#
# A commit before HEAD runs the tests not labelled hw or bench, the ones whose
# result depends only on the code. HEAD runs the whole suite. The hardware
# tests read this machine rather than the change, so running them once, at the
# tip, catches what they can catch.
#
# Options:
#   -j <n>        compile jobs (default: the core count)
#   --full-each   run the whole suite at every commit, not only at HEAD
#   --no-hw       skip the hw and bench tests at HEAD too, to run them on
#                 their own while holding the machine for measurement
#   --clean       empty the build directory before every commit
#   --work <dir>  scratch directory (default: one under $TMPDIR per checkout,
#                 kept between runs; remove it with `git worktree remove`)
#
# base defaults to origin/main. The exit status is 0 only when every commit
# built with no warnings and passed.

set -u

jobs=$(sysctl -n hw.ncpu)
full_each=0
no_hw=0
clean=0
work=
base=origin/main

while [ $# -gt 0 ]; do
    case $1 in
    -j) jobs=$2; shift 2 ;;
    --full-each) full_each=1; shift ;;
    --no-hw) no_hw=1; shift ;;
    --clean) clean=1; shift ;;
    --work) work=$2; shift 2 ;;
    -h | --help) sed -n '3,31p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*) echo "check-commits: unknown option $1" >&2; exit 2 ;;
    *) base=$1; shift ;;
    esac
done

repo=$(git rev-parse --show-toplevel) || exit 2
commits=$(git -C "$repo" rev-list --reverse "$base..HEAD") || exit 2
[ -n "$commits" ] || { echo "check-commits: no commits in $base..HEAD" >&2; exit 0; }
head=$(git -C "$repo" rev-parse HEAD)
[ -n "$work" ] ||
    work=${TMPDIR:-/tmp}/check-commits-$(printf %s "$repo" | cksum | cut -d' ' -f1)

tree=$work/tree
build=$work/build
mkdir -p "$work"
if ! git -C "$tree" rev-parse --git-dir >/dev/null 2>&1; then
    rm -rf "$tree"
    git -C "$repo" worktree add -q --detach "$tree" "$head" >/dev/null 2>&1 ||
        { echo "check-commits: cannot create a worktree at $tree" >&2; exit 2; }
fi

status=0
for c in $commits; do
    git -C "$tree" checkout -q --detach --force "$c" >/dev/null 2>&1 ||
        { echo "check-commits: cannot check out $c" >&2; exit 2; }
    git -C "$tree" clean -q -fdx >/dev/null 2>&1
    [ $clean -eq 1 ] && rm -rf "$build"

    cmake -S "$tree" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        >"$work/configure.log" 2>&1 &&
        cmake --build "$build" -j "$jobs" >"$work/build.log" 2>&1
    b=$?
    w=$(grep -ci warning "$work/build.log")

    if [ $no_hw -eq 0 ] && { [ "$c" = "$head" ] || [ $full_each -eq 1 ]; }; then
        set --
    else
        set -- -LE '^(hw|bench)$'
    fi
    n=$(ctest --test-dir "$build" -N "$@" 2>/dev/null | grep -cE 'Test +#')
    if [ $b -eq 0 ]; then
        ctest --test-dir "$build" "$@" >"$work/ctest-$c.log" 2>&1
        t=$?
    else
        t=-
    fi

    echo "$(git -C "$repo" log -1 --format='%h %s' "$c") build=$b warnings=$w tests=$n ctest=$t"
    [ $b -eq 0 ] && [ "$w" -eq 0 ] && [ "$t" = 0 ] || status=1
done
exit $status
