#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check results documents against the schema and against physical limits.

usage: validate_results.py <file>...

Each file must validate against schema/results-v1.json. Every result's summary
must match the one recomputed from its raw samples, and its rate block the one
recomputed from that summary. A bandwidth median over 273 GB/s fails on arrays
of 256 MiB or more, which reach DRAM on every operation; smaller arrays can be
served by a cache, so they are exempt and counted in a note line. A bandwidth
result without a rate fails, since the limit cannot be checked. A GPU mean
frequency over the highest sgx P-state frequency in the file fails. A run
object's entries must cover the results in order, and its noisy and
noisy_after must follow from the load average before and after the run.

Prints the JSON path of every failure, then "ok <file>" or "fail <file>" per
file, and exits 1 when any file fails.
"""

import json
import math
import statistics
import sys
from pathlib import Path

try:
    import jsonschema
except ImportError:
    sys.exit("validate_results.py: needs jsonschema: "
             "pip install -r tools/requirements.txt")

SCHEMA = Path(__file__).resolve().parent.parent / "schema" / "results-v1.json"

CEILING_GBS = 273.0
DRAM_ARRAY_BYTES = 256 << 20
REL_TOL = 1e-9
NOISY_LOAD = 2.0


def json_path(parts):
    path = "$"
    for part in parts:
        path += f"[{part}]" if isinstance(part, int) else f".{part}"
    return path


def summarize(samples):
    data = sorted(samples)
    n = len(data)
    median = statistics.median(data)
    if n == 1:
        p5 = p95 = float(data[0])
    else:
        cuts = statistics.quantiles(data, n=100, method="inclusive")
        p5, p95 = cuts[4], cuts[94]
    mad = statistics.median([abs(x - median) for x in data])
    return {"n": n, "min": data[0], "p5": p5, "median": median, "p95": p95,
            "max": data[-1], "mad": mad}


def close(a, b):
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=REL_TOL)


def params_of(result):
    return {p.get("key"): p.get("value") for p in result.get("parameters", [])
            if isinstance(p, dict)}


class Checker:
    def __init__(self, name):
        self.name = name
        self.failures = []
        self.exempt = 0
        self.exempt_over = 0

    def fail(self, parts, message):
        self.failures.append((json_path(parts), message))

    def summary(self, i, result):
        samples = result.get("samples_ns")
        stored = result.get("summary")
        if (not isinstance(samples, list) or not samples
                or not all(isinstance(x, int) for x in samples)
                or not isinstance(stored, dict)):
            return
        expect = summarize(samples)
        for key, value in expect.items():
            got = stored.get(key)
            if not isinstance(got, (int, float)):
                continue
            exact = key in ("n", "min", "max")
            if (got != value) if exact else not close(got, value):
                self.fail(["results", i, "summary", key],
                          f"{got} but the samples give {value}")

    def rate(self, i, result):
        rate = result.get("rate")
        stored = result.get("summary")
        if not isinstance(rate, dict) or not isinstance(stored, dict):
            return
        work = rate.get("work_per_sample")
        scale = rate.get("scale")
        pairs = {"median": "median", "p5": "p95", "p95": "p5",
                 "min": "max", "max": "min"}
        for key, time_key in pairs.items():
            ns = stored.get(time_key)
            got = rate.get(key)
            if not all(isinstance(v, (int, float))
                       for v in (work, scale, ns, got)) or ns <= 0:
                continue
            value = work / (ns * 1e-9) / scale
            if not close(got, value):
                self.fail(["results", i, "rate", key],
                          f"{got} but the summary gives {value}")

    def bandwidth(self, i, result):
        rate = result.get("rate")
        if rate is None and "bytes_per_iter" in params_of(result):
            self.fail(["results", i, "rate"],
                      "null on a bandwidth result, so its median cannot be "
                      f"held to {CEILING_GBS:g} GB/s")
            return
        if not isinstance(rate, dict) or rate.get("unit") != "GB/s":
            return
        median = rate.get("median")
        if not isinstance(median, (int, float)):
            return
        try:
            array_bytes = int(params_of(result).get("array_bytes"))
        except (TypeError, ValueError):
            array_bytes = None
        if array_bytes is not None and array_bytes < DRAM_ARRAY_BYTES:
            self.exempt += 1
            self.exempt_over += median > CEILING_GBS
            return
        if median > CEILING_GBS:
            self.fail(["results", i, "rate", "median"],
                      f"{median} GB/s exceeds {CEILING_GBS:g} GB/s")

    def gpu_frequency(self, results):
        top = None
        for result in results:
            table = (result.get("clocks") or {}).get("freq_table")
            if isinstance(table, list) and table:
                top = max([top or 0] + [x for x in table
                                        if isinstance(x, (int, float))])
        if top is None:
            return
        for i, result in enumerate(results):
            mhz = (result.get("clocks") or {}).get("gpu_mhz_mean")
            if isinstance(mhz, (int, float)) and mhz > top:
                self.fail(["results", i, "clocks", "gpu_mhz_mean"],
                          f"{mhz} MHz exceeds the top P-state, {top} MHz")

    def run(self, document, count):
        run = document.get("run")
        if not isinstance(run, dict):
            return
        for load_key, flag in (("load_1m_before", "noisy"),
                               ("load_1m_after", "noisy_after")):
            load = run.get(load_key)
            if not isinstance(run.get(flag), bool) or not (
                    load is None or isinstance(load, (int, float))):
                continue
            expect = load is None or load > NOISY_LOAD
            if run[flag] != expect:
                self.fail(["run", flag],
                          f"{run[flag]} but {load_key} {load} makes it "
                          f"{expect}")
        expect = 0
        for k, entry in enumerate(run.get("entries") or []):
            if not isinstance(entry, dict):
                continue
            if entry.get("first") != expect:
                self.fail(["run", "entries", k, "first"],
                          f"{entry.get('first')} but the entries before it "
                          f"end at {expect}")
            if isinstance(entry.get("count"), int):
                expect = entry.get("first", expect) + entry["count"]
        if expect != count:
            self.fail(["run", "entries"],
                      f"cover {expect} results but the document holds {count}")

    def check(self, document, validator):
        for error in validator.iter_errors(document):
            message = error.message
            if len(message) > 200:
                message = message[:200] + "..."
            self.fail(error.absolute_path, message)
        results = document.get("results") if isinstance(document, dict) else None
        if not isinstance(results, list):
            return
        for i, result in enumerate(results):
            if isinstance(result, dict):
                self.summary(i, result)
                self.rate(i, result)
                self.bandwidth(i, result)
        self.gpu_frequency([r for r in results if isinstance(r, dict)])
        self.run(document, len(results))


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__.strip(), file=sys.stdout if len(argv) > 1 else sys.stderr)
        return 0 if len(argv) > 1 else 2
    schema = json.loads(SCHEMA.read_text())
    validator = jsonschema.Draft202012Validator(schema)
    failed = False
    for name in argv[1:]:
        checker = Checker(name)
        try:
            with open(name, "rb") as f:
                document = json.load(f)
        except (OSError, ValueError) as e:
            checker.fail([], f"cannot read: {e}")
        else:
            checker.check(document, validator)
        for path, message in checker.failures:
            print(f"{name}: {path}: {message}")
        if checker.exempt:
            print(f"note {name}: {checker.exempt} bandwidth medians on arrays "
                  f"under {DRAM_ARRAY_BYTES} bytes are exempt from "
                  f"{CEILING_GBS:g} GB/s as in-cache; {checker.exempt_over} "
                  f"of them exceed it")
        if checker.failures:
            failed = True
            print(f"fail {name}")
        else:
            print(f"ok {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
