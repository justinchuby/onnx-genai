#!/usr/bin/env python3
"""Compile the pinned upstream simple proposer, not a Python reimplementation.

This produces source-linked algorithm examples, never an inference receipt.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

PIN = "918fe468dbaae80bcdaf975c1b368023f2578ead"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("tests/fixtures/ngram-simple-oracle.json"))
    args = parser.parse_args()
    actual = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if actual != PIN:
        raise SystemExit(f"upstream HEAD {actual} differs from pinned {PIN}; inspect the source and update the oracle deliberately")
    source = (args.upstream / "common/ngram-map.cpp").read_text()
    begin = source.index("llama_tokens common_ngram_simple_draft(")
    end = source.index("\n}\n", begin) + 2
    function = source[begin:end]
    cpp = '''#include <algorithm>\n#include <cstdint>\n#include <iostream>\n#include <vector>\n#define LOG_DBG(...) ((void)0)\nusing llama_token = int32_t;\nusing llama_tokens = std::vector<llama_token>;\nstruct common_ngram_simple_config { uint16_t size_ngram; uint16_t size_mgram; };\n''' + function + '''\nint main() { unsigned n,m,len; int sampled; while(std::cin>>n>>m>>len>>sampled) { llama_tokens tokens(len); for(auto & t:tokens) std::cin>>t; auto out=common_ngram_simple_draft({uint16_t(n),uint16_t(m)},tokens,sampled); std::cout<<out.size(); for(auto t:out) std::cout<<' '<<t; std::cout<<'\\n'; } }\n'''
    histories = [list(tokens) for length in range(9) for tokens in itertools.product(range(2), repeat=length)]
    histories += [[0] * length for length in [9, 10, 12, 16, 24]]
    histories += [[0, 1, 2, 3, 4, 5], [9, 0, 1, 2, 0, 1, 7, 8, 0, 1], [0, 1, 2, 3, 4, 0, 1]]
    cases = [(n, m, history, sampled) for n,m in [(1,1),(1,3),(2,2),(2,3),(3,1),(3,3)] for history in histories for sampled in range(2)]
    stdin = "".join(f"{n} {m} {len(history)} {sampled} " + " ".join(map(str, history)) + "\n" for n,m,history,sampled in cases)
    with tempfile.TemporaryDirectory(prefix="nxrt-ngram-oracle-") as temporary:
        directory = Path(temporary)
        (directory / "oracle.cpp").write_text(cpp)
        subprocess.run(["c++", "-std=c++17", "-O0", str(directory / "oracle.cpp"), "-o", str(directory / "oracle")], check=True)
        output = subprocess.check_output([str(directory / "oracle")], input=stdin, text=True).splitlines()
    if len(output) != len(cases):
        raise SystemExit("upstream oracle returned an unexpected case count")
    rows = []
    for (n,m,history,sampled), line in zip(cases, output):
        result = list(map(int, line.split()))
        if result[0] != len(result[1:]):
            raise SystemExit("upstream oracle emitted a malformed draft")
        rows.append([n,m,history,sampled,result[1:]])
    args.output.write_text(json.dumps({"upstream_commit": PIN,"source":"common/ngram-map.cpp:common_ngram_simple_draft","source_sha256":hashlib.sha256(function.encode()).hexdigest(),"cases":rows}, separators=(",",":")) + "\n")
    print(f"wrote {len(rows)} compiled upstream cases; no inference tests executed")

if __name__ == "__main__":
    main()
