#!/usr/bin/env python3
"""Generate ngram-mod traces using the pinned upstream implementation itself.

The algorithm class is extracted verbatim; only its unrelated server/graph base
and logging interfaces are stubbed. No Python implementation predicts results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

PIN = "918fe468dbaae80bcdaf975c1b368023f2578ead"

PREFIX = r'''
#include "ngram-mod.h"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <vector>
#define SPC_TRC(...) ((void)0)
#define SPC_WRN(...) ((void)0)
using llama_token = int32_t;
using llama_seq_id = int32_t;
using llama_tokens = std::vector<llama_token>;
struct common_batch {};
enum { COMMON_SPECULATIVE_TYPE_NGRAM_MOD };
struct common_params_speculative { common_params_speculative_ngram_mod ngram_mod; };
struct common_speculative_draft_params {
    bool drafting = true;
    const llama_tokens * prompt;
    llama_token id_last;
    llama_tokens * result;
};
using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;
struct common_speculative_impl {
    uint32_t n_seq;
    common_speculative_impl(int, uint32_t count, int) : n_seq(count) {}
    virtual ~common_speculative_impl() = default;
    virtual void begin(llama_seq_id, const llama_tokens &) = 0;
    virtual bool process(const common_batch &) = 0;
    virtual void draft(common_speculative_draft_params_vec &) = 0;
    virtual void accept(llama_seq_id, uint16_t, bool) = 0;
};
'''

SUFFIX = r'''
int main() {
    int key, minimum, maximum, count;
    while (std::cin >> key >> minimum >> maximum >> count) {
        common_params_speculative params;
        params.ngram_mod.n_match = key;
        params.ngram_mod.n_min = minimum;
        params.ngram_mod.n_max = maximum;
        common_speculative_impl_ngram_mod state(params, 1);
        for (int step = 0; step < count; ++step) {
            char op;
            std::cin >> op;
            llama_tokens result;
            if (op == 'B' || op == 'D') {
                size_t size;
                std::cin >> size;
                llama_tokens tokens(size);
                for (auto & token : tokens) std::cin >> token;
                if (op == 'B') state.begin(0, tokens);
                else {
                    llama_token last;
                    std::cin >> last;
                    common_speculative_draft_params request{true, &tokens, last, &result};
                    state.draft_one(0, request);
                }
            } else if (op == 'A') {
                uint16_t accepted;
                bool other;
                std::cin >> accepted >> other;
                state.accept(0, accepted, other);
            } else return 2;
            const auto & seq = state.sinfos[0];
            std::cout << result.size();
            for (auto token : result) std::cout << ' ' << token;
            std::cout << ' ' << state.mod.get_used() << ' ' << seq.i_last
                      << ' ' << seq.n_draft_last << ' ' << seq.n_low << '\n';
        }
    }
    return std::cin.eof() ? 0 : 3;
}
'''


def tokens(spec):
    if isinstance(spec, list):
        return spec
    start, count = spec["range"]
    assert 0 <= count <= 1_048_579
    return range(start, start + count)


def cases():
    result = []

    def case(name, key, minimum, maximum, actions):
        result.append(dict(id=name, key=key, minimum=minimum, maximum=maximum, actions=actions))

    def begin(values):
        return dict(op="B", tokens=values)

    def draft(values, last):
        return dict(op="D", tokens=values, last=last)

    def accept(count, other=False):
        return dict(op="A", accepted=count, other=other)

    for minimum, maximum in [(0, 4), (2, 4), (5, 4), (0, 0), (0, 1)]:
        case(f"collision-min{minimum}-max{maximum}", 1, minimum, maximum,
             [begin([1, 9, 4_194_305, 8]), draft([1], 1), accept(0)])
        case(f"cycle-min{minimum}-max{maximum}", 1, minimum, maximum,
             [begin([1, 2, 1, 2, 1]), draft([1], 1), accept(1)])
    for key in [1, 2, 24, 1024]:
        history = [2_147_483_647, 17, 5, 11] * (key + 8)
        case(f"rolling-key{key}", key, 0, 12,
             [begin(history), draft(history, history[-1]), accept(0),
              draft(history, history[-1]), accept(3)])
    case("strict-update32", 1, 0, 1,
         [begin([1, 2]), draft([3] * 31 + [4, 5], 4),
          draft([3] * 31 + [4, 5, 6], 4)])
    actions = []
    for _ in range(5):
        actions += [begin([1, 2, 1, 2, 1]), draft([1], 1), accept(0, True), accept(0)]
    case("low-acceptance-persists-across-begin", 1, 0, 4, actions)
    case("accept-quarter-is-not-low", 1, 0, 4,
         [begin([1, 2, 1, 2, 1]), draft([1], 1), accept(0), accept(1)])
    case("short-prompt", 24, 0, 64,
         [begin([1, 2, 3]), draft([1, 2, 3], 3), accept(0)])
    for length in [1_048_577, 1_048_578]:
        case(f"occupancy-{length - 1}", 1, 0, 2,
             [begin({"range": [0, length]}), draft([0], 0)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compiler", default="c++")
    args = parser.parse_args()
    sources = {}
    hashes = {}
    for name in ["ngram-mod.cpp", "ngram-mod.h", "speculative.cpp", "common.h"]:
        relative = "common/" + name
        data = subprocess.check_output(["git", "show", PIN + ":" + relative], cwd=args.upstream)
        if (args.upstream / relative).read_bytes() != data:
            raise SystemExit(f"{relative} differs from {PIN}; use the pinned upstream checkout")
        sources[name] = data.decode()
        hashes[relative] = hashlib.sha256(data).hexdigest()
    source = sources["speculative.cpp"]
    start = source.index("struct common_speculative_impl_ngram_mod :")
    end = source.index("struct common_speculative_impl_ngram_cache :", start)
    algorithm = source[start:end]
    common = sources["common.h"]
    start = common.index("struct common_params_speculative_ngram_mod {")
    end = common.index("};", start) + 2
    parameter = common[start:end]
    # The parameter declaration must precede the otherwise interface-only stubs.
    harness = PREFIX.replace("struct common_params_speculative {", parameter + "\nstruct common_params_speculative {") + algorithm + SUFFIX
    corpus = cases()
    with tempfile.TemporaryDirectory(prefix="nxrt-ngram-mod-oracle-") as tmp:
        scratch = Path(tmp)
        (scratch / "oracle.cpp").write_text(harness)
        for name in ["ngram-mod.cpp", "ngram-mod.h"]:
            (scratch / name).write_text(sources[name])
        subprocess.run([args.compiler, "-std=c++17", "-O0", "-I", str(scratch),
                        str(scratch / "oracle.cpp"), str(scratch / "ngram-mod.cpp"),
                        "-o", str(scratch / "oracle")], check=True)
        with (scratch / "input").open("w") as stream:
            for case in corpus:
                print(case["key"], case["minimum"], case["maximum"], len(case["actions"]), file=stream)
                for action in case["actions"]:
                    print(action["op"], end=" ", file=stream)
                    if action["op"] in ["B", "D"]:
                        values = tokens(action["tokens"])
                        print(len(values), *values, end=" ", file=stream)
                        if action["op"] == "D":
                            print(action["last"], end=" ", file=stream)
                    else:
                        print(action["accepted"], int(action["other"]), end=" ", file=stream)
                    print(file=stream)
        with (scratch / "input").open() as stream:
            actual = subprocess.check_output([str(scratch / "oracle")], stdin=stream, text=True)
        lines = iter(actual.splitlines())
        for case in corpus:
            for action in case["actions"]:
                values = list(map(int, next(lines).split()))
                length = values[0]
                assert len(values) == length + 5
                action["expected"] = dict(proposal=values[1:1 + length], used=values[-4],
                                          last_inserted=values[-3], last_draft=values[-2], low_acceptance=values[-1])
        assert next(lines, None) is None
    args.output.write_text(json.dumps(dict(upstream_commit=PIN, source_sha256=hashes,
                                          harness_sha256=hashlib.sha256(harness.encode()).hexdigest(),
                                          cases=corpus), indent=2) + "\n")
    print(f"Generated {len(corpus)} cases / {sum(len(c['actions']) for c in corpus)} transitions from actual upstream C++")


if __name__ == "__main__":
    main()
