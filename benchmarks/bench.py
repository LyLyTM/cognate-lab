"""Benchmark tables for cognate-lab. Run: python3 -m benchmarks.bench"""
from fractions import Fraction as F

from cognatelab.core import (
    A, B, C, ONE, ZERO, ablation_census, census_rule_sets, chain_census,
    const, division_census, false_fire_census, family_transfer,
    recognition_census, repair_census, threshold_sweep,
)


def pct(fr):
    return f'{float(fr) * 100:.2f}%'


def main():
    print('== 1. Rule sets, leaves {a,b,0,1}, size<=5 (548 exprs) ==')
    for r in census_rule_sets(5):
        print(f"{r['name']:14s} recall {pct(r['recall']):>8s} "
              f"({r['proved_pairs']}/{r['semantic_pairs']}) false {r['false_pairs']} "
              f"enodes {r['enodes']} classes {r['classes']}/{r['semantic_classes']} "
              f"rounds {r['rounds']} extract {r['extract_total']}/{r['size_total']}")

    print('\n== 2. Rule sets, leaves {a,b,c,2} (no identity leaves), size<=5 ==')
    for r in census_rule_sets(5, leaves=[A, B, C, const(2)]):
        print(f"{r['name']:14s} recall {pct(r['recall']):>8s} "
              f"({r['proved_pairs']}/{r['semantic_pairs']}) false {r['false_pairs']} "
              f"enodes {r['enodes']} classes {r['classes']}/{r['semantic_classes']} "
              f"extract {r['extract_total']}/{r['size_total']}")

    print('\n== 3. Leave-one-rule-out, leaves {a,b,c,0,1}, size<=5 (1055 exprs) ==')
    for r in ablation_census():
        print(f"drop {r['dropped']:9s} recall {pct(r['recall']):>8s} "
              f"({r['proved_pairs']}/{r['semantic_pairs']}) "
              f"enodes {r['enodes']} classes {r['classes']} rounds {r['rounds']}")

    print('\n== 4. Mistake-variant recognition by rewrite steps ==')
    for r in recognition_census(2):
        print(f"{r['template']:14s} step {r['step']} claims {r['claims']:4d} "
              f"syntactic {r['syntactic']:4d} similarity {r['similarity']:4d} "
              f"ematch {r['ematch']:4d}")

    print('\n== 5. False fire on correct claims + variants (996 per template) ==')
    for r in false_fire_census(2):
        print(f"{r['template']:14s} syntactic {r['syntactic_fire']} "
              f"similarity {r['similarity_fire']} ematch {r['ematch_fire']}")

    print('\n== 6. Similarity threshold sweep (598 positives, 3984 negatives) ==')
    for r in threshold_sweep(2):
        print(f"threshold {str(r['threshold']):>5s} recognized "
              f"{r['recognized']}/{r['positives']} false-fire "
              f"{r['false_fire']}/{r['negatives']}")

    print('\n== 7. Repair on parameter grid (512 points per template) ==')
    for r in repair_census():
        print(f"{r['template']:14s} accidental-correct {r['accidental']} "
              f"repaired {r['repaired']} max-error {r['max_error']}")

    print('\n== 8. Division rules: merged pairs checked on grid incl. zeros ==')
    for r in division_census():
        print(f"{r['name']:22s} merged {r['merged_pairs']} "
              f"false-value {r['false_value_pairs']} "
              f"false-definedness {r['false_defined_pairs']} classes {r['classes']}")

    print('\n== 9. Family transfer + sequential/parallel side condition ==')
    rows, parallel = family_transfer()
    for r in rows:
        print(f"{r['family']:6s} syntactic {r['syntactic']} "
              f"similarity {r['similarity']} ematch-after-rename "
              f"{r['ematch_after_rename']}")
    print(f"adding times: sequential correct {parallel['sequential_correct']}/"
          f"{parallel['grid']}, parallel accidental "
          f"{parallel['parallel_accidental']}/{parallel['grid']}, "
          f"max overestimate ratio {parallel['parallel_max_overestimate_ratio']} "
          f"({float(parallel['parallel_max_overestimate_ratio']):.2f}x)")

    print('\n== 10. One mistaken step in a 6-step chain, by position ==')
    for r in chain_census():
        print(f"position {r['mistake_position']} accidental {r['accidental']}/"
              f"{r['grid']} mean-error {r['mean_error']} "
              f"({float(r['mean_error']):.3f}) max-error {r['max_error']}")


if __name__ == '__main__':
    main()
