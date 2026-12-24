import unittest
from fractions import Fraction as F

from cognatelab.core import (
    A, B, C, ONE, ZERO, CORRECT_CLAIMS, SOUND_RULES, TEMPLATES, EGraph,
    ablation_census, add, census_rule_sets, chain_census, claim_variants,
    const, div, division_census, ematch, evaluate, expressions_by_size,
    family_transfer, mul, polynomial, recognition_census, rename_vars,
    repair_census, saturate, similarity, syntactic_match, threshold_sweep,
    var,
)


class TestExpressions(unittest.TestCase):
    def test_polynomial_square(self):
        p = polynomial(mul(add(A, B), add(A, B)))
        self.assertEqual(p[(('a', 2),)], F(1))
        self.assertEqual(p[(('a', 1), ('b', 1))], F(2))
        self.assertEqual(p[(('b', 2),)], F(1))

    def test_polynomial_cancellation(self):
        self.assertEqual(polynomial(add(A, mul(const(-1), A))), {})

    def test_evaluate_division_undefined(self):
        self.assertIsNone(evaluate(div(A, B), {'a': F(1), 'b': F(0)}))
        self.assertEqual(evaluate(div(A, B), {'a': F(1), 'b': F(2)}), F(1, 2))

    def test_expression_count_size5(self):
        exprs = expressions_by_size([A, B, ZERO, ONE], 5)
        self.assertEqual(len(exprs), 548)
        self.assertEqual(len(set(exprs)), 548)


class TestEGraph(unittest.TestCase):
    def test_congruence_closure(self):
        eg = EGraph()
        x = eg.add_expr(add(A, B))
        y = eg.add_expr(add(B, A))
        px = eg.add_expr(mul(add(A, B), C))
        py = eg.add_expr(mul(add(B, A), C))
        saturate(eg, frozenset({'comm'}))
        self.assertEqual(eg.find(x), eg.find(y))
        self.assertEqual(eg.find(px), eg.find(py))

    def test_distrib_merges_expansion(self):
        eg = EGraph()
        x = eg.add_expr(mul(A, add(B, C)))
        y = eg.add_expr(add(mul(A, B), mul(A, C)))
        saturate(eg, SOUND_RULES)
        self.assertEqual(eg.find(x), eg.find(y))

    def test_sound_rules_never_merge_distinct_polynomials(self):
        rows = census_rule_sets(5)
        for row in rows:
            self.assertEqual(row['false_pairs'], 0, row['name'])

    def test_full_sound_recall_with_identity_leaves(self):
        rows = {r['name']: r for r in census_rule_sets(5)}
        self.assertEqual(rows['full sound']['recall'], F(1))
        self.assertEqual(rows['full sound']['classes'],
                         rows['full sound']['semantic_classes'])
        self.assertLess(rows['comm']['recall'], F(1, 10))

    def test_full_sound_incomplete_without_identity_leaves(self):
        rows = {r['name']: r for r in census_rule_sets(
            5, leaves=[A, B, C, const(2)])}
        self.assertLess(rows['full sound']['recall'], F(1))
        self.assertGreater(rows['full sound']['recall'], F(3, 4))

    def test_ablation_identity_load_bearing(self):
        rows = {r['dropped']: r for r in ablation_census()}
        self.assertEqual(rows['-']['recall'], F(1))
        self.assertLess(rows['identity']['recall'], F(1, 5))
        self.assertEqual(rows['fold']['recall'], F(1))


class TestSchemas(unittest.TestCase):
    def test_templates_are_actually_wrong(self):
        for name, lhs, rhs in TEMPLATES:
            self.assertNotEqual(polynomial(lhs), polynomial(rhs), name)

    def test_correct_claims_are_actually_correct(self):
        for name, lhs, rhs in CORRECT_CLAIMS:
            self.assertEqual(polynomial(lhs), polynomial(rhs), name)

    def test_variants_preserve_semantics(self):
        for name, lhs, rhs in TEMPLATES:
            for layer in claim_variants(lhs, rhs, 2):
                for cl, cr in layer:
                    sides = sorted([str(sorted(polynomial(cl).items())),
                                    str(sorted(polynomial(cr).items()))])
                    template_sides = sorted(
                        [str(sorted(polynomial(lhs).items())),
                         str(sorted(polynomial(rhs).items()))])
                    self.assertEqual(sides, template_sides)

    def test_ematch_recognizes_all_variants_step2(self):
        rows = recognition_census(2)
        for row in rows:
            self.assertEqual(row['ematch'], row['claims'], row)
        step2 = [r for r in rows if r['step'] == 2]
        self.assertEqual(sum(r['syntactic'] for r in step2), 0)
        self.assertLess(sum(r['similarity'] for r in step2),
                        sum(r['claims'] for r in step2))

    def test_similarity_cannot_separate(self):
        rows = threshold_sweep(2)
        for row in rows:
            self.assertTrue(row['recognized'] < row['positives']
                            or row['false_fire'] > 0, row)
        at_one = rows[-1]
        self.assertGreater(at_one['false_fire'], 0)

    def test_repair_accidental_counts(self):
        rows = {r['template']: r for r in repair_census()}
        self.assertEqual(rows['square-sum']['accidental'], 120)
        self.assertEqual(rows['double-square']['accidental'], 128)
        for row in rows.values():
            self.assertEqual(row['accidental'] + row['repaired'], row['grid'])


class TestDivisionAndTransfer(unittest.TestCase):
    def test_unguarded_cancel_false_definedness(self):
        rows = {r['name']: r for r in division_census()}
        self.assertEqual(rows['sound only']['merged_pairs'], 0)
        self.assertEqual(rows['+both unguarded']['false_defined_pairs'], 6)
        self.assertEqual(rows['+both unguarded']['false_value_pairs'], 0)
        self.assertEqual(rows['+both guarded a,b!=0']['false_defined_pairs'], 0)
        self.assertEqual(rows['+both guarded b!=0']['merged_pairs'], 2)

    def test_family_transfer_needs_rename(self):
        rows, parallel = family_transfer()
        for row in rows:
            self.assertFalse(row['syntactic'])
            self.assertTrue(row['ematch_after_rename'])
        self.assertEqual(parallel['parallel_accidental'], 0)
        self.assertEqual(parallel['sequential_correct'], parallel['grid'])

    def test_rename_vars(self):
        renamed = rename_vars(mul(A, add(B, C)), {'a': 'v', 'b': 't1', 'c': 't2'})
        self.assertEqual(renamed, mul(var('v'), add(var('t1'), var('t2'))))

    def test_chain_error_grows_with_position(self):
        rows = chain_census()
        means = [r['mean_error'] for r in rows]
        self.assertEqual(means, sorted(means))
        self.assertGreater(means[-1], 5 * means[0])


if __name__ == '__main__':
    unittest.main()
