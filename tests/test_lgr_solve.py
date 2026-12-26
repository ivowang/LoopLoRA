"""CPU geometry checks for the loop gradient recomposition step."""
import unittest

import numpy as np

from looplora.lgr_solve import solve


def ball(gram, gain, radius):
    p = len(gain)
    return solve(gram, gain, np.empty((0, p)), np.empty((0, p, p)), np.empty(0), radius)


class RecompositionSolve(unittest.TestCase):
    def test_signed_cancellation(self):
        gain = np.array([.25, 1.])
        row = np.array([.5, .5])
        a = solve(np.diag(gain), gain, [[0, 0]], [np.outer(row, row)], [0], np.sqrt(1.25))
        self.assertEqual(a.dtype, np.float64)
        np.testing.assert_allclose(a, [-1., 1.], atol=1e-9)
        self.assertAlmostEqual(row @ a, 0., places=14)
        self.assertAlmostEqual(gain @ a, .75, places=9)

    def test_joint_nullspace_with_different_row_scales(self):
        rows = np.array([[1., 1., 0.], [0., 1., 1.], [0., 0., 0.]])
        quad = np.array([np.outer(r, r) for r in rows]) * np.array([1e-25, 1., 0.])[:, None, None]
        a = solve(np.eye(3), [1, 1, 1], np.zeros((3, 3)), quad, np.zeros(3), np.sqrt(3))
        np.testing.assert_allclose(rows @ a, 0., atol=1e-13)
        np.testing.assert_allclose(a, [1., -1., 1.], atol=1e-9)
        blocked = solve(np.eye(2), [1, 1], [[0, 0]], [np.diag([1., 1e-18])], [0], 1.)
        np.testing.assert_array_equal(blocked, np.zeros(2))

    def test_coordinate_equality_in_a_nonorthogonal_update_basis(self):
        gram = np.array([[2., 1.], [1., 2.]])
        quad = [np.diag([1., 0.])]
        for gain, expected in [([1., 1.], 1. / np.sqrt(2)), ([1., 0.], 0.)]:
            a = solve(gram, gain, [[0, 0]], quad, [0], 1.)
            np.testing.assert_allclose(a, [0., expected], atol=1e-14)

    def test_zero_radius_gain_or_feasible_descent(self):
        for a in (ball(np.eye(2), [1, 1], 0.), ball(np.eye(2), [0, 0], 1.),
                  ball(np.zeros((2, 2)), [0, 0], 1.),
                  solve(np.eye(2), [1, 0], [[1, 0]], [np.eye(2)], [0.], 1.)):
            np.testing.assert_array_equal(a, np.zeros(2))

    def test_nullspace_can_remove_another_rows_linear_credit(self):
        # x + y = 0 makes the second constraint exactly z^2 <= 0.
        first = np.array([1., 1., 0.])
        gain = np.array([0., 0., 1.])
        quad = [np.outer(first, first), np.outer(gain, gain)]
        a = solve(np.eye(3), gain, [np.zeros(3), first], quad, [0., 0.], 1.)
        np.testing.assert_array_equal(a, np.zeros(3))

    def test_redundant_equality_after_dropping_dependent_columns(self):
        gain = np.arange(1., 4.)
        equality = np.array([1., -2., 0.])
        a = solve(np.outer(gain, gain), gain, [np.zeros(3)],
                  [np.outer(equality, equality)], [0.], 1.)
        self.assertAlmostEqual(gain @ a, 1.)
        self.assertAlmostEqual(equality @ a, 0.)

    def test_opposite_zero_budget_slopes_force_curvature_into_nullspace(self):
        # x + y² <= 0 and -x <= 0 force x = y = 0 but leave z free.
        quad = [np.diag([0., 1., 0.]), np.zeros((3, 3))]
        a = solve(np.eye(3), [0, 1, 1], [[1, 0, 0], [-1, 0, 0]], quad, [0, 0], 1.)
        np.testing.assert_allclose(a, [0., 0., 1.], atol=1e-12)

    def test_nearly_opposite_slopes_keep_the_unconstrained_component(self):
        quad = [np.diag([0., 1., 0.]), np.zeros((3, 3))]
        for slope, budget in [(1e-4, 0.), (0., 1e-10)]:
            y = slope or np.sqrt(budget)
            linear = [[1., 0., 0.], [-1., -slope, 0.]]
            a = solve(np.eye(3), [0, 1, 1], linear, quad, [0., budget], 1.)
            np.testing.assert_allclose(a, [-y*y, y, np.sqrt(1-y*y-y**4)], atol=1e-8)

    def test_nearly_parallel_halfspaces_only_one_binds(self):
        linear = np.array([[0., 1.], [1e-8, 1.]])
        a = solve(np.eye(2), [1, 1], linear, np.zeros((2, 2, 2)), [0, 0], 1.)
        np.testing.assert_allclose(a, [1., -1e-8], atol=1e-10)
        self.assertTrue(np.all(linear @ a <= 1e-12))

    def test_nearly_parallel_curved_faces_only_one_binds(self):
        linear = np.array([[0., 1.], [1e-6, 1.]])
        quad = np.array([np.diag([0., 1.])] * 2)
        a = solve(np.eye(2), [1, 1], linear, quad, [0, 0], 1.)
        np.testing.assert_allclose(a, [1., -1e-6], atol=1e-9)
        self.assertTrue(np.all(linear @ a + (quad @ a) @ a <= 1e-12))

    def test_mixed_nearly_parallel_faces_are_order_independent(self):
        linear = np.array([[0., 1.], [1e-6, 1.], [-1., -1.]])
        quad = np.zeros((3, 2, 2))
        quad[2, 0, 0] = 1.
        # y <= -1e-6 x and x² <= x + y both bind at the maximum.
        expected = (1. - 1e-6) * np.array([1., -1e-6])
        for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
            a = solve(np.eye(2), [1, 1], linear[order], quad[order], np.zeros(3), 1.)
            np.testing.assert_allclose(a, expected, atol=1e-8)

    def test_almost_linear_active_face_keeps_the_larger_step(self):
        for slope, curvature in [(1e-8, 1e-9), (1e-4, 1.)]:
            linear = np.array([[0., 1.], [slope, 1.], [-1., -1.]])
            quad = [np.diag([0., curvature])] * 2 + [np.diag([1., 0.])]
            a = solve(np.eye(2), [1, 1], linear, quad, np.zeros(3), 1.)
            x = 1. - slope - 2 * curvature * slope**2
            # (x, x² - x) is feasible and has gain x².
            self.assertGreaterEqual(a.sum(), x*x - 1e-8)

    def test_positive_dependence_of_three_zero_budget_rows(self):
        # Twice the second row plus the first and third gives y² <= 0.
        linear = [[1, 0, 0, 0], [0, 0, 1, 0], [-1, 0, -2, 0]]
        quad = np.zeros((3, 4, 4))
        quad[0, 1, 1] = 1.
        a = solve(np.eye(4), np.ones(4), linear, quad, np.zeros(3), 1.)
        np.testing.assert_allclose(a, [0., 0., 0., 1.], atol=1e-12)

    def test_unequal_column_norms_and_dependent_updates(self):
        scales = np.array([1e-10, 1e3])
        a = ball(np.diag(scales**2), scales * [-3., 4.], .005)
        np.testing.assert_allclose(scales * a, [-.003, .004], atol=1e-13)
        for eps in (0., 1e-7):
            updates = np.array([[1., 1., 0.], [0., eps, 0.]])
            a = ball(updates.T @ updates, updates.T @ [1., 1.], 1.)
            np.testing.assert_allclose(updates @ a, [1., 0.], atol=1e-6)
            self.assertLess(np.linalg.norm(a), 2.)
            self.assertEqual(a[2], 0.)

    def test_positive_budget_and_zero_budget_with_linear_credit(self):
        # x^2 <= .04, y^2 <= x and z <= .1 all bind at the optimum.
        linear = np.array([[0., 0., 0.], [-1., 0., 0.], [0., 0., 1.]])
        quad = np.array([np.diag(row) for row in [[1., 0., 0.], [0., 1., 0.], [0., 0., 0.]]])
        a = solve(np.eye(3), [1, 1, 1], linear, quad, [.04, 0., .1], 1.)
        np.testing.assert_allclose(a, [.2, np.sqrt(.2), .1], atol=1e-8)

    def test_scalar_steps_can_be_much_smaller_than_the_radius(self):
        for slope, d, expected in [(0., 1e-24, 1e-12), (-1e-12, 0., 1e-12),
                                   (1., 1e-24, 1e-24), (1., 0., 0.)]:
            a = solve([[1.]], [1.], [[slope]], [[[1.]]], [d], 1.)
            np.testing.assert_allclose(a, [expected], rtol=1e-12)

    def test_tiny_full_rank_feasible_region(self):
        # A ball of radius 1e-12 centred at (1e-12, 0).
        a = solve(np.eye(2), [1, 0], [[-2e-12, 0]], [np.eye(2)], [0.], 1.)
        np.testing.assert_allclose(a, [2e-12, 0.], rtol=1e-6, atol=1e-18)

    def test_separate_rank_one_rows_define_a_tiny_feasible_region(self):
        quad = [np.diag([1., 0.]), np.diag([0., 1.]), np.zeros((2, 2))]
        for eps in (1e-4, 1e-8, 1e-12):
            linear = [[-eps, 0.], [-eps, 0.], [-.3, 1.]]
            a = solve(np.eye(2), [1, 2], linear, quad, np.zeros(3), 1.)
            np.testing.assert_allclose(a, [eps, .3*eps], rtol=1e-6)

    def test_tiny_partial_norm_bound_keeps_the_free_direction(self):
        a = solve(np.eye(2), [1, 1], [[0, 0]], [np.diag([1., 0.])], [1e-24], 1.)
        self.assertLessEqual(abs(a[0]), 1.00001e-12)
        self.assertAlmostEqual(a[1], 1., places=8)

    def test_tiny_positive_gain_in_a_single_constrained_direction(self):
        a = solve(np.eye(2), [1, 0], [[0, 0]], [np.diag([1., 0.])], [1e-24], 1.)
        np.testing.assert_allclose(a[0], 1e-12, rtol=1e-7)

    def test_objective_units_do_not_affect_the_ball_solution(self):
        for scale in (1e-175, 1e175):
            a = ball(np.eye(2), scale * np.array([3., -4.]), 1.)
            np.testing.assert_allclose(a, [.6, -.8])

    def test_roundoff_in_a_collapsed_rank_one_curvature(self):
        # Summing nearly cancelling columns of an outer product can leave a
        # roundoff-sized negative eigenvalue, magnified by column normalization.
        quad = np.array([[1e-14 - 1e-17, 1e-7], [1e-7, 1.]])
        a = solve(np.eye(2), [1, 0], [[0, 0]], [quad], [0.], 1.)
        np.testing.assert_allclose(a, [1., -1e-7], atol=1e-12)

    def test_low_rank_constraints_with_strongly_unequal_slopes(self):
        rng = np.random.default_rng(3078)
        roots = rng.standard_normal((3, 2, 4))
        quad = roots.transpose(0, 2, 1) @ roots
        scales = np.array([1e6, 1e3, .1])
        linear = rng.standard_normal((3, 4)) * scales[:, None]
        gain = rng.standard_normal(4)
        a = solve(np.eye(4), gain, linear, quad, np.zeros(3), 1.)
        self.assertLessEqual(a @ a, 1. + 1e-10)
        self.assertTrue(np.all(linear @ a + (quad @ a) @ a <= 1e-8 * scales))
        # Reference from an independent SLSQP solve of the original inequalities.
        self.assertAlmostEqual(gain @ a, .9772969862780064, places=6)

    def test_random_known_optima_in_scaled_coordinates(self):
        rng = np.random.default_rng(101)
        for p in range(1, 6):
            for m in range(1, 10):
                with self.subTest(p=p, m=m):
                    basis = rng.normal(size=(p + 2, p))
                    gram = basis.T @ basis
                    x = rng.normal(size=p)
                    x /= np.linalg.norm(x)
                    radius = np.sqrt(x @ gram @ x)
                    roots = rng.normal(size=(m, p, p))
                    quad = roots.transpose(0, 2, 1) @ roots
                    allowance = rng.random(m) * (rng.random(m) < .25)
                    # Make every row active at x. A positive sum of their
                    # gradients and the ball normal certifies global optimality.
                    linear = rng.normal(size=(m, p))
                    linear += np.outer(allowance - linear @ x - (quad @ x) @ x, x)
                    gain = 2 * gram @ x + (linear + 2 * (quad @ x)).sum(axis=0)
                    cols = 10.**rng.uniform(-8, 2, p)
                    rows = 10.**rng.uniform(-18, -4, m)
                    a = solve(gram * np.outer(cols, cols), gain * cols * 1e-10,
                              linear * cols * rows[:, None],
                              quad * np.outer(cols, cols) * rows[:, None, None],
                              allowance * rows, radius)
                    y = a * cols
                    self.assertLessEqual(y @ gram @ y, radius**2 * (1 + 1e-9))
                    self.assertTrue(np.all(linear @ y + (quad @ y) @ y <= allowance + 1e-8))
                    np.testing.assert_allclose(gain @ y, gain @ x, rtol=2e-7)

    def test_reject_invalid_problem(self):
        for gram, gain, quad, allowance, radius in (
                (-1., 1., 0., 0., 1.), (1., np.nan, 0., 0., 1.),
                (1., 1., -1., 1., 1.), (1., 1., 1., -.1, 1.),
                (1., 1., 1., 0., -1.)):
            with self.assertRaises(ValueError):
                solve([[gram]], [gain], [[0]], [[[quad]]], [allowance], radius)
