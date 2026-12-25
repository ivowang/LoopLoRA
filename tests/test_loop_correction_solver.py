"""Geometry checks, independent of either training backend."""
import unittest
import numpy as np

from looplora.correction_solve import ball, constrained_pair


def solve(a, s, d, r):
    a, s, d = [np.asarray(x, dtype=float) for x in (a, s, d)]
    result = ball(a @ a.T, a @ s, s @ s, d, r)
    x = result.scale * s + result.coef @ a
    np.testing.assert_allclose(a @ x, result.change, atol=2e-8)
    np.testing.assert_allclose(s @ x, result.gain, atol=2e-8)
    assert np.linalg.norm(x) <= r + 2e-8
    assert np.all(a @ x >= -d - 2e-8)
    return x


class Ball(unittest.TestCase):
    def test_parallel_objective(self):
        # The last constraint is slack at the minimum-norm maximizer.
        x = solve([[1, 0, 0], [4, 0, 2], [4, -2, 3]], [-1, 0, 0], [.2, .3, .2], 1.)
        np.testing.assert_allclose(x, [-.2, 0, .25], atol=1e-10)
        np.testing.assert_allclose(solve([[2]], [-1], [.3], 1), [-.15], atol=1e-10)

    def test_null_and_dependent(self):
        a = [[0, 0], [1, 0], [-2, 0], [1, 0]]
        d = [0] * 4
        for s, r in [([0, 0], 1), ([2, 3], 0)]:
            np.testing.assert_array_equal(solve(a, s, d, r), [0, 0])
        np.testing.assert_allclose(solve(a, [2, 3], d, 1), [0, 1], atol=1e-10)
        np.testing.assert_allclose(solve(a, [-1, 0], d, 1), [0, 0], atol=1e-10)

    def test_random_reference(self):
        from scipy.optimize import minimize
        rng = np.random.default_rng(239)
        for _ in range(60):
            a, s = rng.normal(size=(9, 12)), rng.normal(size=12)
            d = rng.uniform(size=9) * rng.integers(2, size=9)
            r = rng.uniform(.02, 1)
            x = solve(a, s, d, r)
            ref = minimize(lambda z: -s @ z, np.zeros_like(s), jac=lambda z: -s,
                           constraints=({'type': 'ineq', 'fun': lambda z: a @ z+d,
                                         'jac': lambda z: a},
                                        {'type': 'ineq', 'fun': lambda z: r*r-z@z,
                                         'jac': lambda z: -2*z}),
                           method='SLSQP', options={'ftol': 1e-11, 'maxiter': 300})
            self.assertAlmostEqual(s @ x, -ref.fun, places=6)

    def test_two_loops_from_single_conflict(self):
        # v is the shared scalar, z=(a,-a). Old score change -3v+a.
        # max 3v+a with 2v²+2a²<=2 is at a=3v on the boundary.
        pair = constrained_pair(np.array([[4.5]]), np.array([-4.5]), 4.5,
                                np.array([[.5, -.5]]), np.array([.5, -.5]),
                                np.array([True]), np.array([0.]), np.sqrt(2), 1.)
        self.assertAlmostEqual(pair.shared.gain, 0.)
        self.assertAlmostEqual(pair.joint.gain, 6 / np.sqrt(10))
        np.testing.assert_allclose(pair.z, np.array([3, -3]) / np.sqrt(10))
        np.testing.assert_allclose(pair.joint.change, [0.], atol=1e-10)

    def test_all_rows_but_only_conflict_span(self):
        rng = np.random.default_rng(11)
        for _ in range(50):
            g = rng.normal(size=(12, 32))
            h = rng.normal(size=(12, 15))
            s = rng.normal(size=32)
            t = rng.normal(size=15)
            inc = rng.random(12) < .4
            b = rng.random(12) * .5
            rho = .07
            a = constrained_pair(g@g.T, g@s, s@s, h, t, inc, b, .55, rho)
            v = a.joint.scale*s + a.joint.coef@g
            z = a.z
            np.testing.assert_allclose(g @ v+h @ z, a.joint.change, atol=1e-8)
            np.testing.assert_allclose(s @ v+t @ z, a.joint.gain, atol=1e-8)
            np.testing.assert_allclose(np.linalg.pinv(h[inc])@h[inc]@z, z, atol=1e-8)
            self.assertTrue(np.all(a.joint.change >= np.minimum(0., a.shared.change)-1e-8))
            self.assertGreaterEqual(a.joint.gain+1e-9, a.shared.gain)
            self.assertLessEqual(v@v + rho*(z@z), .55**2 + 1e-9)

    def test_minimum_correction_on_flat_optimum(self):
        g = np.array([[1., 0.], [-2., 1.]])
        s = np.array([-2., -1.])
        h = np.array([[0., 0.], [4., -4.]])/np.sqrt(2.)
        pair = constrained_pair(g @ g.T, g @ s, s @ s, h, -h[1],
                                np.array([False, True]), np.array([.8, 0.]), 1., 1.)
        self.assertAlmostEqual(pair.joint.gain, 3.2)
        self.assertAlmostEqual(np.linalg.norm(pair.z), .265482575, places=6)
        v = pair.joint.scale*s + pair.joint.coef @ g
        self.assertAlmostEqual(v@v + pair.z@pair.z, 1., places=7)

    def test_row_unit_does_not_remove_a_correction_direction(self):
        for eps in (1., 1e-11):
            g = np.diag([1., eps])
            h = np.array([[1., 0., -1., 0.], [0., eps, 0., -eps]])/np.sqrt(2.)
            pair = constrained_pair(g @ g.T, np.zeros(2), 0., h, h[1]/eps,
                                    np.ones(2, dtype=bool), np.zeros(2), 1., 1.)
            self.assertEqual(pair.span, 2)
            self.assertAlmostEqual(pair.joint.gain, 1.)

    def test_disabled_depth(self):
        a = constrained_pair(np.eye(1), np.array([-.5]), 2., np.zeros((1, 2)),
                             np.ones(2), np.array([True]), np.ones(1), 1., .01)
        self.assertEqual(a.shared.gain, a.joint.gain)
        np.testing.assert_array_equal(a.z, np.zeros(2))
