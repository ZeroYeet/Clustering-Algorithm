import numpy as np

from model.dca import _rho_bound, ip_dca


def test_rho_bound_matches_paper_equation_15():
    X = np.array([[-2.0, 1.0], [1.0, 3.0], [2.0, -1.0]])
    radius = np.sqrt((X**2).sum())
    alpha = radius + np.linalg.norm(X, axis=1).max()
    n_samples = X.shape[0]
    term = alpha**2 / n_samples + 1.0
    expected = n_samples * np.sqrt(term**2 + 16.0 * alpha**2 / n_samples)
    expected += n_samples * term

    assert np.isclose(_rho_bound(X, radius), expected)


def test_ip_dca_keeps_objective_nonincreasing_and_counts_updates():
    X = np.array(
        [
            [-3.0, -2.0],
            [-2.5, -2.0],
            [-2.0, -3.0],
            [2.0, 2.0],
            [2.5, 2.0],
            [3.0, 3.0],
        ]
    )

    result = ip_dca(X, n_clusters=2, max_iter=8, n_init=1, random_state=4)
    history = np.asarray(result["objective_history"])

    assert result["iterations"] == len(history) - 1
    assert result["iterations"] <= 8
    assert np.all(np.diff(history) <= 1e-10)
    assert np.allclose(result["memberships"].sum(axis=0), 1.0)


def test_ip_dca_is_translation_invariant_and_returns_original_centers():
    X = np.array(
        [
            [-3.0, -2.0],
            [-2.5, -2.0],
            [-2.0, -3.0],
            [2.0, 2.0],
            [2.5, 2.0],
            [3.0, 3.0],
        ]
    )
    initial_centers = X[[0, 3]]
    offset = np.array([100.0, -50.0])
    options = {
        "n_clusters": 2,
        "max_iter": 12,
        "tol": 0.0,
        "random_state": 4,
        "n_init": 1,
    }

    result = ip_dca(X, c_init=initial_centers, **options)
    shifted_result = ip_dca(
        X + offset,
        c_init=initial_centers + offset,
        **options,
    )

    assert np.array_equal(result["labels"], shifted_result["labels"])
    assert np.allclose(result["memberships"], shifted_result["memberships"])
    assert np.allclose(shifted_result["centers"] - result["centers"], offset)
    assert np.isclose(result["rho"], shifted_result["rho"])
    assert np.isclose(result["radius"], shifted_result["radius"])
    assert np.isclose(result["mssc"], shifted_result["mssc"])
    assert np.isclose(result["penalized_objective"], shifted_result["penalized_objective"])
