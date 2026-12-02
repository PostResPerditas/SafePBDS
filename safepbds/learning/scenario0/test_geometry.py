import numpy as np

from geometry import (
    metric,
    metric_from_jacobian,
    christoffel_symbols,
    christoffel_analytic
)


def test_metric():

    y = np.array([0.4, -0.7])

    for chart in ["north", "south"]:

        g1 = metric_from_jacobian(
            y, chart
        )

        g2 = metric(y)

        print(f"\n===== {chart} =====")

        print("Metric from Jacobian:\n", g1)

        print("Analytical metric:\n", g2)

        assert np.allclose(
            g1, g2,
            atol=1e-10,
            rtol=0
        )

        eigenvalues = np.linalg.eigvalsh(g1)

        print("Eigenvalues:", eigenvalues)

        assert np.all(eigenvalues > 0)

def test_christoffel():

    y = np.array([1.0, 0.0])

    Gamma1 = christoffel_symbols(y)
    Gamma2 = christoffel_analytic(y)

    print("Gamma from metric:\n", Gamma1)
    print("Analytical Gamma:\n", Gamma2)

    assert np.allclose(
        Gamma1, Gamma2,
        atol=1e-10,
        rtol=0
    )

    # Symmetry of lower indices.
    assert np.allclose(
        Gamma1,
        Gamma1.swapaxes(1, 2),
        atol=1e-10,
        rtol=0
    )

if __name__ == "__main__":
    # test_metric()
    test_christoffel()
