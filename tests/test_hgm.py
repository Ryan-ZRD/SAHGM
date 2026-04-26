from core.aggregation.hierarchical_gradient_mapping import HierarchicalGradientMapper


def test_hgm_reconstructs_upper_layers():
    mapper = HierarchicalGradientMapper(alpha_m=0.2, beta_m=0.5, gamma_m=0.3)
    grouped = {
        "low": [{1: 1.0, 2: 2.0, 3: 3.0}],
        "medium": [{1: 1.5, 2: 2.5, 3: 3.5, 4: 4.5}],
        "high": [{1: 2.0, 2: 3.0, 3: 4.0, 4: 5.0, 5: 6.0}],
    }
    aggregated = mapper.aggregate(grouped, shared_layers=2, max_present_layer=5, cloud_layers=7)
    assert set(aggregated) == {1, 2, 3, 4, 5, 6, 7}
    assert aggregated[6] > 0.0
    assert aggregated[7] > 0.0


def test_hgm_shared_layers_equal_direct_average():
    mapper = HierarchicalGradientMapper()
    grouped = {
        "a": [{1: 2.0, 2: 4.0}],
        "b": [{1: 4.0, 2: 6.0}],
    }
    aggregated = mapper.aggregate(grouped, shared_layers=2, max_present_layer=2, cloud_layers=2)
    assert abs(aggregated[1] - 3.0) < 1e-8
    assert abs(aggregated[2] - 5.0) < 1e-8
