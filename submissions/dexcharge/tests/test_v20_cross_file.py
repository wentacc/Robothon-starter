from dexcharge.v20_evaluate import _comparison_rows


def test_cross_file_comparison_keeps_case_and_seed():
    rows = [{"case": "nominal", "seed": 1, "controller": "V20PhysicalProbeController", "success": True}]
    comparison = _comparison_rows(rows)
    assert comparison[0]["case"] == "nominal"
    assert comparison[0]["seed"] == 1
