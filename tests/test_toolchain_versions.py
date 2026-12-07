from tileinfer.contracts.plan import VersionTriangle


def test_empty_toolchain_is_omitted_so_existing_plan_ids_do_not_move() -> None:
    versions = VersionTriangle("0.23.0", "0.23.0", "3.12.14", torch="2.10.0+cpu")
    assert "toolchain" not in versions.as_dict()


def test_toolchain_roundtrips_with_a_stable_order() -> None:
    versions = VersionTriangle(
        "0.23.0",
        "0.23.0",
        "3.12.14",
        toolchain={"deep_gemm": "0.1.6", "cann": "9.3.0"},
    )
    payload = versions.as_dict()
    assert payload["toolchain"] == {"cann": "9.3.0", "deep_gemm": "0.1.6"}
    restored = VersionTriangle.from_dict(payload)
    assert dict(restored.toolchain) == payload["toolchain"]
