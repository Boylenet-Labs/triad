"""Unit tests for wrap-safe Intel RAPL delta math and sysfs domain discovery."""

from __future__ import annotations

from pathlib import Path

import pytest

from triad.rapl import (
    RaplDomainReading,
    RaplSampler,
    canonical_zone_name,
    compute_deltas,
    compute_rapl_delta,
    wrap_safe_energy_delta,
)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_canonical_zone_name() -> None:
    assert canonical_zone_name("package-0") == "pkg"
    assert canonical_zone_name("PSYS") == "psys"
    assert canonical_zone_name("core") == "core"
    assert canonical_zone_name("uncore") == "uncore"


def test_wrap_safe_delta_normal_and_wrapped() -> None:
    delta, wrapped = wrap_safe_energy_delta(100_000, 350_000, 1_000_000)
    assert delta == 250_000
    assert wrapped is False

    delta_w, wrapped_w = wrap_safe_energy_delta(950_000, 50_000, 1_000_000)
    assert delta_w == 100_000
    assert wrapped_w is True


def test_wrap_safe_delta_validation_errors() -> None:
    with pytest.raises(ValueError):
        wrap_safe_energy_delta(10, 20, 0)
    with pytest.raises(ValueError):
        wrap_safe_energy_delta(-1, 20, 100)
    with pytest.raises(ValueError):
        wrap_safe_energy_delta(100, 20, 100)


def test_compute_rapl_delta_matches_arrow_lake_scale() -> None:
    max_r = 262_143_328_850
    s = RaplDomainReading("intel-rapl:0", "pkg", "package-0", 1_000_000, max_r, 10.0)
    e = RaplDomainReading("intel-rapl:0", "pkg", "package-0", 207_400_000, max_r, 22.0)
    d = compute_rapl_delta(s, e)
    assert d.wrapped is False
    assert d.elapsed_s == 12.0
    assert d.energy_joules == pytest.approx(206.4)
    assert d.avg_watts == pytest.approx(17.2)
    assert "not external wall meter" in d.meter_location


def test_compute_rapl_delta_wraparound_and_mismatch() -> None:
    max_r = 100_000_000
    s = RaplDomainReading("intel-rapl:1", "psys", "psys", 90_000_000, max_r, 0.0)
    e = RaplDomainReading("intel-rapl:1", "psys", "psys", 30_000_000, max_r, 1.0)
    d = compute_rapl_delta(s, e)
    assert d.wrapped is True
    assert d.energy_joules == pytest.approx(40.0)
    assert d.avg_watts == pytest.approx(40.0)

    other = RaplDomainReading("intel-rapl:0", "pkg", "package-0", 10, max_r, 1.0)
    with pytest.raises(ValueError):
        compute_rapl_delta(s, other)
    with pytest.raises(ValueError):
        compute_rapl_delta(
            s, RaplDomainReading("intel-rapl:1", "psys", "psys", 91_000_000, max_r, 0.0)
        )


def test_sampler_discovers_nested_subdomains_and_skips_mmio(tmp_path: Path) -> None:
    root = tmp_path / "powercap"
    _write(root / "intel-rapl:0" / "name", "package-0\n")
    _write(root / "intel-rapl:0" / "energy_uj", "1000000\n")
    _write(root / "intel-rapl:0" / "max_energy_range_uj", "262143328850\n")
    _write(root / "intel-rapl:0" / "intel-rapl:0:0" / "name", "core\n")
    _write(root / "intel-rapl:0" / "intel-rapl:0:0" / "energy_uj", "500000\n")
    _write(root / "intel-rapl:0" / "intel-rapl:0:0" / "max_energy_range_uj", "262143328850\n")
    _write(root / "intel-rapl:1" / "name", "psys\n")
    _write(root / "intel-rapl:1" / "energy_uj", "2000000\n")
    _write(root / "intel-rapl:1" / "max_energy_range_uj", "262143328850\n")
    _write(root / "intel-rapl-mmio:0" / "name", "package-0\n")
    _write(root / "intel-rapl-mmio:0" / "energy_uj", "9999999\n")
    _write(root / "intel-rapl-mmio:0" / "max_energy_range_uj", "262143328850\n")

    sampler = RaplSampler(powercap_root=root, include_mmio=False)
    snap0 = sampler.sample(monotonic_s=1.0)
    assert set(snap0) == {"intel-rapl:0", "intel-rapl:0:0", "intel-rapl:1"}
    by_zone = sampler.sample_by_zone(monotonic_s=1.0)
    assert by_zone["pkg"].domain_id == "intel-rapl:0"
    assert by_zone["core"].domain_id == "intel-rapl:0:0"
    assert by_zone["psys"].domain_id == "intel-rapl:1"

    _write(root / "intel-rapl:0" / "energy_uj", "18200000\n")
    _write(root / "intel-rapl:1" / "energy_uj", "46140000\n")
    snap1 = sampler.sample(monotonic_s=2.0)
    deltas = compute_deltas(snap0, snap1)
    assert deltas["intel-rapl:0"].avg_watts == pytest.approx(17.2)
    assert deltas["intel-rapl:1"].avg_watts == pytest.approx(44.14)
