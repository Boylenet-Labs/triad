"""Wrap-safe Intel RAPL energy and power delta reader for pkg and psys domains.

All readings produced by this module come from on-package Linux powercap
(Intel RAPL) sysfs counters such as ``package-0``, ``core``, ``uncore``, and
``psys``. They are NEVER external wall-meter measurements.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_POWERCAP_ROOT = Path("/sys/class/powercap")

# Canonical names mapped from Linux powercap zone ``name`` files.
CANONICAL_ZONE_ALIASES: dict[str, str] = {
    "package-0": "pkg",
    "package-1": "pkg-1",
    "core": "core",
    "uncore": "uncore",
    "dram": "dram",
    "psys": "psys",
}


def canonical_zone_name(raw_name: str) -> str:
    """Normalize a powercap zone name (e.g. ``package-0`` -> ``pkg``)."""
    name = raw_name.strip().lower()
    return CANONICAL_ZONE_ALIASES.get(name, name)


@dataclass(frozen=True)
class RaplDomainReading:
    """Single counter snapshot for one Intel RAPL powercap domain."""

    domain_id: str
    zone_name: str
    raw_name: str
    energy_uj: int
    max_energy_range_uj: int
    monotonic_s: float
    source: str = "intel-rapl-sysfs"


@dataclass(frozen=True)
class RaplDelta:
    """Wrap-safe energy and average power delta across two RAPL snapshots."""

    domain_id: str
    zone_name: str
    energy_uj_delta: int
    energy_joules: float
    elapsed_s: float
    avg_watts: float
    wrapped: bool
    meter_location: str = "on-package Intel RAPL (not external wall meter)"


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    txt = _read_text(path)
    if txt is None:
        return None
    try:
        return int(txt)
    except ValueError:
        return None


def wrap_safe_energy_delta(
    start_uj: int, end_uj: int, max_energy_range_uj: int
) -> tuple[int, bool]:
    """Compute energy delta in microjoules handling single counter wraparound.

    Raises:
        ValueError: If ``max_energy_range_uj <= 0`` or counters are negative or
            exceed the reported counter range.
    """
    if max_energy_range_uj <= 0:
        raise ValueError(f"max_energy_range_uj must be positive, got {max_energy_range_uj}")
    if start_uj < 0 or end_uj < 0:
        raise ValueError(f"energy counters must be non-negative: start={start_uj}, end={end_uj}")
    if start_uj >= max_energy_range_uj or end_uj >= max_energy_range_uj:
        raise ValueError(
            f"energy counter exceeds max_energy_range_uj={max_energy_range_uj}: "
            f"start={start_uj}, end={end_uj}"
        )
    if end_uj >= start_uj:
        return end_uj - start_uj, False
    return (max_energy_range_uj - start_uj) + end_uj, True


def compute_rapl_delta(start: RaplDomainReading, end: RaplDomainReading) -> RaplDelta:
    """Compute wrap-safe energy delta and average watts between two readings."""
    if start.domain_id != end.domain_id:
        raise ValueError(f"mismatched RAPL domains: {start.domain_id!r} vs {end.domain_id!r}")
    elapsed_s = end.monotonic_s - start.monotonic_s
    if elapsed_s <= 0:
        raise ValueError(f"elapsed_s must be positive, got {elapsed_s}")
    max_range = max(start.max_energy_range_uj, end.max_energy_range_uj)
    delta_uj, wrapped = wrap_safe_energy_delta(start.energy_uj, end.energy_uj, max_range)
    energy_j = delta_uj / 1_000_000.0
    return RaplDelta(
        domain_id=start.domain_id,
        zone_name=start.zone_name,
        energy_uj_delta=delta_uj,
        energy_joules=round(energy_j, 6),
        elapsed_s=round(elapsed_s, 6),
        avg_watts=round(energy_j / elapsed_s, 4),
        wrapped=wrapped,
    )


def compute_deltas(
    start_map: Mapping[str, RaplDomainReading],
    end_map: Mapping[str, RaplDomainReading],
) -> dict[str, RaplDelta]:
    """Compute deltas for all common domains present in both snapshots."""
    out: dict[str, RaplDelta] = {}
    for domain_id, s_reading in start_map.items():
        e_reading = end_map.get(domain_id)
        if e_reading is not None:
            out[domain_id] = compute_rapl_delta(s_reading, e_reading)
    return out


class RaplSampler:
    """Reads Intel RAPL sysfs domains with explicit ``pkg`` / ``psys`` preference.

    Prefers ``intel-rapl:*`` MSR domains over ``intel-rapl-mmio:*`` when both
    expose the same canonical zone name, avoiding double-counting.
    """

    def __init__(
        self,
        powercap_root: Path = DEFAULT_POWERCAP_ROOT,
        include_mmio: bool = False,
        zones: Sequence[str] | None = None,
    ) -> None:
        self.powercap_root = Path(powercap_root)
        self.include_mmio = include_mmio
        self.zone_filter = {canonical_zone_name(z) for z in zones} if zones is not None else None

    def discover_domains(self) -> list[tuple[str, str, str, Path]]:
        """Return ``(domain_id, canonical_zone, raw_name, path)`` entries."""
        if not self.powercap_root.is_dir():
            return []
        found: list[tuple[str, str, str, Path]] = []
        for entry in sorted(self.powercap_root.iterdir()):
            name = entry.name
            if not name.startswith("intel-rapl"):
                continue
            if not self.include_mmio and name.startswith("intel-rapl-mmio"):
                continue
            candidates = [entry]
            try:
                for sub in sorted(entry.iterdir()):
                    if sub.is_dir() and sub.name.startswith(name + ":"):
                        candidates.append(sub)
            except OSError:
                pass
            for cand in candidates:
                if not (cand / "energy_uj").exists() or not (cand / "max_energy_range_uj").exists():
                    continue
                raw_zone = _read_text(cand / "name")
                if not raw_zone:
                    continue
                canon = canonical_zone_name(raw_zone)
                if self.zone_filter is not None and canon not in self.zone_filter:
                    continue
                found.append((cand.name, canon, raw_zone, cand))
        return found

    def sample(self, monotonic_s: float | None = None) -> dict[str, RaplDomainReading]:
        """Take a single monotonic snapshot keyed by ``domain_id``."""
        ts = time.monotonic() if monotonic_s is None else monotonic_s
        readings: dict[str, RaplDomainReading] = {}
        for domain_id, canon, raw_zone, path in self.discover_domains():
            energy_uj = _read_int(path / "energy_uj")
            max_range_uj = _read_int(path / "max_energy_range_uj")
            if energy_uj is None or max_range_uj is None or max_range_uj <= 0:
                continue
            readings[domain_id] = RaplDomainReading(
                domain_id=domain_id,
                zone_name=canon,
                raw_name=raw_zone,
                energy_uj=energy_uj,
                max_energy_range_uj=max_range_uj,
                monotonic_s=ts,
            )
        return readings

    def sample_by_zone(self, monotonic_s: float | None = None) -> dict[str, RaplDomainReading]:
        """Take a snapshot keyed by canonical zone name (e.g. ``pkg``, ``psys``)."""
        by_domain = self.sample(monotonic_s=monotonic_s)
        by_zone: dict[str, RaplDomainReading] = {}
        for domain_id in sorted(by_domain):
            r = by_domain[domain_id]
            # Keep first non-MMIO domain per zone (sorted order puts intel-rapl: before mmio).
            by_zone.setdefault(r.zone_name, r)
        return by_zone

    def measure_window(self, duration_s: float) -> dict[str, RaplDelta]:
        """Sleep ``duration_s`` and return wrap-safe deltas keyed by canonical zone."""
        if duration_s <= 0:
            raise ValueError(f"duration_s must be positive, got {duration_s}")
        start = self.sample_by_zone()
        time.sleep(duration_s)
        end = self.sample_by_zone()
        out: dict[str, RaplDelta] = {}
        for zone, s_r in start.items():
            e_r = end.get(zone)
            if e_r is not None and s_r.domain_id == e_r.domain_id:
                out[zone] = compute_rapl_delta(s_r, e_r)
        return out
