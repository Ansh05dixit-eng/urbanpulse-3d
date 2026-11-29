"""PHASE 0 SELF-TEST for UrbanPulse 2.0 (3D).

Run it with:
    python scripts/verify_setup.py

It checks that your computer is actually ready to build the project:
  1. Python version is new enough.
  2. You are inside the virtual environment (not the system Python).
  3. Every required library imports correctly.
  4. The project folders exist and are writable.
  5. src/config.py loads and knows the six cities.

Exit code 0 = everything passed. Exit code 1 = at least one FAIL.
Nothing here touches the internet, your database or GitHub.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Make "src" importable no matter which folder we run the script from.
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MIN_PYTHON = (3, 10)

# Library name shown to the user -> import name used by Python.
REQUIRED_LIBS = {
    "streamlit": "streamlit",
    "pydeck": "pydeck",
    "plotly": "plotly",
    "pandas": "pandas",
    "numpy": "numpy",
    "requests": "requests",
    "scikit-learn": "sklearn",
    "joblib": "joblib",
    "python-dotenv": "dotenv",
    "pytest": "pytest",
}

results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, detail: str = "") -> None:
    """Print one line and remember the result for the final summary."""
    results.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    line = f"[{status}] {name}"
    if detail:
        line += f"  ->  {detail}"
    print(line)


def check_python() -> None:
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    record(
        "Python version",
        sys.version_info[:2] >= MIN_PYTHON,
        f"{version} at {sys.executable}",
    )


def check_virtualenv() -> None:
    # Inside a venv, sys.prefix points at the venv folder and differs from
    # sys.base_prefix (the "real" Python installation).
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    record(
        "Virtual environment active",
        in_venv,
        "venv detected" if in_venv else "NOT in a venv - activate .venv first",
    )


def check_libraries() -> None:
    for friendly_name, import_name in REQUIRED_LIBS.items():
        try:
            module = importlib.import_module(import_name)
            version = getattr(module, "__version__", "unknown")
            record(f"import {friendly_name}", True, f"v{version}")
        except Exception as exc:  # noqa: BLE001 - we want any error printed
            record(f"import {friendly_name}", False, f"{type(exc).__name__}: {exc}")


def check_folders() -> None:
    for relative in ["src", "data", "models", "scripts", "tests", ".github/workflows"]:
        folder = PROJECT_ROOT / relative
        record(f"folder exists: {relative}", folder.is_dir(), str(folder))

    data_dir = PROJECT_ROOT / "data"
    probe = data_dir / ".write_probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        record("data/ folder is writable", True, "created and deleted a probe file")
    except Exception as exc:  # noqa: BLE001
        record("data/ folder is writable", False, f"{type(exc).__name__}: {exc}")


def check_config() -> None:
    try:
        from src import config
    except Exception as exc:  # noqa: BLE001
        record("src/config.py imports", False, f"{type(exc).__name__}: {exc}")
        return

    record("src/config.py imports", True, f"{len(config.CITIES)} cities configured")
    record(
        "six cities configured",
        len(config.CITIES) == 6,
        ", ".join(config.CITIES.keys()),
    )
    record(
        "AQI band helper works",
        config.aqi_band(245) == "Poor",
        f"aqi_band(245) = {config.aqi_band(245)}",
    )


def main() -> int:
    print("=" * 68)
    print(" UrbanPulse 2.0 (3D)  -  PHASE 0 SETUP VERIFICATION")
    print("=" * 68)

    check_python()
    check_virtualenv()
    check_libraries()
    check_folders()
    check_config()

    failed = [name for name, ok, _ in results if not ok]
    print("-" * 68)
    if failed:
        print(f"RESULT: {len(failed)} check(s) FAILED:")
        for name in failed:
            print(f"   - {name}")
        print("\nFix the FAIL lines above, then run this script again.")
        return 1

    print(f"RESULT: all {len(results)} checks PASSED. Phase 0 is complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
