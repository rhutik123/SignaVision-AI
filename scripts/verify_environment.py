"""Environment verification and CPU smoke-test script for SignaVision AI.

Checks Python runtime, virtual environment status, OS/hardware metadata,
required package imports, and runs a minimal TensorFlow CPU smoke test.
Writes a readable report to reports/environment/environment_report.txt.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import os
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is importable when invoked as `python scripts/verify_environment.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402


@dataclass
class PackageCheckResult:
    """Result of attempting to import a required dependency."""

    name: str
    import_name: str
    ok: bool
    version: str | None = None
    error: str | None = None


def detect_ram_gb() -> tuple[float | None, float | None]:
    """Detect total and available physical RAM in GB on Windows or POSIX."""
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024**3
                return round(stat.ullTotalPhys / gb, 2), round(stat.ullAvailPhys / gb, 2)
        except Exception:
            return None, None
    elif hasattr(os, "sysconf"):
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            total_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            gb = 1024**3
            return (
                round((page_size * total_pages) / gb, 2),
                round((page_size * avail_pages) / gb, 2),
            )
        except Exception:
            return None, None
    return None, None


def get_pip_version() -> str:
    """Return installed pip version via importlib.metadata."""
    try:
        return importlib.metadata.version("pip")
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def is_virtualenv_active() -> bool:
    """Return True if running inside an isolated virtual environment."""
    return (
        hasattr(sys, "real_prefix")
        or sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    )


def check_package(display_name: str, import_name: str, dist_name: str | None = None) -> PackageCheckResult:
    """Attempt to import a module and retrieve its version."""
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", None)
        if not version and dist_name:
            try:
                version = importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                version = "unknown"
        return PackageCheckResult(
            name=display_name,
            import_name=import_name,
            ok=True,
            version=str(version or "unknown"),
        )
    except Exception as exc:
        return PackageCheckResult(
            name=display_name,
            import_name=import_name,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
        )


def run_tensorflow_cpu_smoke_test() -> dict[str, Any]:
    """Verify TensorFlow CPU device availability and run a small tensor op."""
    result: dict[str, Any] = {
        "imported": False,
        "tf_version": None,
        "keras_api_available": False,
        "cpu_devices": [],
        "gpu_devices": [],
        "smoke_test_passed": False,
        "smoke_test_output": None,
        "error": None,
    }
    try:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        result["imported"] = True
        result["tf_version"] = tf.__version__
        result["keras_api_available"] = hasattr(tf, "keras")

        cpus = tf.config.list_physical_devices("CPU")
        gpus = tf.config.list_physical_devices("GPU")
        result["cpu_devices"] = [d.name for d in cpus]
        result["gpu_devices"] = [d.name for d in gpus]

        if not cpus:
            result["error"] = "No CPU physical device detected by TensorFlow."
            return result

        with tf.device("/CPU:0"):
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32)
            b = tf.constant([[5.0, 6.0], [7.0, 8.0]], dtype=tf.float32)
            c = tf.matmul(a, b)
            computed = c.numpy().tolist()

        expected = [[19.0, 22.0], [43.0, 50.0]]
        result["smoke_test_output"] = computed
        result["smoke_test_passed"] = computed == expected
        if not result["smoke_test_passed"]:
            result["error"] = f"Unexpected matmul output: {computed}"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def collect_environment_report() -> tuple[dict[str, Any], list[PackageCheckResult], dict[str, Any]]:
    """Collect runtime metadata, package checks, and TensorFlow smoke test results."""
    total_ram, avail_ram = detect_ram_gb()
    runtime_info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "venv_active": is_virtualenv_active(),
        "sys_prefix": sys.prefix,
        "os": f"{platform.system()} {platform.release()}",
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "pip_version": get_pip_version(),
        "total_ram_gb": total_ram,
        "available_ram_gb": avail_ram,
    }

    packages_to_check = [
        ("TensorFlow", "tensorflow", "tensorflow"),
        ("NumPy", "numpy", "numpy"),
        ("Pandas", "pandas", "pandas"),
        ("OpenCV", "cv2", "opencv-python-headless"),
        ("Pillow", "PIL", "pillow"),
        ("Scikit-learn", "sklearn", "scikit-learn"),
        ("Streamlit", "streamlit", "streamlit"),
        ("Plotly", "plotly", "plotly"),
        ("Matplotlib", "matplotlib", "matplotlib"),
        ("ReportLab", "reportlab", "reportlab"),
        ("SQLite3 (stdlib)", "sqlite3", None),
    ]
    package_results = [
        check_package(display, mod, dist) for display, mod, dist in packages_to_check
    ]
    tf_smoke = run_tensorflow_cpu_smoke_test()
    return runtime_info, package_results, tf_smoke


def format_report(
    runtime_info: dict[str, Any],
    package_results: list[PackageCheckResult],
    tf_smoke: dict[str, Any],
) -> str:
    """Format verification results into a human-readable text report."""
    lines = [
        "SignaVision AI — Environment Verification Report",
        "=" * 55,
        f"Timestamp (UTC)   : {runtime_info['timestamp_utc']}",
        f"Python Version    : {runtime_info['python_version']}",
        f"Python Executable : {runtime_info['python_executable']}",
        f"VirtualEnv Active : {runtime_info['venv_active']}",
        f"sys.prefix        : {runtime_info['sys_prefix']}",
        f"pip Version       : {runtime_info['pip_version']}",
        f"Operating System  : {runtime_info['os']} ({runtime_info['os_version']})",
        f"Architecture      : {runtime_info['architecture']}",
        f"Total RAM (GB)    : {runtime_info['total_ram_gb'] if runtime_info['total_ram_gb'] is not None else 'Unavailable'}",
        f"Available RAM (GB): {runtime_info['available_ram_gb'] if runtime_info['available_ram_gb'] is not None else 'Unavailable'}",
        "",
        "Dependency Import Checks",
        "-" * 55,
    ]

    for pkg in package_results:
        if pkg.ok:
            lines.append(f"[OK]   {pkg.name:<18} version={pkg.version}")
        else:
            lines.append(f"[FAIL] {pkg.name:<18} error={pkg.error}")

    lines.extend(
        [
            "",
            "TensorFlow CPU Smoke Test",
            "-" * 55,
            f"Imported           : {tf_smoke['imported']}",
            f"TensorFlow Version : {tf_smoke['tf_version']}",
            f"tf.keras Available : {tf_smoke['keras_api_available']}",
            f"CPU Devices        : {tf_smoke['cpu_devices']}",
            f"GPU Devices        : {tf_smoke['gpu_devices']} (GPU optional / not required)",
            f"Smoke Test Passed  : {tf_smoke['smoke_test_passed']}",
            f"Smoke Test Output  : {tf_smoke['smoke_test_output']}",
        ]
    )
    if tf_smoke["error"]:
        lines.append(f"Error              : {tf_smoke['error']}")

    all_pkgs_ok = all(p.ok for p in package_results)
    overall_ok = all_pkgs_ok and tf_smoke["smoke_test_passed"]
    lines.extend(
        [
            "",
            f"OVERALL STATUS: {'PASS' if overall_ok else 'FAIL'}",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    """Run environment verification, print report, and save to reports/environment/."""
    settings = get_settings()
    settings.ensure_directories()

    runtime_info, package_results, tf_smoke = collect_environment_report()
    report_text = format_report(runtime_info, package_results, tf_smoke)

    report_path = settings.environment_reports_dir / "environment_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"Saved report to: {report_path}")

    all_pkgs_ok = all(p.ok for p in package_results)
    return 0 if (all_pkgs_ok and tf_smoke["smoke_test_passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
