"""Run and save every check the course data repository supplies:  python -m scripts.validate_supplied

The manual requires verifying the supplied MQAR generator's invariant checks before training; we also keep the
repository's checksum, asset-validation and unit-test results so supplied data is never trusted unverified.

Known, documented exception: SHA256SUMS.json still lists scripts/check_release_STAFF_LEGACY.py, which the latest
upstream commit deleted. That single missing file is recorded but not treated as a failure. Every other checksum
must match (they do only with LF line endings: clone with core.autocrlf=false, see README §2).
"""
from __future__ import annotations

import subprocess
import sys

from common.utils import DATA_REPO, git_commit, log, rel, save_json

KNOWN_DELETED = {"scripts/check_release_STAFF_LEGACY.py"}


def _run(args: list[str]) -> dict:
    r = subprocess.run([sys.executable, *args], cwd=DATA_REPO, capture_output=True, text=True, encoding="utf-8")
    return {"command": " ".join(args), "returncode": r.returncode, "stdout": r.stdout[-4000:],
            "stderr": r.stderr[-4000:]}


def main():
    out = {"data_repo_commit": git_commit(DATA_REPO), "checks": {}}
    cs = _run(["scripts/verify_checksums.py"])
    failures = [ln.strip()[2:] for ln in cs["stdout"].splitlines() if ln.strip().startswith("- ")]
    cs["unexpected_failures"] = sorted(set(failures) - KNOWN_DELETED)
    cs["known_deleted_files"] = sorted(set(failures) & KNOWN_DELETED)
    cs["passed"] = cs["returncode"] == 0 or not cs["unexpected_failures"]
    out["checks"]["checksums"] = cs
    for name, args in [("validate_assets", ["scripts/validate_assets.py"]),
                       ("unit_tests", ["-m", "unittest", "discover", "-s", "tests"]),
                       ("mqar_generator_9216_invariants", ["scripts/mqar_generator.py"])]:
        res = _run(args)
        res["passed"] = res["returncode"] == 0
        out["checks"][name] = res
    out["all_passed"] = all(c["passed"] for c in out["checks"].values())
    save_json(out, rel("results/setup/supplied_data_validation.json"))
    for name, c in out["checks"].items():
        log(f"{name}: {'PASS' if c['passed'] else 'FAIL'}")
    if not out["all_passed"]:
        sys.exit("supplied-data validation failed; see results/setup/supplied_data_validation.json")


if __name__ == "__main__":
    main()
