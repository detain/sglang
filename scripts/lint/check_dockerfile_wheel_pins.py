#!/usr/bin/env python3
"""Check that Dockerfile wheel-pin ARGs match the python/pyproject.toml pins.

RESTORED at merge-#8 B2. This era's gate was created for docker/Dockerfile.cu134's
source-built deep-gemm/deep-ep wheels; upstream #55432 (c969aeb255) made
docker/Dockerfile the CUDA 13.4 image, removed .cu134 and its source builds, and
deleted this check -- leaving upstream's bump *tool*
(scripts/release/bump_flashinfer_version.py) as the only alignment mechanism.
The era lesson (merge-#7 C1) is that pinned lines need a lint that BITES, so the
check returns under the same name covering the drift classes that survive the
wheel-first image:

  * ``flashinfer_python[cu13]==X`` in pyproject  <-> every default of ARG
    FLASHINFER_VERSION under docker/ (the image installs its flashinfer-jit-cache
    and cubin artifacts under this same version);
  * ``sglang-kernel==X`` in pyproject            <-> every default of ARG
    SGL_KERNEL_VERSION;
  * ARG CUDA_VERSION=<maj>.<min>.<patch>         <-> the pytorch index tag cu<maj><min>
    in pyproject's [tool.uv] (the image's toolkit must be the CUDA minor torch ships);
  * the source-build pair (sgl-deep-gemm / sgl-deep-ep) stays in the map: those
    wheels now come from the index, so a missing ARG is only noted -- but the day
    a Dockerfile re-adds one, a pin drift is an error again.

What this check CANNOT verify on a CPU seat is recorded, not asserted: that the
image actually BUILDS, and the flashinfer-jit-cache/cubin wheel tags' CUDA minor
they download (docker build window facts; census note in the wave report).
"""

import glob
import re
import sys
import tomllib
from collections import defaultdict

PYPROJECT = "python/pyproject.toml"

# Package name -> how its pyproject pin maps to Dockerfile ARG defaults.
# required: a pinned package whose ARG vanished from every Dockerfile is a dead
# check (era law: the lint must bite), so it errors; optional packages are noted.
# prefix: text the Dockerfile default carries before the bare version.
WHEEL_ARGS = {
    "flashinfer_python": {
        "FLASHINFER_VERSION": {"prefix": "", "required": True},
    },
    "sglang_kernel": {
        "SGL_KERNEL_VERSION": {"prefix": "", "required": True},
    },
    "sgl_deep_gemm": {
        "SGL_DEEP_GEMM_VERSION": {"prefix": "", "required": False},
        "DEEPGEMM_REF": {"prefix": "v", "required": False},
    },
    "sgl_deep_ep": {
        "SGL_DEEP_EP_VERSION": {"prefix": "", "required": False},
    },
}

# `package[extras]==X` (or bare `package==X`); the Dockerfiles pin the exact
# version, so ranges or markers do not count as the pin.
_EXACT_PIN = re.compile(r"([\w.-]+)(?:\[[^\]]+\])?==([\w.+-]+)$")
# `ARG NAME=default`, possibly indented.
_ARG_DEFAULT = re.compile(r"^\s*ARG\s+(\w+)=(\S.*)$", re.MULTILINE)
# The pytorch index URL carries the CUDA family tag, e.g. .../whl/cu134 = CUDA 13.4
# (one trailing minor digit; the CUDA majors in service are double-digit).
_CU_INDEX = re.compile(r"/whl/cu(\d+)(\d)")
_CUDA_MAJOR_MINOR = re.compile(r"^(\d+)\.(\d+)(?:\.|$)")


def _norm(name: str) -> str:
    return name.replace("-", "_").lower()


def pyproject_pins(path: str) -> dict[str, list[str]]:
    """package -> every exact ``==`` version in project.dependencies."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    pins: dict[str, list[str]] = defaultdict(list)
    for dep in data["project"]["dependencies"]:
        match = _EXACT_PIN.search(dep)
        if match:
            pins[_norm(match.group(1))].append(match.group(2))
    return dict(pins)


def docker_arg_defaults() -> dict[str, list[tuple[str, str]]]:
    """ARG name -> (path, default) for every ``ARG NAME=default`` under docker/."""
    defaults: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for path in sorted(glob.glob("docker/**/*Dockerfile*", recursive=True)):
        with open(path, encoding="utf-8") as f:
            for name, value in _ARG_DEFAULT.findall(f.read()):
                defaults[name].append((path, value.strip()))
    return dict(defaults)


def pyproject_cuda_minor(path: str) -> tuple[str, str] | None:
    """The (major, minor) of the ``/whl/cuNNN`` pytorch index, if one is configured."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    for index in data.get("tool", {}).get("uv", {}).get("index", []):
        match = _CU_INDEX.search(str(index.get("url", "")))
        if match:
            return match.group(1), match.group(2)
    return None


def check_wheel_args(pins: dict, defaults: dict) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    notes: list[str] = []
    for package, args in WHEEL_ARGS.items():
        versions = pins.get(package, [])
        if not versions:
            notes.append(f"{PYPROJECT}: no exact pin for {package}; nothing to align")
            continue
        if len(versions) != 1:
            errors.append(f"{PYPROJECT}: expected one exact '{package}==X' pin")
            continue
        version = versions[0]
        for arg, policy in args.items():
            sites = defaults.get(arg, [])
            if not sites:
                message = f"no Dockerfile sets ARG {arg}= (for {package})"
                (errors if policy["required"] else notes).append(
                    message + ("" if not policy["required"] else "; this check is dead")
                )
                continue
            for path, value in sites:
                if value != policy["prefix"] + version:
                    errors.append(
                        f"{path}: ARG {arg}={value}, expected "
                        f"{policy['prefix']}{version} to match {package}=={version} "
                        f"in {PYPROJECT}"
                    )
    return errors, notes


def check_cuda_minor(defaults: dict, cuda_minor: tuple[str, str] | None) -> list[str]:
    if cuda_minor is None:
        return []
    errors = []
    for path, value in defaults.get("CUDA_VERSION", []):
        match = _CUDA_MAJOR_MINOR.match(value)
        family = f"cu{cuda_minor[0]}{cuda_minor[1]}"
        if match is None or (match.group(1), match.group(2)) != cuda_minor:
            errors.append(
                f"{path}: ARG CUDA_VERSION={value} does not carry the CUDA minor "
                f"of the {PYPROJECT} pytorch index ({family})"
            )
    return errors


def main() -> int:
    pins = pyproject_pins(PYPROJECT)
    defaults = docker_arg_defaults()

    errors, notes = check_wheel_args(pins, defaults)
    errors += check_cuda_minor(defaults, pyproject_cuda_minor(PYPROJECT))

    for note in notes:
        print(f"NOTE: {note}")
    for error in errors:
        print(f"ERROR: {error}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
