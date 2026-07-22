#!/usr/bin/env python3
"""Fail if the public source tree contains private or generated artifacts."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = {
    Path("LICENSE"),
    Path("THIRD_PARTY_NOTICES.md"),
    Path("augmentation/LICENSE"),
    Path("policy/Dynamic_Aware_DP3/3D-Diffusion-Policy/LICENSE"),
}
BLOCKED_SUFFIXES = {
    ".ckpt",
    ".h5",
    ".hdf5",
    ".npy",
    ".npz",
    ".pkl",
    ".pickle",
    ".pt",
    ".pth",
    ".safetensors",
}
BLOCKED_PARTS = {
    ".claude",
    ".idea",
    ".pytest_cache",
    ".vscode",
    "__pycache__",
    "eval_result",
    "experiments",
    "logs",
}
SECRET_PATTERNS = {
    "private key": re.compile(
        r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----"
    ),
    "AWS key": re.compile(r"AKIA[0-9A-Z]{16}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "Hugging Face token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "OpenAI key": re.compile(r"sk-[A-Za-z0-9]{20,}"),
    "credential URL": re.compile(r"https?://[^/\s:@]+:[^/\s@]+@"),
    "private subscription": re.compile("liangxin" + r"\.xyz|OwO" + "="),
}
TEXT_SUFFIXES = {
    "",
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".srdf",
    ".toml",
    ".txt",
    ".urdf",
    ".xml",
    ".yaml",
    ".yml",
}


def release_files() -> list[Path]:
    if (ROOT / ".git").exists():
        output = subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=ROOT
        )
        return [ROOT / raw.decode() for raw in output.split(b"\0") if raw]
    excluded_roots = {"assets", "data", "eval_result", "logs"}
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file()
        and ".git" not in path.parts
        and not (set(path.relative_to(ROOT).parts) & excluded_roots)
    ]


def main() -> int:
    failures: list[str] = []
    files = release_files()
    relative_files = {path.relative_to(ROOT) for path in files}
    for required in sorted(REQUIRED_FILES):
        if required not in relative_files:
            failures.append(f"missing required file: {required}")

    for path in files:
        relative = path.relative_to(ROOT)
        if not path.exists():
            failures.append(f"tracked path does not exist: {relative}")
            continue
        if path.is_symlink():
            target = os.readlink(path)
            if os.path.isabs(target):
                failures.append(f"absolute symlink: {relative} -> {target}")
            continue
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            failures.append(f"generated/binary artifact: {relative}")
        if set(relative.parts) & BLOCKED_PARTS:
            failures.append(f"workspace artifact: {relative}")
        if re.search(r"_\d{8}_\d{6}\.ya?ml$", relative.as_posix()):
            failures.append(f"generated task config: {relative}")
        if any(part.endswith((".bak", ".orig", ".tmp")) for part in relative.parts):
            failures.append(f"backup/temp artifact: {relative}")
        if path.stat().st_size > 10_000_000:
            failures.append(
                f"large source artifact: {relative} ({path.stat().st_size} bytes)"
            )
        if path.suffix.lower() not in TEXT_SUFFIXES or path.stat().st_size > 5_000_000:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        home_prefix = "/" + "home" + "/"
        if re.search(re.escape(home_prefix) + r"[^/\s]+", text):
            failures.append(f"developer home path: {relative}")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(text):
                failures.append(f"{label}: {relative}")

    if failures:
        for failure in sorted(set(failures)):
            print(f"RELEASE_AUDIT_FAIL {failure}", file=sys.stderr)
        return 1
    print(f"RELEASE_AUDIT_OK files={len(files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
