"""Ensure the BFCL V4 Memory data files exist locally.

Two modes, chosen automatically:

  * Local repo copy -- when ``data.bfcl_repo_path`` is set in config.yaml (or
    ``--bfcl-repo-path`` is passed), the required files are copied from an
    existing gorilla / BFCL checkout.
  * Remote download -- otherwise each file is fetched over HTTPS from the
    official GitHub repo (default: ShishirPatil/gorilla @ main).

The files land under ``<data_dir>/bfcl_eval/data/...`` mirroring the upstream
layout so the rest of the harness can reference stable relative paths.

Usage:
    python download_bfcl_data.py                 # use config.yaml
    python download_bfcl_data.py --force         # re-fetch even if present
    python download_bfcl_data.py --bfcl-repo-path /path/to/gorilla
"""

from __future__ import annotations

import argparse
import logging
import shutil
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

from data_loader import load_config

logger = logging.getLogger("bfcl_download")


def _ssl_context() -> ssl.SSLContext:
    """Build a verifying SSL context, preferring certifi's CA bundle.

    Works around the common macOS "CERTIFICATE_VERIFY_FAILED" error where the
    interpreter has no system CA bundle installed.
    """
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

# Paths relative to bfcl_eval/data/ that the harness needs.
REQUIRED_FILES: tuple[str, ...] = (
    "BFCL_v4_memory.json",
    "memory_prereq_conversation/memory_customer.json",
    "memory_prereq_conversation/memory_finance.json",
    "memory_prereq_conversation/memory_healthcare.json",
    "memory_prereq_conversation/memory_notetaker.json",
    "memory_prereq_conversation/memory_student.json",
    "possible_answer/BFCL_v4_memory.json",
)

# Files that must NEVER be ingested into Graphon (test queries + answer key).
DO_NOT_INGEST = {
    "BFCL_v4_memory.json",
    "possible_answer/BFCL_v4_memory.json",
}

DATA_ROOT_SUFFIX = "bfcl_eval/data"


def _find_repo_data_root(repo_path: Path) -> Path:
    """Locate the ``bfcl_eval/data`` directory inside a local checkout."""
    candidates = [
        repo_path / "berkeley-function-call-leaderboard" / "bfcl_eval" / "data",
        repo_path / "bfcl_eval" / "data",
        repo_path / "data",
        repo_path,
    ]
    for c in candidates:
        if (c / "BFCL_v4_memory.json").exists():
            return c
    raise FileNotFoundError(
        f"Could not locate BFCL_v4_memory.json under {repo_path}. "
        "Point --bfcl-repo-path at a gorilla checkout."
    )


def _copy_from_repo(repo_path: Path, dest_root: Path, force: bool) -> None:
    src_root = _find_repo_data_root(repo_path)
    logger.info("Copying BFCL memory files from local repo: %s", src_root)
    for rel in REQUIRED_FILES:
        src = src_root / rel
        dst = dest_root / rel
        if dst.exists() and not force:
            logger.info("  exists, skipping: %s", rel)
            continue
        if not src.exists():
            raise FileNotFoundError(f"Missing in local repo: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        logger.info("  copied: %s", rel)


def _download_from_github(
    cfg: dict, dest_root: Path, force: bool
) -> None:
    repo = cfg["data"].get("github_repo", "ShishirPatil/gorilla")
    branch = cfg["data"].get("github_branch", "main")
    subdir = cfg["data"].get("github_subdir", "berkeley-function-call-leaderboard")
    base = f"https://raw.githubusercontent.com/{repo}/{branch}/{subdir}/{DATA_ROOT_SUFFIX}"
    logger.info("Downloading BFCL memory files from %s", base)
    for rel in REQUIRED_FILES:
        dst = dest_root / rel
        if dst.exists() and not force:
            logger.info("  exists, skipping: %s", rel)
            continue
        url = f"{base}/{rel}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "bfcl-graphon-eval"})
            with urllib.request.urlopen(  # noqa: S310 (trusted host)
                req, timeout=60, context=_ssl_context()
            ) as resp:
                data = resp.read()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Failed to download {url}: HTTP {exc.code}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Failed to download {url}: {exc.reason}") from exc
        dst.write_bytes(data)
        logger.info("  downloaded: %s (%d bytes)", rel, len(data))


def ensure_data(
    cfg: dict, *, force: bool = False, bfcl_repo_path: str | None = None
) -> Path:
    """Ensure all required files exist; return the ``bfcl_eval/data`` root path."""
    data_dir = Path(cfg["data"].get("data_dir", "./data")).expanduser().resolve()
    dest_root = data_dir / DATA_ROOT_SUFFIX

    repo_path = bfcl_repo_path or cfg["data"].get("bfcl_repo_path")
    if repo_path:
        _copy_from_repo(Path(repo_path).expanduser(), dest_root, force)
    else:
        _download_from_github(cfg, dest_root, force)

    missing = [rel for rel in REQUIRED_FILES if not (dest_root / rel).exists()]
    if missing:
        raise RuntimeError(f"Data setup incomplete, still missing: {missing}")

    logger.info("All %d BFCL memory files present under %s", len(REQUIRED_FILES), dest_root)
    logger.warning(
        "Reminder: %s are the query set and answer key. NEVER ingest them into Graphon.",
        sorted(DO_NOT_INGEST),
    )
    return dest_root


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download/copy BFCL V4 Memory data files.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--bfcl-repo-path", default=None, help="Local gorilla/BFCL checkout")
    parser.add_argument("--force", action="store_true", help="Re-fetch even if files exist")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    try:
        ensure_data(cfg, force=args.force, bfcl_repo_path=args.bfcl_repo_path)
    except Exception as exc:  # noqa: BLE001 - top-level CLI guard
        logger.error("Data setup failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
