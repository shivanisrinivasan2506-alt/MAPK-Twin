"""Retrieve the ORIGINAL cBioPortal DataHub study files (Git LFS aware, verifiable, resumable).

Flow per file
-------------
1. Probe ``raw.githubusercontent.com/.../<file>`` (first 256 bytes only).
2. If the body is a Git LFS pointer, POST the LFS batch API for the real object URL and download it
   (resumable, size + SHA-256 checked against the pointer's oid/size).
   Otherwise download the file directly (resumable; size checked when the server reports it).
3. Reject HTML error pages and leftover LFS pointers; log everything to a manifest.
4. If the network is blocked, STOP with ``NetworkBlocked`` -- there is no fallback to substitute data.

Everything is configurable (base URLs, ref, study) so it can be tested against a local mock server.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import socket
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from . import samples

STUDY_ID = "luad_tcga_pan_can_atlas_2018"
RAW_URL = "https://raw.githubusercontent.com/cBioPortal/datahub/{ref}/public/{study}/{path}"
REPO_RAW_URL = "https://raw.githubusercontent.com/cBioPortal/datahub/{ref}/{path}"   # repo-root files (.lfsconfig, reference_data/)
GIT_REMOTE_URL = "https://github.com/cBioPortal/datahub.git"
API_COMMIT_URL = "https://api.github.com/repos/cBioPortal/datahub/commits/{ref}"
TARBALL_URL = "https://datahub.assets.cbioportal.org/{study}.tar.gz"
USER_AGENT = "mapk-twin-downloader/0.2.1"
LFS_MAGIC = b"version https://git-lfs.github.com/spec/v1"
LFSCONFIG_PATH = ".lfsconfig"
GENE_PANEL_DIR = "reference_data/gene_panels"

# Hosts are DISCOVERED at run time, not assumed. Static knowledge:
#   raw.githubusercontent.com : study files + .lfsconfig + pointer files
#   github.com                : git smart-HTTP ref discovery (commit pinning, no API rate limit)
#   <lfs.url host from .lfsconfig> : LFS batch API (observed on the inspected commit: an AWS API Gateway host)
#   <host of the signed 'href' returned by the batch API> : object download (only known after a batch call)
#   datahub.assets.cbioportal.org : optional cBioPortal tarball route
STATIC_HOSTS = ["raw.githubusercontent.com", "github.com", "datahub.assets.cbioportal.org"]


class DownloadError(RuntimeError):
    pass


class NetworkBlocked(DownloadError):
    """The host cannot be reached. ``kind``: DNS_FAILURE / CONNECTION_FAILURE / HTTP_DENIED."""

    def __init__(self, msg, kind="CONNECTION_FAILURE"):
        super().__init__(msg)
        self.kind = kind


class LfsBatchError(DownloadError):
    """The Git LFS batch API answered with an error (or an unusable body)."""


class SignedDownloadError(DownloadError):
    """The (signed) object URL returned by the LFS batch API could not be downloaded."""


@dataclass(frozen=True)
class FileSpec:
    path: str
    required: bool = True
    purpose: str = ""
    repo_root: bool = False   # path is relative to the repository root, not to public/<study>/


def default_files(require_cna: bool = False) -> list[FileSpec]:
    """Files fetched for the study. CNA files are optional unless ``require_cna`` (then required + validated downstream)."""
    return [
        FileSpec("meta_study.txt", True, "study identity / provenance"),
        FileSpec("meta_mutations.txt", True, "mutation profile metadata (assay description)"),
        FileSpec("meta_clinical_sample.txt", False, "clinical sample metadata"),
        FileSpec("meta_clinical_patient.txt", False, "clinical patient metadata"),
        FileSpec("meta_gene_panel_matrix.txt", False, "gene panel matrix metadata"),
        FileSpec("data_clinical_sample.txt", True, "complete sample list + sample metadata"),
        FileSpec("data_clinical_patient.txt", True, "patient-level clinical data"),
        FileSpec("data_mutations.txt", True, "study-level somatic mutation MAF"),
        FileSpec("data_gene_panel_matrix.txt", True, "per-sample gene panel assignment (decides gene-level coverage)"),
        FileSpec("case_lists/cases_all.txt", True, "all samples (declared count)"),
        FileSpec("case_lists/cases_sequenced.txt", True, "samples with mutation profiling (mutation coverage)"),
        FileSpec("meta_cna.txt", require_cna, "CNA profile metadata (must say DISCRETE)"),
        FileSpec("data_cna.txt", require_cna, "discrete GISTIC copy-number matrix (NF1 deletion evidence only)"),
        FileSpec("case_lists/cases_cna.txt", require_cna, "samples with CNA profiling (CNA coverage, separate from mutations)"),
    ]


DEFAULT_FILES = default_files()


# --------------------------------------------------------------------------- detection helpers
def parse_lfs_pointer(data: bytes):
    """Return (oid, size) if ``data`` is a Git LFS pointer file, else None."""
    if not data.startswith(LFS_MAGIC):
        return None
    oid = size = None
    for line in data.decode("utf-8", "replace").splitlines():
        if line.startswith("oid sha256:"):
            oid = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split()[1])
    if not oid or size is None:
        raise DownloadError("malformed LFS pointer")
    return oid, size


def looks_like_html(head: bytes) -> bool:
    h = head[:1024].lstrip().lower()
    return h.startswith((b"<!doctype html", b"<html")) or b"<title>" in h[:512]


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- HTTP
def _open(url, headers=None, method="GET", data=None, timeout=60, retries=3):
    hdrs = {"User-Agent": USER_AGENT, **(headers or {})}
    host = urlparse(url).hostname
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=hdrs, method=method, data=data)
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.headers.get("x-deny-reason"):
                raise NetworkBlocked(f"{host} denied by network policy ({e.headers.get('x-deny-reason')})", "HTTP_DENIED") from e
            if e.code >= 500 and attempt < retries - 1:
                last = e
                time.sleep(1.5 ** attempt)
                continue
            raise
        except urllib.error.URLError as e:
            reason = e.reason
            if isinstance(reason, socket.gaierror) or "Name or service" in str(reason) or "resolve" in str(reason).lower():
                raise NetworkBlocked(f"DNS failure for {host}: {reason}", "DNS_FAILURE") from e
            if isinstance(reason, ConnectionRefusedError):
                raise NetworkBlocked(f"connection refused by {host}: {reason}", "CONNECTION_FAILURE") from e
            last = e
            time.sleep(1.5 ** attempt)
        except (socket.timeout, TimeoutError, ConnectionError) as e:
            last = e
            time.sleep(1.5 ** attempt)
    raise NetworkBlocked(f"{host}: connection failed after {retries} attempts ({last})", "CONNECTION_FAILURE")


def download_file(url, dest, expected_size=None, expected_sha256=None, headers=None, resume=True,
                  chunk: int = 1 << 20) -> dict:
    """Stream ``url`` to ``dest`` (via dest.part), resuming with HTTP Range, then verify size and SHA-256."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if (resume and part.exists()) else 0
    hdrs = dict(headers or {})
    if have:
        hdrs["Range"] = f"bytes={have}-"
    try:
        resp = _open(url, hdrs, timeout=120)
    except urllib.error.HTTPError as e:
        if e.code == 416 and expected_size is not None and have == expected_size:
            resp = None  # already fully downloaded
        else:
            raise DownloadError(f"{url.split('?')[0]}: HTTP {e.code}") from e
    if resp is not None:
        with resp:
            status = getattr(resp, "status", 200)
            mode = "ab" if (have and status == 206) else "wb"
            first = resp.read(chunk)
            if mode == "wb" and (parse_lfs_pointer(first[:300]) or looks_like_html(first)):
                raise DownloadError(f"{url.split('?')[0]}: response is an LFS pointer or HTML page, not data")
            with open(part, mode) as fh:
                while first:
                    fh.write(first)
                    first = resp.read(chunk)
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        part.unlink()
        raise DownloadError(f"{dest.name}: size {size} != expected {expected_size}")
    digest = sha256_file(part)
    if expected_sha256 and digest != expected_sha256:
        part.unlink()
        raise DownloadError(f"{dest.name}: sha256 mismatch (got {digest}, expected {expected_sha256})")
    part.replace(dest)
    return {"bytes": size, "sha256": digest}


# --------------------------------------------------------------------------- Git LFS endpoint discovery
def parse_lfsconfig(text: str) -> dict[str, str]:
    """Minimal git-config parser for .lfsconfig ([lfs] section, tab-indented 'key = value')."""
    out, section = {}, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        m = re.fullmatch(r"\[(\w+)(?:\s+\"[^\"]*\")?\]", line)
        if m:
            section = m.group(1).lower()
            continue
        if "=" in line and section:
            k, v = line.split("=", 1)
            out[f"{section}.{k.strip().lower()}"] = v.strip()
    return out


def batch_url_from_lfs_url(lfs_url: str) -> str:
    """Git LFS protocol: batch API = <lfs.url>/objects/batch (an explicit lfs.url is used as given;
    '/info/lfs' is only appended when the endpoint is derived from a git remote URL)."""
    return lfs_url.rstrip("/") + "/objects/batch"


@dataclass(frozen=True)
class LfsEndpoint:
    batch_url: str
    source: str            # LFSCONFIG | FALLBACK_GIT_REMOTE_DEFAULT
    configured_url: str
    ref: str
    lfsconfig_sha256: str = ""

    @property
    def host(self) -> str:
        return urlparse(self.batch_url).hostname or ""


def discover_lfs_endpoint(ref: str, repo_raw_url: str = REPO_RAW_URL, git_remote: str = GIT_REMOTE_URL,
                          retries: int = 3) -> LfsEndpoint:
    """Read .lfsconfig AT THE PINNED REF and derive the batch endpoint from its ``lfs.url``.

    Only if the repository has no .lfsconfig (HTTP 404) does it fall back to the protocol default for a git
    remote (<remote>/info/lfs); that case is labelled FALLBACK_GIT_REMOTE_DEFAULT and logged in the manifest.
    A blocked network raises NetworkBlocked (no guessing)."""
    url = repo_raw_url.format(ref=ref, path=LFSCONFIG_PATH)
    try:
        with _open(url, retries=retries) as r:
            body = r.read(65536)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            conf = git_remote.rstrip("/") + "/info/lfs"
            return LfsEndpoint(batch_url_from_lfs_url(conf), "FALLBACK_GIT_REMOTE_DEFAULT", conf, ref)
        raise DownloadError(f"{url}: HTTP {e.code}") from e
    cfg = parse_lfsconfig(body.decode("utf-8", "replace"))
    if "lfs.url" not in cfg:
        raise DownloadError(f".lfsconfig at {ref} has no lfs.url")
    return LfsEndpoint(batch_url_from_lfs_url(cfg["lfs.url"]), "LFSCONFIG", cfg["lfs.url"], ref,
                       hashlib.sha256(body).hexdigest())


def lfs_object_request(oid: str, size: int, batch_url: str):
    """Ask the LFS batch API for the object's download action -> (href, headers). Any HTTP/format error
    is raised as LfsBatchError (recorded in the manifest, never an uncaught HTTPError)."""
    body = json.dumps({"operation": "download", "transfers": ["basic"], "objects": [{"oid": oid, "size": size}]}).encode()
    try:
        with _open(batch_url, {"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"},
                   method="POST", data=body) as r:
            payload = json.load(r)
    except urllib.error.HTTPError as e:
        snippet = e.read(200).decode("utf-8", "replace") if hasattr(e, "read") else ""
        raise LfsBatchError(f"LFS batch API {urlparse(batch_url).hostname} returned HTTP {e.code}: {snippet.strip()}") from e
    except ValueError as e:
        raise LfsBatchError(f"LFS batch API returned a non-JSON body ({e})") from e
    objs = payload.get("objects") or []
    if not objs:
        raise LfsBatchError("LFS batch API returned no objects")
    obj = objs[0]
    if "error" in obj:
        raise LfsBatchError(f"LFS batch error for {oid}: {obj['error']}")
    act = obj.get("actions", {}).get("download")
    if not act or not act.get("href"):
        raise LfsBatchError(f"LFS batch returned no download action for {oid}")
    return act["href"], act.get("header", {}) or {}


# --------------------------------------------------------------------------- commit pinning
def resolve_commit(ref: str = "master", git_remote: str = GIT_REMOTE_URL, api_url: str = API_COMMIT_URL):
    """Pin a ref to a commit SHA. 40-hex refs are already pinned. Otherwise ask git's smart-HTTP ref
    advertisement (no API rate limit), then the GitHub API. Returns None if neither works."""
    if re.fullmatch(r"[0-9a-f]{40}", ref):
        return ref
    try:
        with _open(git_remote.rstrip("/") + "/info/refs?service=git-upload-pack", retries=1, timeout=30) as r:
            data = r.read()
        for pat in (rb"([0-9a-f]{40}) refs/heads/" + re.escape(ref.encode()) + rb"\b",
                    rb"([0-9a-f]{40}) refs/tags/" + re.escape(ref.encode()) + rb"\b"):
            m = re.search(pat, data)
            if m:
                return m.group(1).decode()
        if ref in ("HEAD", "master", "main"):
            m = re.search(rb"([0-9a-f]{40}) HEAD", data)
            if m:
                return m.group(1).decode()
    except (DownloadError, urllib.error.HTTPError, OSError, ValueError):
        pass
    import os
    hdr = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        hdr["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    try:
        with _open(api_url.format(ref=ref), hdr, retries=1, timeout=20) as r:
            return json.load(r).get("sha")
    except (DownloadError, urllib.error.HTTPError, OSError, ValueError):
        return None


# --------------------------------------------------------------------------- per-file retrieval
def fetch_study_file(study: str, spec: FileSpec, dest_root, ref: str, lfs: LfsEndpoint, raw_url: str = RAW_URL,
                     repo_raw_url: str = REPO_RAW_URL) -> dict:
    """Retrieve one file; always returns a manifest row.
    status: OK / NOT_FOUND / FAILED / BLOCKED.  stage (on failure): raw / lfs_batch / signed_download."""
    if spec.repo_root:
        url = repo_raw_url.format(ref=ref, path=spec.path)
        dest = Path(dest_root) / spec.path
    else:
        url = raw_url.format(ref=ref, study=study, path=spec.path)
        dest = Path(dest_root) / study / spec.path
    row = {"file": spec.path, "required": spec.required, "source_url": url, "method": "", "lfs_oid": "",
           "lfs_batch_url": "", "bytes": 0, "sha256": "", "retrieved_utc": utc_now(), "ref": ref,
           "status": "", "stage": "", "message": ""}
    stage = "raw"
    try:
        try:
            with _open(url, {"Range": "bytes=0-255"}) as r:
                probe = r.read(256)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                row.update(status="NOT_FOUND", message="HTTP 404 (file absent at this ref)")
                return row
            raise DownloadError(f"{url}: HTTP {e.code}") from e
        ptr = parse_lfs_pointer(probe)
        if ptr:
            oid, size = ptr
            stage = "lfs_batch"
            href, hdr = lfs_object_request(oid, size, lfs.batch_url)
            stage = "signed_download"
            res = download_file(href, dest, expected_size=size, expected_sha256=oid, headers=hdr)
            row.update(method="LFS", lfs_oid=oid, lfs_batch_url=lfs.batch_url, **res, status="OK",
                       message="size and sha256 verified against LFS pointer")
        else:
            if looks_like_html(probe):
                raise DownloadError(f"{url}: HTML page returned instead of data")
            res = download_file(url, dest)
            row.update(method="DIRECT", **res, status="OK", message="not an LFS pointer; no remote hash available")
        stage = "raw"
        with open(dest, "rb") as fh:
            head = fh.read(300)
        if parse_lfs_pointer(head) or looks_like_html(head):
            dest.unlink()
            raise DownloadError(f"{spec.path}: downloaded content is a pointer/HTML")
    except NetworkBlocked as e:
        row.update(status="BLOCKED", stage=stage, message=f"{e.kind}: {e}")
    except DownloadError as e:
        row.update(status="FAILED", stage=stage, message=str(e))
    return row


@dataclass
class DownloadReport:
    rows: list[dict] = field(default_factory=list)
    commit: str | None = None
    ref_used: str = ""
    pinned: bool = False
    lfs: LfsEndpoint | None = None

    @property
    def ok(self) -> bool:
        return all(r["status"] == "OK" for r in self.rows if r["required"])

    @property
    def blocked(self) -> bool:
        return any(r["status"] == "BLOCKED" for r in self.rows)


def download_study(study: str, dest_root, files=None, ref: str = "master", raw_url: str = RAW_URL,
                   repo_raw_url: str = REPO_RAW_URL, git_remote: str = GIT_REMOTE_URL, resolve: bool = True,
                   stop_on_block: bool = True, require_cna: bool = False, log=print) -> DownloadReport:
    """Pin the ref, discover the LFS endpoint FROM THAT COMMIT's .lfsconfig, then fetch every file."""
    files = files if files is not None else default_files(require_cna)
    rep = DownloadReport()
    commit = resolve_commit(ref, git_remote) if resolve else None
    rep.commit = commit
    rep.pinned = bool(commit) or bool(re.fullmatch(r"[0-9a-f]{40}", ref))
    rep.ref_used = commit or ref
    if not rep.pinned:
        log(f"WARNING: could not pin '{ref}' to a commit SHA; using the moving ref (not reproducible).")
    try:
        rep.lfs = discover_lfs_endpoint(rep.ref_used, repo_raw_url, git_remote)
    except NetworkBlocked as e:
        rep.rows.append({"file": LFSCONFIG_PATH, "required": True, "source_url": repo_raw_url.format(ref=rep.ref_used, path=LFSCONFIG_PATH),
                         "method": "", "lfs_oid": "", "lfs_batch_url": "", "bytes": 0, "sha256": "", "retrieved_utc": utc_now(),
                         "ref": rep.ref_used, "status": "BLOCKED", "stage": "raw", "message": f"{e.kind}: {e}"})
        log(f"[BLOCKED  ] {LFSCONFIG_PATH}  {e}\nSTOP: cannot discover the LFS endpoint. No substitute data will be used.")
        return rep
    except DownloadError as e:
        rep.rows.append({"file": LFSCONFIG_PATH, "required": True, "source_url": "", "method": "", "lfs_oid": "", "lfs_batch_url": "",
                         "bytes": 0, "sha256": "", "retrieved_utc": utc_now(), "ref": rep.ref_used, "status": "FAILED",
                         "stage": "raw", "message": str(e)})
        log(f"[FAILED   ] {LFSCONFIG_PATH}  {e}")
        return rep
    log(f"ref {ref} -> {rep.ref_used} ({'pinned' if rep.pinned else 'NOT pinned'}); LFS endpoint {rep.lfs.batch_url} "
        f"[{rep.lfs.source}], host {rep.lfs.host}")
    for spec in files:
        row = fetch_study_file(study, spec, dest_root, rep.ref_used, rep.lfs, raw_url, repo_raw_url)
        rep.rows.append(row)
        log(f"[{row['status']:<9}] {spec.path}  {row['bytes']:>12,d} B  {row['stage'] + ': ' if row['stage'] else ''}{row['message']}")
        if row["status"] == "BLOCKED" and stop_on_block:
            log("STOP: network access is blocked. No substitute data will be used. Allow-list the hosts shown by --check-only and rerun.")
            break
    return rep


def download_gene_panels(matrix_path, dest_root, rep: DownloadReport, panel_ids, repo_raw_url: str = REPO_RAW_URL,
                         log=print) -> list[dict]:
    """Fetch shared panel definitions from <repo>/reference_data/gene_panels/ (NOT from the study directory)."""
    rows = []
    for pid in sorted(panel_ids):
        if samples.is_wes_designation(pid):       # whole-exome designation, not a panel: there is no definition file to fetch
            log(f"[SKIPPED  ] {pid}: whole-exome designation, not a gene panel (no definition downloaded)")
            continue
        spec = FileSpec(f"{GENE_PANEL_DIR}/{pid}.txt", True, "gene panel definition", repo_root=True)
        row = fetch_study_file("", spec, dest_root, rep.ref_used, rep.lfs, repo_raw_url=repo_raw_url)
        rows.append(row)
        rep.rows.append(row)
        log(f"[{row['status']:<9}] {spec.path}  {row['message']}")
    return rows


# --------------------------------------------------------------------------- connectivity check
@dataclass
class Check:
    name: str
    target: str
    status: str     # OK | DNS_FAILURE | CONNECTION_FAILURE | HTTP_DENIED | HTTP_ERROR | LFS_BATCH_FAILURE | SIGNED_HOST_FAILURE | SKIPPED | NOT_DISCOVERABLE
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "OK"


@dataclass
class ConnectivityReport:
    checks: list[Check] = field(default_factory=list)
    ref_used: str = ""
    pinned: bool = False
    lfs: LfsEndpoint | None = None
    signed_host: str = ""

    def get(self, name: str) -> Check | None:
        return next((c for c in self.checks if c.name == name), None)

    @property
    def large_files_retrievable(self) -> bool:
        need = ["raw_github", "lfs_api", "signed_download_host"]
        return all((self.get(n) is not None and self.get(n).ok) for n in need)

    @property
    def hosts(self) -> dict[str, str]:
        h = {"raw.githubusercontent.com": "study files, .lfsconfig, LFS pointers"}
        if self.lfs:
            h[self.lfs.host] = f"configured LFS batch API ({self.lfs.source})"
        if self.signed_host:
            h[self.signed_host] = "signed object download host (from batch response)"
        h["datahub.assets.cbioportal.org"] = "optional tarball route"
        h["github.com"] = "commit pinning (git ref discovery)"
        return h

    def summary(self) -> str:
        raw = self.get("raw_github")
        if self.large_files_retrievable:
            return "Large study files CAN be retrieved (raw, LFS API and signed host all reachable)."
        if raw is not None and raw.ok:
            return ("Raw GitHub is reachable but the LFS API and/or signed-object host is not: small files "
                    "(meta_*, case lists) can be read, but the large study files (data_mutations.txt, data_clinical_*, "
                    "data_cna.txt, data_gene_panel_matrix.txt) CANNOT yet be retrieved.")
        return "Raw GitHub is not reachable: no study files can be retrieved."


def _probe(url, headers=None, method="GET", data=None, read=4096, timeout=15):
    """-> (status_kind, http_code, body, detail). status_kind in OK/DNS_FAILURE/CONNECTION_FAILURE/HTTP_DENIED/HTTP_ERROR."""
    try:
        with _open(url, headers, method, data, timeout=timeout, retries=1) as r:
            return "OK", getattr(r, "status", 200), r.read(read), ""
    except NetworkBlocked as e:
        return e.kind, 0, b"", str(e)
    except urllib.error.HTTPError as e:
        kind = "HTTP_DENIED" if e.code in (401, 403) else "HTTP_ERROR"
        return kind, e.code, b"", f"HTTP {e.code}"
    except DownloadError as e:
        return "CONNECTION_FAILURE", 0, b"", str(e)


def check_connectivity(study: str = STUDY_ID, ref: str = "master", raw_url: str = RAW_URL, repo_raw_url: str = REPO_RAW_URL,
                       git_remote: str = GIT_REMOTE_URL, tarball_url: str = TARBALL_URL, resolve: bool = True,
                       check_tarball: bool = True) -> ConnectivityReport:
    """Real HTTPS checks (not DNS only). Never downloads a large file: the signed-host probe asks for 1 byte."""
    rep = ConnectivityReport()
    commit = resolve_commit(ref, git_remote) if resolve else None
    rep.pinned = bool(commit) or bool(re.fullmatch(r"[0-9a-f]{40}", ref))
    rep.ref_used = commit or ref
    rep.checks.append(Check("git_ref_pinning", git_remote, "OK" if rep.pinned else "CONNECTION_FAILURE",
                            f"{ref} -> {rep.ref_used}" if rep.pinned else "could not pin ref to a commit (moving ref will be used)"))
    # 1. raw github
    k, code, _, d = _probe(raw_url.format(ref=rep.ref_used, study=study, path="meta_study.txt"), {"Range": "bytes=0-255"})
    rep.checks.append(Check("raw_github", "raw.githubusercontent.com", k, d or f"HTTP {code}"))
    if k != "OK":
        for n in ("lfsconfig", "lfs_api", "signed_download_host"):
            rep.checks.append(Check(n, "", "NOT_DISCOVERABLE", "needs raw GitHub"))
    else:
        # 2. .lfsconfig -> endpoint
        try:
            rep.lfs = discover_lfs_endpoint(rep.ref_used, repo_raw_url, git_remote, retries=1)
            rep.checks.append(Check("lfsconfig", f"{LFSCONFIG_PATH}@{rep.ref_used[:10]}", "OK",
                                    f"lfs.url={rep.lfs.configured_url} -> {rep.lfs.batch_url} [{rep.lfs.source}]"))
        except NetworkBlocked as e:
            rep.checks.append(Check("lfsconfig", LFSCONFIG_PATH, e.kind, str(e)))
        except DownloadError as e:
            rep.checks.append(Check("lfsconfig", LFSCONFIG_PATH, "HTTP_ERROR", str(e)))
        # 3. batch API, using the real pointer of the big mutation file (no object download)
        if rep.lfs is None:
            rep.checks.append(Check("lfs_api", "", "NOT_DISCOVERABLE", "no LFS endpoint"))
            rep.checks.append(Check("signed_download_host", "", "NOT_DISCOVERABLE", "no LFS endpoint"))
        else:
            k, code, body, d = _probe(raw_url.format(ref=rep.ref_used, study=study, path="data_mutations.txt"), {"Range": "bytes=0-255"}, read=256)
            ptr = parse_lfs_pointer(body) if k == "OK" else None
            if k != "OK":
                rep.checks.append(Check("lfs_api", rep.lfs.host, "HTTP_ERROR", f"could not read the mutation-file pointer: {d}"))
                rep.checks.append(Check("signed_download_host", "", "NOT_DISCOVERABLE", "no pointer"))
            elif ptr is None:
                rep.checks.append(Check("lfs_api", rep.lfs.host, "SKIPPED", "data_mutations.txt is not an LFS pointer at this ref"))
                rep.checks.append(Check("signed_download_host", "", "SKIPPED", "not LFS"))
            else:
                oid, size = ptr
                try:
                    href, hdr = lfs_object_request(oid, size, rep.lfs.batch_url)
                    rep.checks.append(Check("lfs_api", rep.lfs.host, "OK", f"batch API returned a download action (object {oid[:12]}..., {size:,} B)"))
                    rep.signed_host = urlparse(href).hostname or ""
                    k2, code2, _, d2 = _probe(href, {**hdr, "Range": "bytes=0-0"}, read=1)
                    if k2 == "OK":
                        rep.checks.append(Check("signed_download_host", rep.signed_host, "OK", f"HTTP {code2} for a 1-byte range"))
                    else:
                        status = k2 if k2 in ("DNS_FAILURE", "CONNECTION_FAILURE") else "SIGNED_HOST_FAILURE"
                        rep.checks.append(Check("signed_download_host", rep.signed_host, status, d2))
                except NetworkBlocked as e:
                    rep.checks.append(Check("lfs_api", rep.lfs.host, e.kind, str(e)))
                    rep.checks.append(Check("signed_download_host", "", "NOT_DISCOVERABLE", "batch API unreachable"))
                except LfsBatchError as e:
                    rep.checks.append(Check("lfs_api", rep.lfs.host, "LFS_BATCH_FAILURE", str(e)))
                    rep.checks.append(Check("signed_download_host", "", "NOT_DISCOVERABLE", "batch API failed"))
    if check_tarball:
        k, code, _, d = _probe(tarball_url.format(study=study), {"Range": "bytes=0-0"}, read=1)
        rep.checks.append(Check("cbioportal_tarball", "datahub.assets.cbioportal.org", k, d or f"HTTP {code} for a 1-byte range"))
    return rep


def download_tarball(study: str, dest_root, url: str = TARBALL_URL, keep=None, log=print) -> dict:
    """Alternative official route: cBioPortal's per-study tarball. Only whitelisted members are extracted
    (no path traversal). The tarball's own sha256 is recorded (no remote checksum is published)."""
    url = url.format(study=study)
    tar_path = Path(dest_root) / f"{study}.tar.gz"
    row = {"file": tar_path.name, "required": True, "source_url": url, "method": "TARBALL", "lfs_oid": "",
           "bytes": 0, "sha256": "", "retrieved_utc": utc_now(), "ref": "", "status": "", "message": ""}
    try:
        row.update(download_file(url, tar_path))
        wanted = {s.path for s in default_files(True)} if keep is None else set(keep)
        out = Path(dest_root) / study
        with tarfile.open(tar_path) as tf:
            for m in tf.getmembers():
                rel = m.name.split("/", 1)[1] if "/" in m.name else m.name
                if m.isfile() and rel in wanted and ".." not in rel.split("/"):
                    (out / rel).parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(m) as src, open(out / rel, "wb") as dst:
                        dst.write(src.read())
        row.update(status="OK", message="extracted whitelisted members")
    except NetworkBlocked as e:
        row.update(status="BLOCKED", message=str(e))
    except DownloadError as e:
        row.update(status="FAILED", message=str(e))
    log(f"[{row['status']}] tarball {url} {row['message']}")
    return row


def write_manifest(rep_or_rows, out_dir, study: str, commit: str | None = None) -> Path:
    rows = rep_or_rows.rows if isinstance(rep_or_rows, DownloadReport) else rep_or_rows
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / "source_manifest.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    meta = {"study_id": study, "datahub_commit": commit, "written_utc": utc_now(), "files": rows}
    if isinstance(rep_or_rows, DownloadReport):
        meta.update(ref_used=rep_or_rows.ref_used, ref_pinned=rep_or_rows.pinned,
                    lfs_endpoint=(None if rep_or_rows.lfs is None else {
                        "batch_url": rep_or_rows.lfs.batch_url, "configured_lfs_url": rep_or_rows.lfs.configured_url,
                        "source": rep_or_rows.lfs.source, "lfsconfig_sha256": rep_or_rows.lfs.lfsconfig_sha256}))
    (out / "source_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out / "source_manifest.csv"
