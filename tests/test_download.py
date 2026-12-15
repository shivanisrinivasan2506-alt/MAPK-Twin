"""Downloader tests against a LOCAL mock of GitHub raw + a CUSTOM Git LFS server (no real network; synthetic payloads).

The mock mirrors the real topology: .lfsconfig (at the pinned ref) names a custom LFS API URL; the batch API returns
signed object URLs that require the headers it hands out; the standard GitHub LFS path does not exist.
"""
import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from mapk_twin import download as dl

BIG = b"Hugo_Symbol\tX\n" + b"KRAS\t1\n" * 5000
OID = hashlib.sha256(BIG).hexdigest()
POINTER = f"version https://git-lfs.github.com/spec/v1\noid sha256:{OID}\nsize {len(BIG)}\n".encode()
SHA = "d5f07cdbc33a25089222f91c6ec07a972da783a4"
PANEL = b"stable_id: P1\ngene_list: EGFR\tKRAS\n"


class State:
    def reset(self):
        self.paths = []
        self.batch_status = 200
        self.batch_body = None
        self.lfsconfig = "ok"            # ok | missing | no_url
        self.lfs_url = None              # override (e.g. a dead port)
        self.signed_port = None          # override signed-host port
        self.signed_status = 200
        self.bad_object = False
        self.ranges = []
        self.batch_headers = []


S = State()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", extra=None):
        self.send_response(code)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        S.paths.append(self.path)
        port = self.server.server_address[1]
        p = self.path
        if p.startswith("/rawrepo/"):
            rel = p.split("/", 3)[3]
            if rel == ".lfsconfig":
                if S.lfsconfig == "missing":
                    return self._send(404)
                if S.lfsconfig == "no_url":
                    return self._send(200, b"[lfs]\n\tfetchexclude = *\n")
                url = S.lfs_url or f"http://127.0.0.1:{port}/customlfs/"
                return self._send(200, f"[lfs]\n\turl = {url}\n\tfetchexclude = *\n\tlocksverify = false\n".encode())
            if rel.startswith("reference_data/gene_panels/"):
                return self._send(200, PANEL) if rel.endswith("P1.txt") else self._send(404)
            return self._send(404)
        if p.startswith("/raw403/"):
            return self._send(403, b"forbidden")
        if p.startswith("/raw/"):
            name = p.split("?")[0].rsplit("/", 1)[1]
            if name == "data_mutations.txt":
                return self._send(200, POINTER)
            if name == "meta_study.txt":
                return self._send(200, b"cancer_study_identifier: s\n")
            if name == "broken.txt":
                return self._send(200, b"<!DOCTYPE html><html><title>Error</title></html>")
            return self._send(404, b"not found")
        if p.startswith("/git.git/info/refs"):
            return self._send(200, b"001e# service=git-upload-pack\n0000" + f"003f{SHA} refs/heads/master\n".encode())
        if p.startswith("/signed/"):
            if self.headers.get("X-Signed") != "yes":
                return self._send(403, b"missing signed header")
            if S.signed_status != 200:
                return self._send(S.signed_status, b"")
            body = BIG[:-7] if S.bad_object else BIG
            rng = self.headers.get("Range")
            if rng:
                S.ranges.append(rng)
                a, b = rng.split("=")[1].split("-")
                start, end = int(a), (int(b) if b else len(body) - 1)
                return self._send(206, body[start:end + 1], {"Content-Range": f"bytes {start}-{end}/{len(body)}"})
            return self._send(200, body)
        self._send(404)

    def do_POST(self):
        S.paths.append("POST " + self.path)
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        S.batch_headers.append((self.headers.get("Accept"), self.headers.get("Content-Type")))
        if self.path != "/customlfs/objects/batch":
            return self._send(404, b"wrong endpoint")
        if S.batch_status != 200:
            return self._send(S.batch_status, b"batch denied")
        if S.batch_body is not None:
            return self._send(200, S.batch_body)
        o = req["objects"][0]
        port = S.signed_port or self.server.server_address[1]
        resp = {"objects": [{"oid": o["oid"], "size": o["size"], "actions": {"download": {
            "href": f"http://127.0.0.1:{port}/signed/{o['oid']}?sig=abc", "header": {"X-Signed": "yes"}}}}]}
        self._send(200, json.dumps(resp).encode())


@pytest.fixture
def srv():
    S.reset()
    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    yield {"port": port, "raw": f"http://127.0.0.1:{port}/raw/{{ref}}/public/{{study}}/{{path}}",
           "repo": f"http://127.0.0.1:{port}/rawrepo/{{ref}}/{{path}}", "git": f"http://127.0.0.1:{port}/git.git"}
    server.shutdown()


def endpoint(srv, ref=SHA):
    return dl.discover_lfs_endpoint(ref, srv["repo"], srv["git"])


# ------------------------------------------------------------------ parsing / discovery
def test_pointer_and_html_detection():
    assert dl.parse_lfs_pointer(POINTER) == (OID, len(BIG))
    assert dl.parse_lfs_pointer(b"Hugo_Symbol\tX") is None
    assert dl.looks_like_html(b"  <!DOCTYPE html><html>") and not dl.looks_like_html(b"KRAS\t1")
    with pytest.raises(dl.DownloadError):
        dl.parse_lfs_pointer(b"version https://git-lfs.github.com/spec/v1\nsize 3\n")


def test_parse_lfsconfig_real_shape_and_batch_url():
    txt = "[lfs]\n\turl = https://nsssw8k94d.execute-api.us-east-1.amazonaws.com/\n\tfetchexclude = *\n\tlocksverify = false\n"
    cfg = dl.parse_lfsconfig(txt)
    assert cfg["lfs.url"] == "https://nsssw8k94d.execute-api.us-east-1.amazonaws.com/" and cfg["lfs.locksverify"] == "false"
    assert dl.batch_url_from_lfs_url(cfg["lfs.url"]) == "https://nsssw8k94d.execute-api.us-east-1.amazonaws.com/objects/batch"
    assert dl.batch_url_from_lfs_url("https://x.y/lfs") == "https://x.y/lfs/objects/batch"


def test_custom_endpoint_discovered_from_lfsconfig_at_pinned_ref(srv):
    ep = endpoint(srv)
    assert ep.source == "LFSCONFIG" and ep.batch_url == f"http://127.0.0.1:{srv['port']}/customlfs/objects/batch"
    assert ep.host == "127.0.0.1" and ep.lfsconfig_sha256
    assert any(p.startswith(f"/rawrepo/{SHA}/.lfsconfig") for p in S.paths)   # read at the pinned commit


def test_missing_lfsconfig_falls_back_to_protocol_default_and_is_labelled(srv):
    S.lfsconfig = "missing"
    ep = dl.discover_lfs_endpoint(SHA, srv["repo"], "https://example.invalid/org/repo.git")
    assert ep.source == "FALLBACK_GIT_REMOTE_DEFAULT" and ep.batch_url == "https://example.invalid/org/repo.git/info/lfs/objects/batch"


def test_lfsconfig_without_url_is_an_error(srv):
    S.lfsconfig = "no_url"
    with pytest.raises(dl.DownloadError):
        endpoint(srv)


def test_commit_pinning_via_git_ref_advertisement_and_passthrough(srv):
    assert dl.resolve_commit("master", srv["git"]) == SHA
    assert dl.resolve_commit(SHA, "http://unused.invalid") == SHA          # already pinned


# ------------------------------------------------------------------ download through the custom endpoint
def test_lfs_download_uses_discovered_endpoint_signed_url_and_headers(srv, tmp_path):
    ep = endpoint(srv)
    row = dl.fetch_study_file("s", dl.FileSpec("data_mutations.txt"), tmp_path, SHA, ep, srv["raw"], srv["repo"])
    assert row["status"] == "OK" and row["method"] == "LFS" and row["lfs_oid"] == OID and row["lfs_batch_url"].endswith("/customlfs/objects/batch")
    assert (tmp_path / "s" / "data_mutations.txt").read_bytes() == BIG and row["sha256"] == OID and row["bytes"] == len(BIG)
    assert "POST /customlfs/objects/batch" in S.paths and not any(p.startswith("POST /batch") for p in S.paths)
    assert S.batch_headers[-1] == ("application/vnd.git-lfs+json", "application/vnd.git-lfs+json")
    assert any(p.startswith("/signed/") and "sig=abc" in p for p in S.paths)


def test_signed_url_without_required_header_would_fail(srv, tmp_path):
    with pytest.raises(dl.DownloadError):
        dl.download_file(f"http://127.0.0.1:{srv['port']}/signed/{OID}?sig=abc", tmp_path / "x", headers={})
    assert dl.download_file(f"http://127.0.0.1:{srv['port']}/signed/{OID}?sig=abc", tmp_path / "x", headers={"X-Signed": "yes"})["sha256"] == OID


@pytest.mark.parametrize("code", [403, 500])
def test_lfs_batch_http_error_is_caught_and_recorded(srv, tmp_path, code):
    S.batch_status = code
    row = dl.fetch_study_file("s", dl.FileSpec("data_mutations.txt"), tmp_path, SHA, endpoint(srv), srv["raw"], srv["repo"])
    assert row["status"] == "FAILED" and row["stage"] == "lfs_batch" and f"HTTP {code}" in row["message"]
    assert not (tmp_path / "s" / "data_mutations.txt").exists()


def test_lfs_batch_garbage_body_recorded(srv, tmp_path):
    S.batch_body = b"<html>not json</html>"
    row = dl.fetch_study_file("s", dl.FileSpec("data_mutations.txt"), tmp_path, SHA, endpoint(srv), srv["raw"], srv["repo"])
    assert row["status"] == "FAILED" and row["stage"] == "lfs_batch"
    S.batch_body = json.dumps({"objects": [{"oid": OID, "size": 1, "error": {"code": 404, "message": "gone"}}]}).encode()
    row = dl.fetch_study_file("s", dl.FileSpec("data_mutations.txt"), tmp_path, SHA, endpoint(srv), srv["raw"], srv["repo"])
    assert row["status"] == "FAILED" and row["stage"] == "lfs_batch" and "gone" in row["message"]


def test_signed_download_failure_stage_recorded(srv, tmp_path):
    S.signed_status = 404
    row = dl.fetch_study_file("s", dl.FileSpec("data_mutations.txt"), tmp_path, SHA, endpoint(srv), srv["raw"], srv["repo"])
    assert row["status"] == "FAILED" and row["stage"] == "signed_download"


def test_signed_host_unreachable_is_blocked_at_signed_stage(srv, tmp_path):
    S.signed_port = 1   # nothing listens
    row = dl.fetch_study_file("s", dl.FileSpec("data_mutations.txt"), tmp_path, SHA, endpoint(srv), srv["raw"], srv["repo"])
    assert row["status"] == "BLOCKED" and row["stage"] == "signed_download" and "CONNECTION_FAILURE" in row["message"]


def test_hash_or_size_mismatch_fails_and_leaves_no_file(srv, tmp_path):
    S.bad_object = True
    row = dl.fetch_study_file("s", dl.FileSpec("data_mutations.txt"), tmp_path, SHA, endpoint(srv), srv["raw"], srv["repo"])
    assert row["status"] == "FAILED" and "size" in row["message"] and not (tmp_path / "s" / "data_mutations.txt").exists()


def test_resume_uses_range_request(srv, tmp_path):
    (tmp_path / "x.bin.part").write_bytes(BIG[:1000])
    res = dl.download_file(f"http://127.0.0.1:{srv['port']}/signed/{OID}?sig=abc", tmp_path / "x.bin", expected_size=len(BIG),
                           expected_sha256=OID, headers={"X-Signed": "yes"})
    assert (tmp_path / "x.bin").read_bytes() == BIG and S.ranges == ["bytes=1000-"] and res["sha256"] == OID


def test_direct_html_and_404_handling(srv, tmp_path):
    ep = endpoint(srv)
    r = dl.fetch_study_file("s", dl.FileSpec("meta_study.txt"), tmp_path, SHA, ep, srv["raw"], srv["repo"])
    assert r["status"] == "OK" and r["method"] == "DIRECT"
    r = dl.fetch_study_file("s", dl.FileSpec("broken.txt"), tmp_path, SHA, ep, srv["raw"], srv["repo"])
    assert r["status"] == "FAILED" and not (tmp_path / "s" / "broken.txt").exists()
    assert dl.fetch_study_file("s", dl.FileSpec("missing.txt", required=False), tmp_path, SHA, ep, srv["raw"], srv["repo"])["status"] == "NOT_FOUND"


# ------------------------------------------------------------------ study driver, manifest, panels
def test_download_study_pins_ref_and_uses_same_commit_everywhere(srv, tmp_path):
    files = [dl.FileSpec("meta_study.txt"), dl.FileSpec("data_mutations.txt")]
    rep = dl.download_study("s", tmp_path, files, ref="master", raw_url=srv["raw"], repo_raw_url=srv["repo"], git_remote=srv["git"], log=lambda *_: None)
    assert rep.ok and rep.pinned and rep.commit == SHA and rep.ref_used == SHA and rep.lfs.source == "LFSCONFIG"
    refs = {p.split("/")[2] for p in S.paths if p.startswith(("/raw/", "/rawrepo/"))}
    assert refs == {SHA}                                                   # .lfsconfig and study files read at ONE commit
    dl.write_manifest(rep, tmp_path, "s", rep.commit)
    m = json.loads((tmp_path / "source_manifest.json").read_text())
    assert m["datahub_commit"] == SHA and m["ref_pinned"] and m["lfs_endpoint"]["batch_url"].endswith("/customlfs/objects/batch")
    assert all(f["sha256"] and f["retrieved_utc"] for f in m["files"])


def test_unpinned_ref_is_warned_and_flagged(srv, tmp_path):
    logs = []
    rep = dl.download_study("s", tmp_path, [dl.FileSpec("meta_study.txt")], ref="branch-x", raw_url=srv["raw"], repo_raw_url=srv["repo"],
                            git_remote="http://127.0.0.1:1/none.git", resolve=True, log=logs.append)
    assert not rep.pinned and any("NOT" in l.upper() or "WARNING" in l for l in logs)


def test_batch_failure_recorded_in_study_manifest(srv, tmp_path):
    S.batch_status = 500
    rep = dl.download_study("s", tmp_path, [dl.FileSpec("data_mutations.txt")], ref=SHA, raw_url=srv["raw"], repo_raw_url=srv["repo"], log=lambda *_: None)
    assert not rep.ok and rep.rows[-1]["stage"] == "lfs_batch"
    dl.write_manifest(rep, tmp_path, "s")
    assert json.loads((tmp_path / "source_manifest.json").read_text())["files"][-1]["status"] == "FAILED"


def test_blocked_network_stops_and_reports_without_substitute(tmp_path):
    logs = []
    rep = dl.download_study("s", tmp_path, [dl.FileSpec("meta_study.txt"), dl.FileSpec("data_mutations.txt")], ref=SHA, resolve=False,
                            repo_raw_url="http://blocked-host.invalid/{ref}/{path}", raw_url="http://blocked-host.invalid/{ref}/{study}/{path}", log=logs.append)
    assert rep.blocked and rep.rows[0]["status"] == "BLOCKED" and "DNS_FAILURE" in rep.rows[0]["message"]
    assert not list(tmp_path.rglob("*.txt")) and any("No substitute data" in l for l in logs)


def test_gene_panels_fetched_from_reference_data_not_study_dir(srv, tmp_path):
    rep = dl.download_study("s", tmp_path, [dl.FileSpec("meta_study.txt")], ref=SHA, raw_url=srv["raw"], repo_raw_url=srv["repo"], log=lambda *_: None)
    rows = dl.download_gene_panels(None, tmp_path, rep, {"P1"}, srv["repo"], log=lambda *_: None)
    assert rows[0]["status"] == "OK" and (tmp_path / "reference_data" / "gene_panels" / "P1.txt").read_bytes() == PANEL
    assert not (tmp_path / "s" / "gene_panels").exists()
    assert any(p == f"/rawrepo/{SHA}/reference_data/gene_panels/P1.txt" for p in S.paths)


# ------------------------------------------------------------------ file list
def test_default_files_use_verified_lowercase_cna_name_and_cna_is_optional_by_default():
    names = {f.path: f for f in dl.default_files()}
    assert "meta_cna.txt" in names and "meta_CNA.txt" not in names
    assert not names["data_cna.txt"].required and not names["case_lists/cases_cna.txt"].required and not names["meta_cna.txt"].required
    assert names["data_gene_panel_matrix.txt"].required and names["case_lists/cases_sequenced.txt"].required
    req = {f.path: f for f in dl.default_files(require_cna=True)}
    assert req["data_cna.txt"].required and req["meta_cna.txt"].required and req["case_lists/cases_cna.txt"].required


# ------------------------------------------------------------------ connectivity check
def check(srv, **kw):
    return dl.check_connectivity("s", SHA, srv["raw"], srv["repo"], srv["git"], tarball_url=f"http://127.0.0.1:{srv['port']}/tarball/{{study}}.tgz", **kw)


def test_connectivity_all_ok_makes_one_byte_probe_only(srv):
    rep = check(srv, check_tarball=False)
    st = {c.name: c.status for c in rep.checks}
    assert st["raw_github"] == st["lfsconfig"] == st["lfs_api"] == st["signed_download_host"] == "OK" and rep.large_files_retrievable
    assert S.ranges == ["bytes=0-0"]                               # never downloaded the object
    assert rep.lfs.host in rep.hosts and rep.signed_host == "127.0.0.1"


def test_connectivity_only_raw_accessible_reports_large_files_unretrievable(srv):
    S.lfs_url = "http://127.0.0.1:1/"                              # configured LFS API is not reachable
    rep = check(srv, check_tarball=False)
    st = {c.name: c.status for c in rep.checks}
    assert st["raw_github"] == "OK" and st["lfsconfig"] == "OK" and st["lfs_api"] == "CONNECTION_FAILURE"
    assert st["signed_download_host"] == "NOT_DISCOVERABLE" and not rep.large_files_retrievable
    assert "CANNOT yet be retrieved" in rep.summary() and "127.0.0.1" in rep.hosts


def test_connectivity_distinguishes_failure_kinds(srv):
    S.batch_status = 500
    assert {c.name: c.status for c in check(srv, check_tarball=False).checks}["lfs_api"] == "LFS_BATCH_FAILURE"
    S.batch_status = 200
    S.signed_port = 1
    assert {c.name: c.status for c in check(srv, check_tarball=False).checks}["signed_download_host"] == "CONNECTION_FAILURE"
    S.signed_port = None
    S.signed_status = 403
    assert {c.name: c.status for c in check(srv, check_tarball=False).checks}["signed_download_host"] == "SIGNED_HOST_FAILURE"
    rep = dl.check_connectivity("s", SHA, "http://nowhere.invalid/{ref}/{study}/{path}", "http://nowhere.invalid/{ref}/{path}", srv["git"], check_tarball=False)
    st = {c.name: c.status for c in rep.checks}
    assert st["raw_github"] == "DNS_FAILURE" and st["lfs_api"] == "NOT_DISCOVERABLE" and not rep.large_files_retrievable


def test_connectivity_http_error_vs_denied_and_tarball_route(srv):
    rep = dl.check_connectivity("s", SHA, f"http://127.0.0.1:{srv['port']}/denied/{{ref}}/{{study}}/{{path}}", srv["repo"], srv["git"], check_tarball=False)
    assert {c.name: c.status for c in rep.checks}["raw_github"] == "HTTP_ERROR"   # 404 from mock: HTTP-level failure, host reachable
    rep = check(srv, check_tarball=True)
    assert {c.name: c.status for c in rep.checks}["cbioportal_tarball"] == "HTTP_ERROR"   # mock has no tarball: 404 is HTTP_ERROR not DNS


def test_connectivity_http_permission_denial_is_distinct(srv):
    rep = dl.check_connectivity("s", SHA, f"http://127.0.0.1:{srv['port']}/raw403/{{ref}}/{{study}}/{{path}}", srv["repo"], srv["git"], check_tarball=False)
    assert {c.name: c.status for c in rep.checks}["raw_github"] == "HTTP_DENIED"


def test_wes_designation_is_never_requested_as_a_panel_but_real_panel_ids_still_are(srv, tmp_path):
    rep = dl.download_study("s", tmp_path, [dl.FileSpec("meta_study.txt")], ref=SHA, raw_url=srv["raw"], repo_raw_url=srv["repo"], log=lambda *_: None)
    S.paths.clear()
    rows = dl.download_gene_panels(None, tmp_path, rep, {"WXS", "WES", "P1"}, srv["repo"], log=lambda *_: None)
    assert len(rows) == 1 and rows[0]["status"] == "OK"                        # only P1 retrieved
    assert not any("WXS" in p or "WES" in p for p in S.paths)                    # WXS.txt / WES.txt never requested
    assert any(p.endswith("/reference_data/gene_panels/P1.txt") for p in S.paths)
    assert not (tmp_path / "reference_data" / "gene_panels" / "WXS.txt").exists()
