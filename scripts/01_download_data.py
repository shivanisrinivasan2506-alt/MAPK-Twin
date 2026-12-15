"""Step 1: download the ORIGINAL study files (pinned commit, .lfsconfig endpoint discovery, verified, logged).

--check-only performs real HTTPS checks (raw GitHub, the LFS API configured in .lfsconfig, the signed object host,
optionally the cBioPortal tarball host) WITHOUT downloading any large file. Never substitutes data.
"""
import sys

from _common import base_parser, layout_of

from mapk_twin import download as dl
from mapk_twin import coverage, samples

ap = base_parser(__doc__)
ap.add_argument("--ref", default="master", help="DataHub git ref; resolved to a commit SHA and pinned for ALL requests. Pass a 40-hex SHA to reuse a pin.")
ap.add_argument("--source", choices=["github", "tarball"], default="github")
ap.add_argument("--check-only", action="store_true", help="real connectivity checks only; no data download")
ap.add_argument("--no-tarball-check", action="store_true")
ap.add_argument("--require-cna", action="store_true", help="make meta_cna/data_cna/cases_cna REQUIRED (validated by step 4 --cna required)")
args = ap.parse_args()
lay = layout_of(args)

if args.check_only:
    rep = dl.check_connectivity(args.study, args.ref, check_tarball=not args.no_tarball_check)
    print(f"{'check':<22} {'status':<22} target / detail")
    for c in rep.checks:
        print(f"{c.name:<22} {c.status:<22} {c.target}  {c.detail}")
    print("\nHosts needed:")
    for h, why in rep.hosts.items():
        print(f"  {h:<60} {why}")
    print("\n" + rep.summary())
    sys.exit(0 if rep.large_files_retrievable else 2)

lay.ensure()
if args.source == "github":
    rep = dl.download_study(args.study, lay.raw, ref=args.ref, require_cna=args.require_cna)
    if rep.lfs is not None and not rep.blocked:
        matrix = lay.study_dir(args.study) / "data_gene_panel_matrix.txt"
        if matrix.exists():
            tbl = samples.read_gene_panel_matrix(matrix)
            assay = samples.mutation_assay_counts(tbl)
            meta_p = lay.study_dir(args.study) / "meta_mutations.txt"
            wes_meta = coverage.meta_says_wes(samples.read_meta(meta_p)) if meta_p.exists() else False
            if assay["wes"]:
                print(f"gene panel matrix: {len(assay['wes'])} mutation-profile entries are the whole-exome designation WXS"
                      f"{' (meta_mutations confirms whole-exome sequencing)' if wes_meta else ' (meta_mutations does NOT say whole-exome: coverage will stay undetermined)'};"
                      " not gene panels, no WXS.txt requested")
            panels = samples.panels_in_matrix(matrix)       # real panel IDs only (WXS/WES/NA excluded)
            if panels:
                print(f"gene panel matrix names panels {sorted(panels)}: fetching shared definitions")
                dl.download_gene_panels(matrix, lay.raw, rep, panels)
            else:
                print("gene panel matrix assigns no targeted panel (whole-exome style): no panel definitions needed")
    dl.write_manifest(rep, lay.raw, args.study, rep.commit)
    ok, blocked = rep.ok, rep.blocked
else:
    row = dl.download_tarball(args.study, lay.raw)
    dl.write_manifest([row], lay.raw, args.study)
    ok, blocked = row["status"] == "OK", row["status"] == "BLOCKED"
if blocked:
    print("\nNETWORK BLOCKED. Run: python scripts/01_download_data.py --check-only")
    sys.exit(2)
sys.exit(0 if ok else 1)
