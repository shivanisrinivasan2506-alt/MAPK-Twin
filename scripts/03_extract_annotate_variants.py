"""Step 3: stream the full MAF, write the cleaned file, annotate EGFR/KRAS/BRAF/NF1 variants, export mapping + evidence tables."""
from _common import base_parser, layout_of

from mapk_twin import classify, pipeline

ap = base_parser(__doc__)
ap.add_argument("--v600-non-e-as-v600e", action="store_true", help="policy: map V600K/M/R... to BRAF_V600E (off by default)")
ap.add_argument("--ex20-fqea-like-as-egfr-act", action="store_true")
ap.add_argument("--no-splice-as-nf1-loss", action="store_true")
ap.add_argument("--no-clean-file", action="store_true", help="skip writing the full cleaned MAF")
args = ap.parse_args()
pol = classify.Policy(args.v600_non_e_as_v600e, args.ex20_fqea_like_as_egfr_act, not args.no_splice_as_nf1_loss)
a = pipeline.run_variants(layout_of(args), args.study, pol, write_clean=not args.no_clean_file)
print(f"{len(a)} target-gene MAF rows annotated; {int(a['qualifying_mutation'].sum())} qualifying")
