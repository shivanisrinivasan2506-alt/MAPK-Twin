"""Step 2: complete sample master + eligible-sample selection (excluded samples keep a reason)."""
from _common import base_parser, layout_of

from mapk_twin import pipeline

ap = base_parser(__doc__)
ap.add_argument("--allowed-types", default="01,05", help="eligible TCGA sample-type codes, priority order")
ap.add_argument("--type-first", action="store_true", help="legacy ranking: sample type before mutation-profile availability")
args = ap.parse_args()
m = pipeline.run_sample_master(layout_of(args), args.study, tuple(args.allowed_types.split(",")), profiled_first=not args.type_first)
print(f"{len(m)} samples; {int(m['selected'].sum())} selected; {int((~m['selected']).sum())} excluded")
