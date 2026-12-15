"""SYNTHETIC cBioPortal-style study for software tests ONLY. Not TCGA data; barcodes use the fake
tissue-source code 'ZZ' and participant IDs starting with 'S'. A SYNTHETIC_FIXTURE.txt marker is written
so the pipeline labels outputs 'SYNTHETIC' and QC refuses it as a real deliverable."""
from pathlib import Path

STUDY = "synthetic_test_study"
P = lambda n: f"TCGA-ZZ-S{n:03d}"  # noqa: E731

# (sample_id, in_sequenced_list)
SAMPLES = [
    (P(1) + "-01", True), (P(2) + "-01", True), (P(3) + "-01", True), (P(4) + "-01", True), (P(4) + "-06", True),
    (P(5) + "-06", True), (P(6) + "-01", False), (P(7) + "-01", True), (P(8) + "-01", True), (P(9) + "-01", True),
    (P(10) + "-01", True), (P(11) + "-01", True), (P(12) + "-01", True), (P(14) + "-11", True), (P(16) + "-01", True),
]
# gene, sample, hgvsp_short, variant_classification
MUTS = [
    ("EGFR", P(1) + "-01", "L858R", "Missense_Mutation"), ("TP53", P(1) + "-01", "R175H", "Missense_Mutation"),
    ("KRAS", P(3) + "-01", "G12D", "Silent"), ("TP53", P(3) + "-01", "R248Q", "Missense_Mutation"),
    ("KRAS", P(4) + "-01", "G12D", "Missense_Mutation"), ("KRAS", P(4) + "-06", "G12C", "Missense_Mutation"),
    ("KRAS", P(5) + "-06", "G12V", "Missense_Mutation"),
    ("BRAF", P(7) + "-01", "V600E", "Missense_Mutation"),
    ("BRAF", P(8) + "-01", "V600K", "Missense_Mutation"), ("BRAF", P(8) + "-01", "G469A", "Missense_Mutation"),
    ("NF1", P(9) + "-01", "R1306*", "Nonsense_Mutation"), ("NF1", P(9) + "-01", "K1423E", "Missense_Mutation"),
    ("EGFR", P(10) + "-01", "D770_N771insG", "In_Frame_Ins"),
    ("EGFR", P(11) + "-01", "A763_Y764insFQEA", "In_Frame_Ins"),
    ("EGFR", P(12) + "-01", "E746_A750del", "In_Frame_Del"), ("EGFR", P(12) + "-01", "T790M", "Missense_Mutation"),
    ("KRAS", P(16) + "-01", "G12C", "Missense_Mutation"),
    ("KRAS", "TCGA-ZZ-S099-01", "G12D", "Missense_Mutation"),  # barcode absent from the sample list
]


def build(dest: Path, study: str = STUDY, wes: bool = True, panels: dict | None = None, panel_defs: dict | None = None,
          cna: bool = False, panel_root: Path | None = None) -> Path:
    """wes: meta_mutations describes whole-exome sequencing. panels: {sample_id: panel_id} written to the matrix.
    panel_defs: {panel_id: [genes]} written to <panel_root>/reference_data/gene_panels/ (repo-root layout). cna: add discrete CNA files."""
    d = Path(dest) / study
    (d / "case_lists").mkdir(parents=True, exist_ok=True)
    (d / "SYNTHETIC_FIXTURE.txt").write_text("SYNTHETIC test fixture; not real data.\n")
    (d / "meta_study.txt").write_text(f"type_of_cancer: luad\ncancer_study_identifier: {study}\nname: SYNTHETIC\n")
    desc = "Mutation data from whole exome sequencing of N Lung Adenocarcinoma samples." if wes else "Mutation data."
    (d / "meta_mutations.txt").write_text(f"cancer_study_identifier: {study}\ngenetic_alteration_type: MUTATION_EXTENDED\ndatatype: MAF\n"
                                          f"stable_id: mutations\nprofile_description: {desc}\nprofile_name: Mutations\ndata_filename: data_mutations.txt\n")
    rows = ["#Patient Identifier\tSample Identifier\tSample Type", "#d\td\td", "#STRING\tSTRING\tSTRING", "#1\t1\t1",
            "PATIENT_ID\tSAMPLE_ID\tSAMPLE_TYPE"]
    for s, _ in SAMPLES:
        rows.append(f"{s[:12]}\t{s}\t{'Primary' if s.endswith('-01') else 'Other'}")
    (d / "data_clinical_sample.txt").write_text("\n".join(rows) + "\n")
    pats = sorted({s[:12] for s, _ in SAMPLES} | {P(13)})  # P013 has a patient row but no sample
    (d / "data_clinical_patient.txt").write_text("#a\n#b\n#c\n#d\nPATIENT_ID\tAGE\n" + "\n".join(f"{p}\t60" for p in pats) + "\n")
    seq = [s for s, ok in SAMPLES if ok]
    allids = [s for s, _ in SAMPLES]
    def case_list(name, ids, text):
        (d / "case_lists" / f"{name}.txt").write_text(
            f"cancer_study_identifier: {study}\nstable_id: {study}_{name}\ncase_list_name: x\n"
            f"case_list_description: {text} ({len(ids)} samples)\ncase_list_ids: " + "\t".join(ids) + "\n")
    case_list("cases_sequenced", seq, "Samples with mutation data")
    case_list("cases_all", allids, "All samples")
    mat = ["SAMPLE_ID\tmutations\tcna"] + [f"{s}\t{(panels or {}).get(s, 'NA')}\tNA" for s in allids]
    (d / "data_gene_panel_matrix.txt").write_text("\n".join(mat) + "\n")
    if panel_defs:
        pdir = Path(panel_root or dest) / "reference_data" / "gene_panels"
        pdir.mkdir(parents=True, exist_ok=True)
        for pid, genes in panel_defs.items():
            (pdir / f"{pid}.txt").write_text(f"stable_id: {pid}\ndescription: SYNTHETIC panel\ngene_list: " + "\t".join(genes) + "\n")
    if cna:
        (d / "meta_cna.txt").write_text(f"cancer_study_identifier: {study}\ngenetic_alteration_type: COPY_NUMBER_ALTERATION\ndatatype: DISCRETE\nstable_id: gistic\ndata_filename: data_cna.txt\n")
        cna_ids = [s for s in seq if not s.startswith(P(16))]            # P016 not CNA-profiled
        vals = {s: ("-2" if s.startswith(P(2)) else "0") for s in cna_ids}  # P002: NF1 deep deletion
        (d / "data_cna.txt").write_text("Hugo_Symbol\tEntrez_Gene_Id\t" + "\t".join(cna_ids) + "\nNF1\t4763\t" + "\t".join(vals[s] for s in cna_ids)
                                         + "\nTP53\t7157\t" + "\t".join("0" for _ in cna_ids) + "\n")
        case_list("cases_cna", cna_ids, "Samples with CNA data")
    hdr = ["Hugo_Symbol", "Entrez_Gene_Id", "Chromosome", "Start_Position", "End_Position", "Reference_Allele",
           "Tumor_Seq_Allele2", "Variant_Classification", "Variant_Type", "Tumor_Sample_Barcode", "HGVSc", "HGVSp_Short"]
    lines = ["#version 2.4", "\t".join(hdr)]
    for i, (g, s, p, vc) in enumerate(MUTS):
        lines.append("\t".join([g, "0", "7", str(1000 + i), str(1000 + i), "A", "T", vc, "SNP", s, "c.1A>T", "p." + p]))
    (d / "data_mutations.txt").write_text("\n".join(lines) + "\n")
    return d
