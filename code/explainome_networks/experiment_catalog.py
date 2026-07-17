from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ExperimentKind(str, Enum):
    COHORT = "cohort"
    ABLATION = "ablation"
    ORGANOTROPISM = "organotropism"
    SCALING = "scaling"
    ENSEMBLE = "ensemble"
    INVENTORY = "inventory"
    DEMOGRAPHIC = "demographic"
    PREPROCESSING = "preprocessing"
    HYPERPARAMETER = "hyperparameter"
    COMPUTE = "compute"
    SUBGROUP = "subgroup"
    MECHANISM = "mechanism"
    MCID = "mcid"
    ARCHITECTURE = "architecture"
    TRANSFER = "transfer"
    PRIOR = "prior"
    ATTRIBUTION = "attribution"
    PLATFORM = "platform"
    SEEDS = "seeds"
    MISSING = "missing"
    ADVERSARIAL = "adversarial"
    FAILURE = "failure"


@dataclass(frozen=True)
class ExperimentDefinition:
    identifier: str
    paper_item: str
    kind: ExperimentKind
    cohorts: tuple[str, ...]
    methods: tuple[str, ...]
    metrics: tuple[str, ...]
    seeds: tuple[int, ...]
    correction_family: int
    exploratory: bool = False


SEEDS = tuple(range(10))
PRIMARY_METHODS = (
    "tnm",
    "egfr_kras_pdl1",
    "astute",
    "xgboost",
    "pnet",
    "geneformer_mlp",
    "scgpt_mlp",
    "scfoundation_mlp",
    "cellfm_mlp",
    "porpoise",
    "mcat",
    "mice",
    "compass",
    "explainome",
)


EXPERIMENTS = {
    "table_1": ExperimentDefinition(
        "table_1",
        "Table 1",
        ExperimentKind.COHORT,
        ("tcga_luad", "cptac_luad_lusc", "msk_impact_nsclc", "met500_lung"),
        PRIMARY_METHODS,
        ("c_index", "auroc", "cohen_kappa"),
        SEEDS,
        13,
    ),
    "table_2": ExperimentDefinition(
        "table_2",
        "Table 2",
        ExperimentKind.ABLATION,
        ("tcga_luad_keap1",),
        (
            "explainome",
            "no_cross_edges",
            "no_pathway_mask",
            "no_cib",
            "no_pathway_preservation",
            "concat_independent",
            "splicing_only",
            "metabolism_only",
            "random_edges",
        ),
        ("pathway_recall", "feature_spearman", "interaction_ratio", "c_index"),
        SEEDS,
        8,
    ),
    "s1": ExperimentDefinition(
        "s1",
        "Table S1",
        ExperimentKind.ORGANOTROPISM,
        ("met500_lung", "metmap_lung"),
        PRIMARY_METHODS[3:],
        ("auroc_brain", "auroc_bone", "auroc_liver", "auroc_lung", "auroc_adrenal"),
        SEEDS,
        5,
        True,
    ),
    "s2": ExperimentDefinition(
        "s2",
        "Table S2",
        ExperimentKind.SCALING,
        ("tcga_pancancer",),
        ("pnet", "cellfm_mlp", "explainome"),
        ("pathway_recall", "c_index"),
        SEEDS,
        2,
    ),
    "s3": ExperimentDefinition(
        "s3",
        "Table S3",
        ExperimentKind.ENSEMBLE,
        ("tcga_luad",),
        ("single", "mean", "median", "trimmed_mean", "rank_mean"),
        ("c_index", "pathway_recall", "coverage", "set_size", "ece"),
        SEEDS,
        5,
    ),
    "s4": ExperimentDefinition(
        "s4",
        "Table S4",
        ExperimentKind.INVENTORY,
        (
            "tcga_pancancer",
            "cptac_luad_lusc",
            "msk_impact_nsclc",
            "met500",
            "metmap",
            "tcga_spliceseq",
            "recount3",
            "gtex_v9",
            "depmap_24q4",
            "encode_eclip",
            "splicinglore",
        ),
        (),
        ("availability", "license", "sample_count"),
        (),
        0,
    ),
    "s5": ExperimentDefinition(
        "s5",
        "Table S5",
        ExperimentKind.DEMOGRAPHIC,
        ("tcga_luad", "cptac_luad", "msk_impact_nsclc", "met500_lung"),
        (),
        ("age", "sex", "smoking", "stage", "mutation"),
        (),
        0,
    ),
    "s6": ExperimentDefinition(
        "s6",
        "Table S6",
        ExperimentKind.PREPROCESSING,
        ("tcga_luad", "recount3", "tcga_spliceseq", "encode_eclip"),
        (),
        ("retained_samples", "retained_features", "concordance", "edge_density"),
        (),
        0,
    ),
    "s7": ExperimentDefinition(
        "s7",
        "Table S7",
        ExperimentKind.HYPERPARAMETER,
        ("tcga_luad",),
        PRIMARY_METHODS,
        ("configuration",),
        SEEDS,
        0,
    ),
    "s8": ExperimentDefinition(
        "s8",
        "Table S8",
        ExperimentKind.COMPUTE,
        ("tcga_luad",),
        ("geneformer", "scgpt", "scfoundation", "cellfm"),
        ("gpu_hours", "peak_vram", "latency", "parameters"),
        SEEDS,
        0,
    ),
    "s9": ExperimentDefinition(
        "s9",
        "Table S9",
        ExperimentKind.SUBGROUP,
        ("tcga_luad", "cptac_luad"),
        ("explainome", "cellfm_mlp", "astute"),
        ("c_index", "interaction_p"),
        SEEDS,
        4,
    ),
    "s10": ExperimentDefinition(
        "s10",
        "Table S10",
        ExperimentKind.SUBGROUP,
        ("tcga_luad",),
        ("explainome", "cellfm_mlp", "astute"),
        ("sex", "smoking", "age", "mutation"),
        SEEDS,
        4,
    ),
    "s11": ExperimentDefinition(
        "s11",
        "Table S11",
        ExperimentKind.MECHANISM,
        ("tcga_luad", "depmap_lung"),
        ("explainome",),
        ("pkm_psi", "gls_psi", "nrf2_activity", "dependency", "interaction_ratio"),
        SEEDS,
        5,
    ),
    "s12": ExperimentDefinition(
        "s12",
        "Table S12",
        ExperimentKind.MCID,
        ("tcga_luad",),
        PRIMARY_METHODS,
        ("effect", "mcid", "crosses_threshold"),
        SEEDS,
        4,
    ),
    "s13": ExperimentDefinition(
        "s13",
        "Table S13",
        ExperimentKind.ARCHITECTURE,
        ("tcga_luad_keap1",),
        ("explainome",),
        ("pathway_recall", "c_index", "fdr", "gpu_minutes"),
        SEEDS,
        4,
    ),
    "s14": ExperimentDefinition(
        "s14",
        "Table S14",
        ExperimentKind.HYPERPARAMETER,
        ("tcga_luad_keap1",),
        ("explainome",),
        ("pathway_recall", "c_index"),
        SEEDS,
        5,
    ),
    "s15": ExperimentDefinition(
        "s15",
        "Table S15",
        ExperimentKind.TRANSFER,
        ("tcga_pancancer", "tcga_luad"),
        ("explainome",),
        ("pathway_recall", "delta_drop", "c_index"),
        SEEDS,
        8,
    ),
    "s16": ExperimentDefinition(
        "s16",
        "Table S16",
        ExperimentKind.PRIOR,
        ("tcga_luad_keap1",),
        ("encode_only", "kegg_eclip", "reactome_eclip", "human_gem_eclip", "full", "random"),
        ("pathway_recall", "edge_density", "interaction_ratio", "delta"),
        SEEDS,
        6,
    ),
    "s17": ExperimentDefinition(
        "s17",
        "Table S17",
        ExperimentKind.ATTRIBUTION,
        ("tcga_luad",),
        (
            "attention",
            "integrated_gradients",
            "kernel_shap",
            "deeplift",
            "lrp",
            "astute",
            "pnet",
            "cspim",
        ),
        ("pathway_spearman", "feature_spearman", "recall", "seconds", "fdr"),
        SEEDS,
        8,
    ),
    "s18": ExperimentDefinition(
        "s18",
        "Table S18",
        ExperimentKind.PLATFORM,
        ("tcga_luad", "recount3", "geo_microarray"),
        ("xgboost", "pnet", "cellfm_mlp", "mice", "explainome"),
        ("pathway_recall", "c_index"),
        SEEDS,
        8,
    ),
    "s19": ExperimentDefinition(
        "s19",
        "Table S19",
        ExperimentKind.SEEDS,
        ("tcga_luad",),
        ("xgboost", "pnet", "cellfm_mlp", "explainome"),
        ("c_index", "pathway_recall", "shapiro_wilk"),
        SEEDS,
        0,
    ),
    "s20": ExperimentDefinition(
        "s20",
        "Table S20",
        ExperimentKind.MISSING,
        ("tcga_luad",),
        ("explainome",),
        ("pathway_recall", "c_index", "interaction_ratio", "delta"),
        SEEDS,
        7,
    ),
    "s21": ExperimentDefinition(
        "s21",
        "Table S21",
        ExperimentKind.ADVERSARIAL,
        ("tcga_luad",),
        ("xgboost", "pnet", "cellfm_mlp", "mice", "explainome"),
        ("pathway_recall", "c_index"),
        SEEDS,
        5,
    ),
    "s22": ExperimentDefinition(
        "s22",
        "Table S22",
        ExperimentKind.FAILURE,
        ("tcga_luad", "cptac_luad"),
        ("explainome",),
        ("stage_iv", "lusc_adjacent", "near_median", "rare_mutation", "preprocessing"),
        SEEDS,
        5,
    ),
    "s23": ExperimentDefinition(
        "s23",
        "Table S23",
        ExperimentKind.TRANSFER,
        ("tcga_pancancer", "tcga_luad", "tcga_lusc"),
        ("explainome",),
        ("luad_gain", "lusc_gain", "paired_p"),
        SEEDS,
        10,
    ),
}


def definition(identifier: str) -> ExperimentDefinition:
    if identifier not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment identifier: {identifier}")
    return EXPERIMENTS[identifier]


def validate_catalog() -> None:
    required = {"table_1", "table_2", *(f"s{index}" for index in range(1, 24))}
    if set(EXPERIMENTS) != required:
        missing = required.difference(EXPERIMENTS)
        extra = set(EXPERIMENTS).difference(required)
        raise ValueError(f"Experiment catalog mismatch: missing={missing}, extra={extra}")
    for item in EXPERIMENTS.values():
        if item.correction_family < 0:
            raise ValueError(f"Negative correction family in {item.identifier}")
        if item.seeds and item.seeds != SEEDS:
            raise ValueError(f"Seed protocol mismatch in {item.identifier}")
