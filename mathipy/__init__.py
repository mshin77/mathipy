"""mathipy - Multimodal item feature extraction for K-12 math assessment."""

__version__ = "0.4.20"
__author__ = "Mikyung Shin"
__email__ = "shin.mikyung@gmail.com"

from mathipy._api import ProviderRefusalError, ProviderUnavailableError
from mathipy.classifier import VisualModelClassifier
from mathipy.cognitive_load import CognitiveLoadEstimator
from mathipy.cohesion import (
    cohesion_features,
    connective_density,
    lexical_diversity,
    lexical_overlap,
    pronoun_density,
)
from mathipy.crossmodal import crossmodal_features, deictic_features, label_features
from mathipy.deidentify import deidentify, deidentify_turns, scan
from mathipy.dialogue import check_speakers, segment_turns, turn_measures
from mathipy.documents import (
    body_paragraphs,
    check_alignment,
    paragraph_images,
    paragraph_text,
    segment_docx,
)
from mathipy.features import (
    composite_features,
    dependent_sets,
    drop_components,
    drop_composites,
    near_duplicates,
)
from mathipy.fractions import fraction_features
from mathipy.geometry import classify_shapes
from mathipy.item import ItemFeatureExtractor, MultimodalAnalyzer
from mathipy.math_content import MathContentAnalyzer
from mathipy.morphology import morphology_features
from mathipy.notation import insert_operators, normalize_math_notation
from mathipy.spoken import spoken_math, written_math
from mathipy.export import codebook, export_codebook, export_fixtures, fixtures
from mathipy.ocr import MultimodalOCR
from mathipy.readability import ReadabilityAnalyzer
from mathipy.register import (
    number_features,
    polysemy_features,
    register_features,
    relational_features,
)
from mathipy.symbolic import channel_pairs, symbolic_features
from mathipy.utils import compute_interrater_reliability, safe_get
from mathipy.validation import (
    coding_sheet,
    disagreements,
    ocr_rubric,
    score_agreement,
    stratified_sample,
    visual_rubric,
    write_coding_app,
    write_coding_sheets,
    write_label_studio,
)
from mathipy.visual import (
    VisualFeatureExtractor,
    flags_by_group,
    flags_by_representation,
    flags_by_sign,
    group_names,
    representation_names,
    sign_names,
    visual_function_definitions,
    visual_functions,
    visual_model_definitions,
    visual_model_ccssm,
    visual_model_groups,
    visual_model_representations,
    visual_model_signs,
    visual_subtypes,
)

__all__ = [
    "ReadabilityAnalyzer",
    "MathContentAnalyzer",
    "CognitiveLoadEstimator",
    "VisualFeatureExtractor",
    "MultimodalOCR",
    "VisualModelClassifier",
    "ProviderRefusalError",
    "ProviderUnavailableError",
    "MultimodalAnalyzer",
    "ItemFeatureExtractor",
    "representation_names",
    "flags_by_representation",
    "flags_by_group",
    "flags_by_sign",
    "group_names",
    "sign_names",
    "visual_function_definitions",
    "visual_functions",
    "visual_model_definitions",
    "visual_model_ccssm",
    "visual_model_groups",
    "visual_model_representations",
    "visual_model_signs",
    "visual_subtypes",
    "safe_get",
    "compute_interrater_reliability",
    "segment_docx",
    "check_alignment",
    "body_paragraphs",
    "paragraph_images",
    "paragraph_text",
    "deidentify",
    "deidentify_turns",
    "scan",
    "segment_turns",
    "turn_measures",
    "check_speakers",
    "cohesion_features",
    "connective_density",
    "lexical_overlap",
    "lexical_diversity",
    "pronoun_density",
    "crossmodal_features",
    "deictic_features",
    "label_features",
    "normalize_math_notation",
    "written_math",
    "spoken_math",
    "codebook",
    "fixtures",
    "export_codebook",
    "export_fixtures",
    "insert_operators",
    "morphology_features",
    "fraction_features",
    "composite_features",
    "near_duplicates",
    "drop_composites",
    "drop_components",
    "dependent_sets",
    "symbolic_features",
    "channel_pairs",
    "classify_shapes",
    "register_features",
    "relational_features",
    "number_features",
    "polysemy_features",
    "stratified_sample",
    "write_coding_sheets",
    "write_label_studio",
    "write_coding_app",
    "coding_sheet",
    "score_agreement",
    "disagreements",
    "ocr_rubric",
    "visual_rubric",
]
