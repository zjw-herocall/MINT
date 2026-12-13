"""
Ablation Experiment Module

Run training for all ablation variants:

    python -m ablation_study.run_ablation
"""

from .models.ablation_models import (
    A1_NoMissingnessStream,
    A3_NoContinuousTimeDynamics,
    A4_NoPromptAlignment,
    A5_NoMechanismBottleneck,
    ABLATION_VARIANTS,
    get_ablation_variant,
)

__all__ = [
    'A1_NoMissingnessStream',
    'A3_NoContinuousTimeDynamics',
    'A4_NoPromptAlignment',
    'A5_NoMechanismBottleneck',
    'ABLATION_VARIANTS',
    'get_ablation_variant',
]
