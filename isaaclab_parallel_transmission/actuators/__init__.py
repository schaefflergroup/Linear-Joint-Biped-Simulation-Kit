# SPDX-License-Identifier: BSD-3-Clause
"""Type 1A/1B/2/3 actuators and optional delay/friction models."""

from .actuator_linear_linkage import (
    DelayedFastLinearFourBarRevoluteActuator,
    DelayedFastLinearThreeBarRevoluteActuator,
    DelayedLinearFourBarRevoluteActuator,
    DelayedLinearThreeBarRevoluteActuator,
    FastLinearFourBarRevoluteActuator,
    FastLinearThreeBarRevoluteActuator,
    LinearFourBarRevoluteActuator,
    LinearThreeBarRevoluteActuator,
)
from .actuator_parallel_transmission import (
    DelayedDualLinearPitchRollActuator,
    DelayedDualRotaryCrankPitchRollActuator,
    DualLinearPitchRollActuator,
    DualRotaryCrankPitchRollActuator,
)
from .actuator_parallel_transmission_cfg import (
    DelayedDualLinearPitchRollActuatorCfg,
    DelayedDualRotaryCrankPitchRollActuatorCfg,
    DelayedFastDualLinearPitchRollActuatorCfg,
    DelayedFastDualRotaryCrankPitchRollActuatorCfg,
    DelayedFastLinearFourBarRevoluteActuatorCfg,
    DelayedFastLinearThreeBarRevoluteActuatorCfg,
    DelayedLinearFourBarRevoluteActuatorCfg,
    DelayedLinearThreeBarRevoluteActuatorCfg,
    DriveFeedbackCfg,
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
    FastDualRotaryCrankPitchRollActuatorCfg,
    FastLinearFourBarRevoluteActuatorCfg,
    FastLinearLinkageRevoluteActuatorCfg,
    FastLinearThreeBarRevoluteActuatorCfg,
    FastPitchRollTransmissionActuatorCfg,
    LinearFourBarRevoluteActuatorCfg,
    LinearLinkageRevoluteActuatorCfg,
    LinearThreeBarRevoluteActuatorCfg,
    ParallelTransmissionDisplayJointTargetCfg,
    PitchRollTransmissionActuatorCfg,
)
from .actuator_parallel_transmission_fast import (
    DelayedFastDualLinearPitchRollActuator,
    DelayedFastDualRotaryCrankPitchRollActuator,
    FastDualLinearPitchRollActuator,
    FastDualRotaryCrankPitchRollActuator,
)
from .actuator_pd import (
    DelayedFrictionImplicitActuator,
    DelayedFrictionPDActuator,
    DelayedImplicitActuator,
    TanhFrictionModel,
)
from .actuator_pd_cfg import (
    DelayedFrictionImplicitActuatorCfg,
    DelayedFrictionPDActuatorCfg,
    DelayedImplicitActuatorCfg,
    TanhFrictionCfg,
)
from .transmission_feedback import DriveFeedbackState, DriveStateEstimator
