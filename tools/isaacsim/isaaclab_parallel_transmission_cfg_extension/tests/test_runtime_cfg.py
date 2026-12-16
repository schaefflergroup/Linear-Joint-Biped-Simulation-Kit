# Copyright (c) 2026, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""USD-generator integration tests; run with the Isaac Lab Python environment."""

from isaaclab.app import AppLauncher

simulation_app = AppLauncher(headless=True).app

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from pxr import Gf, Usd, UsdGeom, UsdPhysics

from isaaclab.utils.types import ArticulationActions

from isaaclab_parallel_transmission.actuators import (
    DualLinearPitchRollActuatorCfg,
    DualRotaryCrankPitchRollActuatorCfg,
    FastDualLinearPitchRollActuatorCfg,
    FastDualRotaryCrankPitchRollActuatorCfg,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab_parallel_transmission_cfg.extension import ParallelTransmissionCfgExtension  # noqa: E402
from isaaclab_parallel_transmission_cfg.generator import ParallelTransmissionUsdCfgGenerator  # noqa: E402


def _marker(stage, path, position):
    UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*position))


def _snippet_kwargs(text):
    namespace = {}
    exec(text, namespace)
    return namespace["PARALLEL_TRANSMISSION_KWARGS"]


@pytest.fixture
def usd_geometry():
    stage = Usd.Stage.CreateInMemory()
    for path in ("/root", "/middle", "/foot"):
        _marker(stage, path, (0.0, 0.0, 0.0))
    for name, body0, body1, axis in (
        ("pitch", "/root", "/middle", "Z"),
        ("roll", "/middle", "/foot", "X"),
    ):
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/" + name)
        joint.CreateBody0Rel().SetTargets([body0])
        joint.CreateBody1Rel().SetTargets([body1])
        joint.CreateAxisAttr(axis)
    common = dict(
        transmission_root_link="root",
        foot_link_name="foot",
        link_prim_paths={"root": "/root", "foot": "/foot"},
        output_joint_prim_paths=["/pitch", "/roll"],
        output_joint_names=["pitch", "roll"],
    )
    return stage, common


def _make_actuator(cfg_type, generated, **overrides):
    kwargs = {key: value for key, value in generated.items() if key in cfg_type.__dataclass_fields__}
    cfg = cfg_type(
        joint_names_expr=["pitch", "roll"],
        **kwargs,
        joint_sign=[-1.0, 1.0],
        joint_position_offset=[0.2, -0.1],
        **overrides,
    )
    return cfg.class_type(cfg, joint_names=["pitch", "roll"], joint_ids=[0, 1], num_envs=1, device="cpu")


@pytest.mark.parametrize("cfg_type", [DualLinearPitchRollActuatorCfg, FastDualLinearPitchRollActuatorCfg])
def test_generated_linear_home_is_independent_of_joint_mapping(usd_geometry, cfg_type):
    stage, common = usd_geometry
    for path, position in {
        "/A5": (0.4, 0.0, 0.0),
        "/A6": (0.0, 0.4, 0.0),
        "/B5": (0.0, 0.2, 0.0),
        "/B6": (0.0, 0.0, 0.2),
    }.items():
        _marker(stage, path, position)
    generator = ParallelTransmissionUsdCfgGenerator(stage)
    kwargs = generator.build_dual_linear_kwargs(
        **common,
        base_anchor_5_xform="/A5",
        base_anchor_6_xform="/A6",
        foot_anchor_5_xform="/B5",
        foot_anchor_6_xform="/B6",
    )
    home_lengths = torch.tensor(
        [
            generator.calculate_dual_linear_zero_lengths(
                root_link_path="/root",
                foot_link_path="/foot",
                base_anchor_xforms=["/A5", "/A6"],
                foot_anchor_xforms=["/B5", "/B6"],
            )
        ]
    )
    actuator = _make_actuator(cfg_type, kwargs, linear_stiffness=100.0)
    zeros = torch.zeros(1, 2)
    position, velocity = actuator.compute_control_state(zeros, zeros)
    torch.testing.assert_close(position, home_lengths)
    torch.testing.assert_close(velocity, zeros)
    effort = actuator.compute(ArticulationActions(joint_positions=home_lengths), zeros, zeros).joint_efforts
    torch.testing.assert_close(effort, zeros, atol=1.0e-5, rtol=0.0)


@pytest.mark.parametrize("cfg_type", [DualRotaryCrankPitchRollActuatorCfg, FastDualRotaryCrankPitchRollActuatorCfg])
@pytest.mark.parametrize(
    ("reference_degrees", "expected_branch", "expected_phase_degrees"),
    [
        ([0.0, 0.0], [1.0, -1.0], [0.0, 0.0]),
        ([170.0, -170.0], [-1.0, 1.0], [-190.0, 190.0]),
        ([-170.0, 170.0], [-1.0, 1.0], [-170.0, 170.0]),
    ],
)
def test_generated_rotary_calibration_matches_reference_pins(
    usd_geometry, cfg_type, reference_degrees, expected_branch, expected_phase_degrees
):
    stage, common = usd_geometry
    centers = [(1.0, 0.5, 0.0), (0.0, 0.5, 0.0)]
    foot_anchors = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    pins = []
    for index, (center, foot_anchor, degrees) in enumerate(zip(centers, foot_anchors, reference_degrees), start=5):
        phase = math.radians(degrees)
        pin = (center[0], center[1] - 0.1 * math.sin(phase), center[2] + 0.1 * math.cos(phase))
        pins.append(pin)
        _marker(stage, f"/M{index}", center)
        _marker(stage, f"/B{index}", foot_anchor)
        _marker(stage, f"/P{index}", pin)
        _marker(stage, f"/C{index}", (0.0, 0.0, 0.0))
    kwargs = ParallelTransmissionUsdCfgGenerator(stage).build_dual_rotary_crank_kwargs(
        **common,
        foot_anchor_5_xform="/B5",
        foot_anchor_6_xform="/B6",
        motor_center_5_xform="/M5",
        motor_center_6_xform="/M6",
        crank_frame_5_xform="/C5",
        crank_frame_6_xform="/C6",
        crank_pin_reference_5_xform="/P5",
        crank_pin_reference_6_xform="/P6",
    )
    assert kwargs["branch_sign"] == expected_branch
    assert kwargs["motor_phase_offset"] == pytest.approx([math.radians(value) for value in expected_phase_degrees])
    actuator = _make_actuator(cfg_type, kwargs, motor_stiffness=1.0, motor_sign=[-1.0, 1.0])
    zeros = torch.zeros(1, 2)
    position, velocity = actuator.compute_control_state(zeros, zeros)
    torch.testing.assert_close(position, zeros, atol=2.0e-6, rtol=0.0)
    torch.testing.assert_close(velocity, zeros)
    phase = position * actuator.motor_sign + actuator.motor_phase_offset
    actual_pins, _ = actuator._compute_crank_pin(phase)
    torch.testing.assert_close(actual_pins, torch.tensor([pins]))
    effort = actuator.compute(ArticulationActions(joint_positions=zeros), zeros, zeros).joint_efforts
    torch.testing.assert_close(effort, zeros, atol=1.0e-4, rtol=0.0)


def _type1_display_fixture(topology, *, reversed_bodies=False, visual_zero_angle=0.0):
    stage = Usd.Stage.CreateInMemory()
    rig = UsdGeom.Xform.Define(stage, "/rig")
    rig.AddTranslateOp().Set(Gf.Vec3d(1.2, -0.7, 0.4))
    rig.AddRotateXYZOp().Set(Gf.Vec3f(23.0, -31.0, 17.0))
    for name in ("root", "output", "visual_a", "visual_p", "visual_c"):
        _marker(stage, f"/rig/{name}", (0.0, 0.0, 0.0))
    if topology == "three_bar":
        points = {
            "A": (0.35, -0.1, 0.0),
            "O": (0.0, 0.0, 0.0),
            "B": (0.2, 0.0, 0.0),
            "C": (0.0, 0.15, 0.0),
        }
    else:
        points = {
            "A": (-0.35, -0.05, 0.0),
            "P": (-0.25, 0.0, 0.0),
            "O": (0.25, 0.0, 0.0),
            "B": (-0.1, 0.2, 0.0),
            "C": (0.1, 0.2, 0.0),
        }
    for name, position in points.items():
        _marker(stage, f"/rig/{name}", position)
    # Local rotations, not the joint's X/Y/Z token alone, determine the physical axis.
    axis_rotation = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0.0, 1.0, 0.0), -90.0).GetQuat())
    output_joint = UsdPhysics.RevoluteJoint.Define(stage, "/rig/output_joint")
    output_joint.CreateBody0Rel().SetTargets(["/rig/root"])
    output_joint.CreateBody1Rel().SetTargets(["/rig/output"])
    output_joint.CreateAxisAttr("X")
    output_joint.CreateLocalRot0Attr(axis_rotation)
    output_joint.CreateLocalRot1Attr(axis_rotation)
    output_joint.CreateLocalPos0Attr(Gf.Vec3f(*points["O"]))
    output_joint.CreateLocalPos1Attr(Gf.Vec3f(*points["O"]))
    fields = {
        "linkage_output_link_prim_path": "/rig/output",
        "linkage_actuator_mount_xform": "/rig/A",
        "linkage_input_pivot_xform": "/rig/P",
        "linkage_output_pivot_xform": "/rig/O",
        "linkage_driven_pin_home_xform": "/rig/B",
        "linkage_output_pin_home_xform": "/rig/C",
    }
    starts = {"a": "A", "p": "P" if topology == "four_bar" else "O", "c": "C"}
    parent_rotation = (
        Gf.Quatf(Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), math.degrees(visual_zero_angle)).GetQuat()) * axis_rotation
    )
    for point, start_name in starts.items():
        parent = "/rig/output" if point == "c" else "/rig/root"
        bodies = (parent, f"/rig/visual_{point}")
        if reversed_bodies:
            bodies = bodies[::-1]
        joint_path = f"/rig/display_{point}"
        joint = UsdPhysics.RevoluteJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([bodies[0]])
        joint.CreateBody1Rel().SetTargets([bodies[1]])
        joint.CreateAxisAttr("X")
        joint.CreateLocalRot0Attr(axis_rotation if reversed_bodies else parent_rotation)
        joint.CreateLocalRot1Attr(parent_rotation if reversed_bodies else axis_rotation)
        joint.CreateLocalPos0Attr(Gf.Vec3f(*points[start_name]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*points[start_name]))
        joint.CreateLowerLimitAttr(-300.0)
        joint.CreateUpperLimitAttr(300.0)
        fields[f"linkage_display_{point}_joint_name"] = f"display_{point}"
        fields[f"linkage_display_{point}_joint_prim_path"] = joint_path
        fields[f"linkage_display_{point}_scale"] = "1.3"
        fields[f"linkage_display_{point}_offset"] = "-0.17"
    extension = ParallelTransmissionCfgExtension()
    extension._mode = f"linear_{topology}"
    extension._linear_linkage_display_joint_type = "prismatic"
    extension._generation_warnings = ()
    extension._field_text = lambda name: fields.get(name, "")
    generator = ParallelTransmissionUsdCfgGenerator(stage)
    kwargs = dict(
        transmission_root_link="root",
        output_link_name="output",
        output_joint_name="output_joint",
        link_prim_paths={"root": "/rig/root", "output": "/rig/output"},
        output_joint_prim_path="/rig/output_joint",
        actuator_mount_xform="/rig/A",
        output_pivot_xform="/rig/O",
        driven_pin_home_xform="/rig/B",
        output_pin_home_xform="/rig/C",
    )
    if topology == "four_bar":
        generated = generator.build_linear_four_bar_kwargs(**kwargs, input_pivot_xform="/rig/P")
    else:
        generated = generator.build_linear_three_bar_kwargs(**kwargs)
    generated["joint_sign"] = -1.0
    generated["joint_position_offset"] = 0.27
    return extension, generator, fields, generated


def _type1_actuator_from_ui(extension, generator, generated):
    generated["display_joint_targets"] = extension._linear_linkage_display_joint_targets(
        generator=generator, root_link_path="/rig/root"
    )
    namespace = {}
    exec(extension._format_cfg_snippet(generated), namespace)
    cfg = namespace["PARALLEL_TRANSMISSION_ACTUATOR_CFG"]
    return cfg.class_type(cfg, joint_names=["output_joint"], joint_ids=[0], num_envs=3, device="cpu")


def _add_type1_slider(generator, fields, *, reversed_bodies=False, axis_sign=-1.0, reference_position=0.0):
    """Add an open-ended visual slider with a rotated axis and optional nonzero USD coordinate."""
    stage = generator._stage
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    start = generator._local_position("/rig/root", fields["linkage_actuator_mount_xform"])
    end = generator._local_position("/rig/root", fields["linkage_driven_pin_home_xform"])
    direction = Gf.Vec3d(*generator._normalize(generator._subtract(end, start))) * axis_sign
    sign = -1.0 if reversed_bodies else 1.0
    _marker(stage, "/rig/slider", direction * (sign * reference_position))
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/rig/extension")
    bodies = ("/rig/visual_a", "/rig/slider")
    if reversed_bodies:
        bodies = bodies[::-1]
    joint.CreateBody0Rel().SetTargets([bodies[0]])
    joint.CreateBody1Rel().SetTargets([bodies[1]])
    rotation = Gf.Quatf(Gf.Rotation(Gf.Vec3d(1, 0, 0), direction).GetQuat())
    joint.CreateAxisAttr("X")
    joint.CreateLocalRot0Attr(rotation)
    joint.CreateLocalRot1Attr(rotation)
    joint.CreateLocalPos0Attr(Gf.Vec3f(*start))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*start))
    joint.CreateLowerLimitAttr(-0.5)
    joint.CreateUpperLimitAttr(0.5)
    fields.update(linkage_display_joint_name="extension", linkage_display_joint_prim_path="/rig/extension")
    return joint


def _slider_target(generator, fields):
    return generator.build_display_joint_target_kwargs(
        root_link_path="/rig/root",
        joint_names=["extension"],
        joint_type="prismatic",
        source="linear_length",
        actuator_index=0,
        joint_prim_path="/rig/extension",
        reference_line_start_xform=fields["linkage_actuator_mount_xform"],
        reference_line_end_xform=fields["linkage_driven_pin_home_xform"],
    )


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("reversed_bodies", [False, True])
@pytest.mark.parametrize("axis_sign", [-1.0, 1.0])
@pytest.mark.parametrize("reference_position", [0.0, 0.025])
def test_prismatic_calibration_derives_sign_and_reference_offset(
    topology, reversed_bodies, axis_sign, reference_position
):
    _, generator, fields, _ = _type1_display_fixture(topology)
    _add_type1_slider(
        generator,
        fields,
        reversed_bodies=reversed_bodies,
        axis_sign=axis_sign,
        reference_position=reference_position,
    )
    target = _slider_target(generator, fields)
    length = generator.calculate_linear_linkage_zero_length(
        root_link_path="/rig/root", actuator_mount_xform="/rig/A", driven_pin_home_xform="/rig/B"
    )
    expected_sign = axis_sign * (-1.0 if reversed_bodies else 1.0)
    assert target["position_scale"] == expected_sign
    assert target["position_offset"] == pytest.approx(reference_position - expected_sign * length, abs=1.0e-7)
    assert target["position_scale"] * length + target["position_offset"] == pytest.approx(
        reference_position, abs=1.0e-7
    )


@pytest.mark.parametrize("axis", ["", "invalid"])
def test_prismatic_calibration_rejects_invalid_axis_with_joint_path(axis):
    _, generator, fields, _ = _type1_display_fixture("four_bar")
    joint = _add_type1_slider(generator, fields)
    joint.GetAxisAttr().Set(axis)
    with pytest.raises(ValueError, match="/rig/extension.*physics:axis"):
        _slider_target(generator, fields)


@pytest.mark.parametrize("problem", ["misaligned_axis", "misaligned_frames", "disabled", "ambiguous", "units"])
def test_prismatic_calibration_rejects_unsafe_usd(problem):
    _, generator, fields, _ = _type1_display_fixture("four_bar")
    joint = _add_type1_slider(generator, fields)
    if problem == "misaligned_axis":
        joint.GetAxisAttr().Set("Z")
    elif problem == "misaligned_frames":
        joint.GetLocalRot1Attr().Set(Gf.Quatf(1.0))
    elif problem == "disabled":
        joint.CreateJointEnabledAttr(False)
    elif problem == "ambiguous":
        closure = UsdPhysics.FixedJoint.Define(generator._stage, "/rig/closure")
        closure.CreateBody0Rel().SetTargets(["/rig/root"])
        closure.CreateBody1Rel().SetTargets(["/rig/slider"])
    else:
        UsdGeom.SetStageMetersPerUnit(generator._stage, 0.01)
    with pytest.raises(ValueError):
        _slider_target(generator, fields)


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
def test_type1_display_motion_check_detects_inversion_and_stroke_overrun(topology):
    extension, generator, fields, kwargs = _type1_display_fixture(topology)
    joint = _add_type1_slider(generator, fields)
    for point in ("a", "p", "c"):
        fields[f"linkage_display_{point}_scale"] = "1"
        fields[f"linkage_display_{point}_offset"] = "0"
    kwargs["output_joint_limit"] = (0.17, 0.37)  # physical +/- 0.1 with sign=-1, offset=0.27
    kwargs["display_joint_targets"] = extension._linear_linkage_display_joint_targets(
        generator=generator, root_link_path="/rig/root"
    )
    generator.validate_linear_linkage_limits(kwargs)
    target = kwargs["display_joint_targets"][0]
    target["position_scale"] *= -1
    target["position_offset"] *= -1  # Zero pose still looks correct.
    with pytest.raises(ValueError, match="closure"):
        generator.validate_linear_linkage_limits(kwargs)
    target["position_scale"] *= -1
    target["position_offset"] *= -1
    joint.GetLowerLimitAttr().Set(-0.00001)
    joint.GetUpperLimitAttr().Set(0.00001)
    with pytest.raises(ValueError, match="stroke"):
        generator.validate_linear_linkage_limits(kwargs)


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("reversed_bodies", [False, True])
@pytest.mark.parametrize("visual_zero_angle", [0.0, 0.21, -0.34])
def test_type1_generated_visual_zero_and_rod_alignment(topology, reversed_bodies, visual_zero_angle):
    extension, generator, _, generated = _type1_display_fixture(
        topology, reversed_bodies=reversed_bodies, visual_zero_angle=visual_zero_angle
    )
    actuator = _type1_actuator_from_ui(extension, generator, generated)
    zeros = torch.zeros(3, 1)
    actuator.compute_actuator_state(zeros, zeros)
    axis_sign = -1.0 if reversed_bodies else 1.0
    expected_home = -0.17 - 1.3 * axis_sign * visual_zero_angle
    torch.testing.assert_close(
        actuator.display_joint_positions, torch.full((3, 3), expected_home), atol=2.0e-6, rtol=0.0
    )
    assert actuator.display_joint_ik_valid.all()
    joint_pos = torch.tensor([[-0.12], [0.0], [0.16]])
    actuator.compute_actuator_state(joint_pos, torch.full_like(joint_pos, 0.2))
    for index, target in enumerate(actuator.cfg.display_joint_targets):
        reference = torch.tensor(target.reference_line_end) - torch.tensor(target.reference_line_start)
        raw = (actuator.display_joint_positions[:, index] - target.position_offset) / target.position_scale
        angle = raw * axis_sign + (joint_pos[:, 0] if index == 2 else 0.0)
        visual = torch.stack(
            (
                torch.cos(angle) * reference[0] - torch.sin(angle) * reference[1],
                torch.sin(angle) * reference[0] + torch.cos(angle) * reference[1],
                torch.zeros_like(angle),
            ),
            dim=-1,
        )
        start = actuator.output_pin_positions if index == 2 else torch.tensor(target.reference_line_start)
        solved = actuator.driven_pin_positions - start
        torch.testing.assert_close(
            torch.nn.functional.normalize(visual, dim=-1),
            torch.nn.functional.normalize(solved, dim=-1),
            atol=2.0e-6,
            rtol=1.0e-5,
        )


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("selected", ["a", "p", "c", "none"])
def test_type1_helper_omits_empty_rotary_panels_and_calibrates_length_display(topology, selected):
    extension, generator, fields, generated = _type1_display_fixture(topology)
    _add_type1_slider(generator, fields)
    for point in ("a", "p", "c"):
        if point != selected:
            fields[f"linkage_display_{point}_joint_name"] = ""
            fields[f"linkage_display_{point}_joint_prim_path"] = ""
    fields.update(
        linkage_display_joint_name="extension",
        linkage_display_joint_scale="-1.7",
        linkage_display_joint_offset="0.42",
    )
    actuator = _type1_actuator_from_ui(extension, generator, generated)
    zeros = torch.zeros(3, 1)
    length, _, _ = actuator.compute_actuator_state(zeros, zeros)
    home_length = length.clone()
    length, _, _ = actuator.compute_actuator_state(torch.full_like(zeros, 0.08), zeros)
    torch.testing.assert_close(actuator.display_joint_positions[:, :1], home_length - length)
    assert actuator.display_joint_names == ["extension"] + ([] if selected == "none" else [f"display_{selected}"])


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("reversed_bodies", [False, True])
def test_type1_helper_resolves_fixed_visual_parent_links(topology, reversed_bodies):
    extension, generator, _, generated = _type1_display_fixture(topology, reversed_bodies=reversed_bodies)
    for reference in ("root", "output"):
        for suffix in ("mount", "parent"):
            _marker(generator._stage, f"/rig/visual_{reference}_{suffix}", (0.0, 0.0, 0.0))
        for index, (body0, body1) in enumerate(
            (
                (f"/rig/{reference}", f"/rig/visual_{reference}_mount"),
                (f"/rig/visual_{reference}_parent", f"/rig/visual_{reference}_mount"),
            )
        ):
            joint = UsdPhysics.FixedJoint.Define(generator._stage, f"/rig/fixed_{reference}_{index}")
            joint.CreateBody0Rel().SetTargets([body0])
            joint.CreateBody1Rel().SetTargets([body1])
    for point in ("a", "p", "c"):
        parent = "/rig/visual_output_parent" if point == "c" else "/rig/visual_root_parent"
        joint = UsdPhysics.RevoluteJoint(generator._stage.GetPrimAtPath(f"/rig/display_{point}"))
        relationship = joint.GetBody1Rel() if reversed_bodies else joint.GetBody0Rel()
        relationship.SetTargets([parent])
    actuator = _type1_actuator_from_ui(extension, generator, generated)
    actuator.compute_actuator_state(torch.zeros(3, 1))
    torch.testing.assert_close(actuator.display_joint_positions, torch.full((3, 3), -0.17))
    assert actuator.display_joint_ik_valid.all()
    fixed = UsdPhysics.FixedJoint(generator._stage.GetPrimAtPath("/rig/fixed_root_0"))
    fixed.CreateJointEnabledAttr(False)
    with pytest.raises(ValueError, match="Cannot resolve the reference body"):
        extension._linear_linkage_display_joint_targets(generator=generator, root_link_path="/rig/root")


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize("reversed_bodies", [False, True])
def test_type1_zero_calibration_accounts_for_visual_link_transform(topology, reversed_bodies):
    extension, generator, _, generated = _type1_display_fixture(
        topology, reversed_bodies=reversed_bodies, visual_zero_angle=0.21
    )
    rotation = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), 37.0)
    inverse = Gf.Quatf(rotation.GetInverse().GetQuat())
    for point in ("a", "p", "c"):
        visual = UsdGeom.Xform(generator._stage.GetPrimAtPath(f"/rig/visual_{point}"))
        visual.AddRotateZOp().Set(37.0)
        joint = UsdPhysics.RevoluteJoint(generator._stage.GetPrimAtPath(f"/rig/display_{point}"))
        local_rotation = joint.GetLocalRot0Attr() if reversed_bodies else joint.GetLocalRot1Attr()
        local_position = joint.GetLocalPos0Attr() if reversed_bodies else joint.GetLocalPos1Attr()
        local_rotation.Set(inverse * local_rotation.Get())
        local_position.Set(Gf.Vec3f(rotation.GetInverse().TransformDir(Gf.Vec3d(local_position.Get()))))
    actuator = _type1_actuator_from_ui(extension, generator, generated)
    actuator.compute_actuator_state(torch.zeros(3, 1))
    expected = -0.17 - 1.3 * (-1.0 if reversed_bodies else 1.0) * 0.21
    torch.testing.assert_close(actuator.display_joint_positions, torch.full((3, 3), expected), atol=2.0e-6, rtol=0.0)


def test_type1_helper_no_longer_reads_parent_or_zero_line_fields():
    extension, generator, fields, generated = _type1_display_fixture("four_bar")
    for point in ("a", "p", "c"):
        for suffix in ("parent_link_prim_path", "reference_start_xform", "reference_end_xform"):
            fields[f"linkage_display_{point}_{suffix}"] = "/invalid/obsolete_field"
    field_text = extension._field_text
    extension._field_text = Mock(side_effect=field_text)
    _type1_actuator_from_ui(extension, generator, generated)
    requested = {call.args[0] for call in extension._field_text.call_args_list}
    assert not any("parent_link" in name or "reference_" in name for name in requested)


def test_type1_display_ui_only_requests_joint_and_calibration_controls(monkeypatch):
    import isaaclab_parallel_transmission_cfg.extension as extension_module

    monkeypatch.setattr(extension_module, "ui", MagicMock())
    extension = ParallelTransmissionCfgExtension()
    extension._add_linear_linkage_display_type_selector = Mock()
    extension._add_text_field = Mock()
    extension._add_path_field = Mock()
    extension._build_linear_linkage_display_frame()
    fields = {
        call.args[1] for call in extension._add_text_field.call_args_list + extension._add_path_field.call_args_list
    }
    for point in ("a", "p", "c"):
        assert {name for name in fields if name.startswith(f"linkage_display_{point}_")} == {
            f"linkage_display_{point}_{suffix}" for suffix in ("joint_name", "joint_prim_path", "scale", "offset")
        }


def test_type1_ui_preserves_all_three_numerical_settings(monkeypatch):
    import isaaclab_parallel_transmission_cfg.extension as extension_module

    monkeypatch.setattr(extension_module, "ui", MagicMock())
    extension = ParallelTransmissionCfgExtension()
    extension._add_text_field = Mock()
    extension._build_numerical_frame()
    extension._add_text_field.assert_any_call("Inverse damping", "linkage_inverse_damping", default_value="0.0001")
    extension._add_text_field.assert_any_call(
        "Closure denom min (4-Bar)", "linkage_constraint_denominator_min", default_value="0.000001"
    )
    extension._add_text_field.assert_any_call("Jacobian abs min", "linkage_jacobian_abs_min")


@pytest.fixture
def helper_ui():
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    assert manager.set_extension_enabled_immediate("omni.ui", True)
    extension = ParallelTransmissionCfgExtension()
    extension.on_startup("parallel_transmission_cfg.tests")
    yield extension
    extension.on_shutdown()


@pytest.mark.parametrize("switch_mode", [False, True])
def test_ui_save_rebuilds_after_edit_or_mode_change(helper_ui, tmp_path, switch_mode):
    extension = helper_ui
    extension._build_kwargs = Mock(side_effect=lambda: {"offset": extension._field_text("joint_position_offset")})
    extension._format_cfg_snippet = lambda kwargs: f"{extension._mode}: {kwargs['offset']}"
    extension._format_calibration_summary = lambda kwargs: "Current calibration"
    extension._set_field_text("output_path", str(tmp_path / "generated.py"))
    extension._on_generate_preview()
    extension._set_field_text("joint_position_offset", "0.1, -0.2")
    if switch_mode:
        extension._set_mode("rotary")

    extension._on_save_file()

    assert (tmp_path / "generated.py").read_text(encoding="utf-8") == f"{extension._mode}: 0.1, -0.2"
    assert extension._build_kwargs.call_count == 2


def test_ui_save_rereads_stage_even_without_form_edits(helper_ui, tmp_path):
    extension = helper_ui
    extension._build_kwargs = Mock(side_effect=[{"revision": "old"}, {"revision": "new"}])
    extension._format_cfg_snippet = lambda kwargs: kwargs["revision"]
    extension._format_calibration_summary = lambda kwargs: "Current calibration"
    extension._set_field_text("output_path", str(tmp_path / "generated.py"))
    extension._on_generate_preview()

    extension._on_save_file()

    assert (tmp_path / "generated.py").read_text(encoding="utf-8") == "new"


@pytest.mark.parametrize("action", ["_on_generate_preview", "_on_save_file"])
def test_ui_failed_generation_clears_preview_and_preserves_saved_file(helper_ui, tmp_path, action):
    extension = helper_ui
    target = tmp_path / "generated.py"
    target.write_text("previous valid file", encoding="utf-8")
    extension._set_field_text("output_path", str(target))
    extension._generated_text = "old preview"
    extension._preview_label.text = "old preview"
    extension._build_kwargs = Mock(side_effect=ValueError("Invalid geometry"))

    getattr(extension, action)()

    assert extension._generated_text == ""
    assert extension._preview_label.text == ""
    assert "Invalid geometry" in extension._status_label.text
    assert target.read_text(encoding="utf-8") == "previous valid file"


@pytest.mark.parametrize(
    "edit",
    [
        lambda extension: extension._set_field_text("joint_position_offset", "0.1, 0.2"),
        lambda extension: extension._set_mode("rotary"),
        lambda extension: extension._set_joint_order(("roll", "pitch")),
        lambda extension: extension._set_linear_linkage_command_mode("joint_effort"),
        lambda extension: extension._set_linear_command_mode("joint_effort"),
        lambda extension: extension._set_rotary_command_mode("joint_effort"),
        lambda extension: extension._set_linear_linkage_display_joint_type("revolute"),
        lambda extension: extension._set_display_scalar_joint_type(5, "revolute"),
        lambda extension: extension._set_display_scalar_source(5, "actuator_position"),
    ],
)
def test_ui_configuration_edits_invalidate_preview(helper_ui, edit):
    extension = helper_ui
    extension._generated_text = "old preview"
    extension._preview_label.text = "old preview"

    edit(extension)

    assert extension._generated_text == ""
    assert extension._preview_label.text == ""


def test_ui_output_path_edit_does_not_invalidate_configuration(helper_ui):
    helper_ui._generated_text = "current preview"
    helper_ui._set_field_text("output_path", "another_output.py")
    assert helper_ui._generated_text == "current preview"


def test_ui_output_limit_source_controls_editability_and_invalidates_preview(helper_ui):
    keys = [
        f"{prefix}_limit_{endpoint}" for prefix in ("linkage_output", "pitch", "roll") for endpoint in ("min", "max")
    ]
    assert helper_ui._joint_limit_source == "usd"
    assert all(not helper_ui._fields[key].enabled for key in keys)
    for key in keys:
        helper_ui._set_field_text(key, "0.1")
    helper_ui._generated_text = "old preview"

    helper_ui._joint_limit_source_selector.model.get_item_value_model().set_value(1)

    assert helper_ui._joint_limit_source == "custom"
    assert helper_ui._generated_text == ""
    assert all(helper_ui._fields[key].enabled for key in keys)
    assert all(helper_ui._field_text(key) == "0.1" for key in keys)
    helper_ui._joint_limit_source_selector.model.get_item_value_model().set_value(0)
    assert all(not helper_ui._fields[key].enabled for key in keys)
    assert all(helper_ui._field_text(key) == "" for key in keys)


@pytest.mark.parametrize(
    ("key", "value", "prefixes"),
    [
        ("linkage_output_joint_prim_path", "/new_joint", ("linkage_output",)),
        ("linkage_joint_sign", "-1", ("linkage_output",)),
        ("linkage_joint_position_offset", "0.4", ("linkage_output",)),
        ("pitch_joint_prim_path", "/new_pitch", ("pitch", "roll")),
        ("roll_joint_prim_path", "/new_roll", ("pitch", "roll")),
        ("joint_sign", "-1, 1", ("pitch", "roll")),
        ("joint_position_offset", "0.1, -0.2", ("pitch", "roll")),
    ],
)
def test_ui_mapping_and_joint_edits_clear_automatic_limits(helper_ui, key, value, prefixes):
    for prefix in prefixes:
        helper_ui._set_field_text(f"{prefix}_limit_min", "-0.5")
        helper_ui._set_field_text(f"{prefix}_limit_max", "0.5")

    helper_ui._set_field_text(key, value)

    for prefix in prefixes:
        assert helper_ui._field_text(f"{prefix}_limit_min") == ""
        assert helper_ui._field_text(f"{prefix}_limit_max") == ""


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
@pytest.mark.parametrize(("sign", "offset"), [(1.0, 0.0), (-1.0, 0.27)])
def test_ui_type1_limits_refresh_and_block_invalid_display_export(helper_ui, tmp_path, topology, sign, offset):
    _, generator, fields, _ = _type1_display_fixture(topology, visual_zero_angle=0.21)
    stage = generator._stage
    joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/rig/output_joint"))
    joint.CreateLowerLimitAttr(-5.0)
    joint.CreateUpperLimitAttr(20.0)
    helper_ui._set_mode(f"linear_{topology}")
    helper_ui._current_stage = lambda: stage
    target = tmp_path / "type1_cfg.py"
    fields.update(
        linkage_root_link_prim_path="/rig/root",
        linkage_output_joint_prim_path="/rig/output_joint",
        linkage_joint_sign=str(sign),
        linkage_joint_position_offset=str(offset),
        output_path=str(target),
    )
    for key, value in fields.items():
        helper_ui._set_field_text(key, value)

    helper_ui._on_generate_preview()

    expected = tuple(sorted(sign * math.radians(value) + offset for value in (-5.0, 20.0)))
    assert "Generated preview" in helper_ui._status_label.text
    assert _snippet_kwargs(helper_ui._generated_text)["output_joint_limit"] == expected
    assert tuple(float(helper_ui._field_text(f"linkage_output_limit_{end}")) for end in ("min", "max")) == expected
    # Without manual Load, Save must reread the USD endpoint and current mapping.
    joint.GetUpperLimitAttr().Set(30.0)
    helper_ui._set_field_text("linkage_joint_sign", str(-sign))
    helper_ui._on_save_file()
    expected = tuple(sorted(-sign * math.radians(value) + offset for value in (-5.0, 30.0)))
    saved = target.read_text(encoding="utf-8")
    assert _snippet_kwargs(saved)["output_joint_limit"] == expected

    display = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/rig/display_c"))
    display.GetLowerLimitAttr().Set(100.0)
    display.GetUpperLimitAttr().Set(101.0)
    helper_ui._on_save_file()

    assert "display_c" in helper_ui._status_label.text
    assert "cannot fit its USD limits" in helper_ui._status_label.text
    assert helper_ui._generated_text == ""
    assert target.read_text(encoding="utf-8") == saved


@pytest.mark.parametrize("mode", ["linear_three_bar", "linear_four_bar", "linear", "rotary"])
def test_ui_custom_ranges_are_explicit_and_cannot_widen_usd(helper_ui, usd_geometry, mode):
    stage, _ = usd_geometry
    for path in ("/pitch", "/roll"):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path))
        joint.CreateLowerLimitAttr(-20.0)
        joint.CreateUpperLimitAttr(140.0)
    helper_ui._set_mode(mode)
    helper_ui._set_joint_limit_source("custom")
    single = mode.startswith("linear_")
    if single:
        specs = [("linkage_output", "output_joint_limit", "linkage_output_joint_prim_path", "/pitch")]
    else:
        specs = [(motion, f"{motion}_limit", f"{motion}_joint_prim_path", f"/{motion}") for motion in ("pitch", "roll")]
    for prefix, _, path_key, path in specs:
        helper_ui._set_field_text(path_key, path)
    kwargs = {
        "joint_sign": 1.0 if single else [1.0, 1.0],
        "joint_position_offset": 0.0 if single else [0.0, 0.0],
    }
    generator = ParallelTransmissionUsdCfgGenerator(stage)
    with pytest.raises(ValueError, match="requires both"):
        helper_ui._apply_output_joint_limits(kwargs, generator)
    for prefix, _, _, _ in specs:
        helper_ui._set_field_text(f"{prefix}_limit_min", "-0.1")
        helper_ui._set_field_text(f"{prefix}_limit_max", "2.0")

    helper_ui._apply_output_joint_limits(kwargs, generator)

    for prefix, target, _, _ in specs:
        assert kwargs[target] == (-0.1, 2.0)
        assert helper_ui._field_text(f"{prefix}_limit_max") == "2.0"
    helper_ui._set_field_text(f"{specs[-1][0]}_limit_max", "2.45")
    with pytest.raises(ValueError, match="exceed the USD limits"):
        helper_ui._apply_output_joint_limits(kwargs, generator)
    # Neither output's previously resolved kwargs are overwritten on validation failure.
    assert all(kwargs[target] == (-0.1, 2.0) for _, target, _, _ in specs)


def test_ui_automatic_dual_limit_loading_is_atomic(helper_ui, usd_geometry):
    stage, _ = usd_geometry
    helper_ui._set_mode("linear")
    for motion in ("pitch", "roll"):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/{motion}"))
        joint.CreateLowerLimitAttr(-20.0)
        joint.CreateUpperLimitAttr(140.0 if motion == "pitch" else -30.0)
        helper_ui._set_field_text(f"{motion}_joint_prim_path", f"/{motion}")
    for motion in ("pitch", "roll"):
        helper_ui._set_field_text(f"{motion}_limit_min", "-0.1")
        helper_ui._set_field_text(f"{motion}_limit_max", "0.2")
    kwargs = {"joint_sign": [-1.0, 1.0], "joint_position_offset": [0.1, -0.2]}

    with pytest.raises(ValueError, match="greater than"):
        helper_ui._apply_output_joint_limits(kwargs, ParallelTransmissionUsdCfgGenerator(stage))

    for motion in ("pitch", "roll"):
        assert f"{motion}_limit" not in kwargs
        assert helper_ui._field_text(f"{motion}_limit_min") == "-0.1"
        assert helper_ui._field_text(f"{motion}_limit_max") == "0.2"


@pytest.mark.parametrize("mode", ["linear_three_bar", "linear_four_bar"])
def test_ui_type1_calibration_remeasures_current_geometry(helper_ui, mode):
    extension = helper_ui
    _, generator, fields, _ = _type1_display_fixture(mode.removeprefix("linear_"))
    _add_type1_slider(generator, fields)
    extension._set_mode(mode)
    extension._current_stage = lambda: generator._stage
    fields["linkage_root_link_prim_path"] = "/rig/root"
    for key, value in fields.items():
        extension._set_field_text(key, value)
    extension._set_field_text("linkage_display_joint_scale", "-2.5")
    extension._on_calibrate_linear_displays()
    length = float(extension._field_text("linkage_display_joint_offset"))
    assert length > 0
    assert float(extension._field_text("linkage_display_joint_scale")) == -1.0
    start = generator._local_position("/rig/root", "/rig/A")
    end = generator._local_position("/rig/root", "/rig/B")
    marker = UsdGeom.Xform(generator._stage.GetPrimAtPath("/rig/B"))
    marker.GetOrderedXformOps()[0].Set(Gf.Vec3d(*[a + 1.1 * (b - a) for a, b in zip(start, end)]))
    extension._on_calibrate_linear_displays()
    assert float(extension._field_text("linkage_display_joint_offset")) == pytest.approx(1.1 * length)
    assert "retracts" in extension._status_label.text


@pytest.mark.parametrize("name", ["", "output_joint", "old_joint", "custom_dof"])
def test_ui_auto_output_joint_fills_name_and_preserves_custom_override(helper_ui, monkeypatch, name):
    extension = helper_ui
    extension._set_mode("linear_four_bar")
    extension._current_stage = Mock(return_value=None)
    extension._set_field_text("linkage_root_link_prim_path", "/Robot/root")
    extension._set_field_text("linkage_output_link_prim_path", "/Robot/output")
    extension._set_field_text("linkage_output_joint_prim_path", "/Robot/old_joint")
    extension._set_field_text("linkage_output_joint_name", name)
    monkeypatch.setattr(
        ParallelTransmissionUsdCfgGenerator, "discover_output_joint_path", lambda *args, **kwargs: "/Robot/ankle_pitch"
    )

    extension._on_auto_output_joint()

    assert extension._field_text("linkage_output_joint_prim_path") == "/Robot/ankle_pitch"
    assert extension._field_text("linkage_output_joint_name") == (
        "custom_dof" if name == "custom_dof" else "ankle_pitch"
    )


@pytest.mark.parametrize(
    ("path_key", "name_key"),
    [
        ("linkage_output_joint_prim_path", "linkage_output_joint_name"),
        ("linkage_display_a_joint_prim_path", "linkage_display_a_joint_name"),
        ("display_scalar_joint_5_prim_path", "display_scalar_joint_5_name"),
    ],
)
def test_ui_joint_selection_also_fills_dof_name(helper_ui, path_key, name_key):
    helper_ui._selected_prim_path = lambda: "/Robot/selected_joint"

    helper_ui._fill_from_selection(path_key)

    assert helper_ui._field_text(path_key) == "/Robot/selected_joint"
    assert helper_ui._field_text(name_key) == "selected_joint"


@pytest.mark.parametrize(
    ("selector_name", "state_name", "modes_name"),
    [
        ("_linear_linkage_command_mode_selector", "_linear_linkage_command_mode", "_LINEAR_LINKAGE_COMMAND_MODES"),
        ("_linear_command_mode_selector", "_linear_command_mode", "_LINEAR_COMMAND_MODES"),
        ("_rotary_command_mode_selector", "_rotary_command_mode", "_ROTARY_COMMAND_MODES"),
    ],
)
def test_ui_command_dropdowns_select_exact_runtime_modes(helper_ui, selector_name, state_name, modes_name):
    import omni.ui as ui

    import isaaclab_parallel_transmission_cfg.extension as extension_module

    selector = getattr(helper_ui, selector_name)
    modes = getattr(extension_module, modes_name)
    assert isinstance(selector, ui.ComboBox)
    assert selector.width.unit == ui.UnitType.FRACTION
    for index, mode in enumerate(modes):
        selector.model.get_item_value_model().set_value(index)
        assert getattr(helper_ui, state_name) == mode
        assert f"command_mode='{mode}'" in selector.tooltip
        item = selector.model.get_item_children()[index]
        assert selector.model.get_item_value_model(item).as_string == extension_module._COMMAND_MODE_LABELS[mode]


@pytest.mark.parametrize("index", range(4))
def test_ui_actuator_dropdown_updates_relevant_controls(helper_ui, index):
    import isaaclab_parallel_transmission_cfg.extension as extension_module

    helper_ui._mode_selector.model.get_item_value_model().set_value(index)

    assert helper_ui._mode == extension_module._ACTUATOR_MODES[index]
    assert helper_ui._linkage_input_pivot_row.visible == (index == 1)
    assert helper_ui._linear_linkage_stage_frame.visible == (index < 2)
    assert helper_ui._stage_frame.visible == (index >= 2)
    assert helper_ui._linear_linkage_command_row.visible == (index < 2)
    assert helper_ui._linear_command_row.visible == (index == 2)
    assert helper_ui._rotary_command_row.visible == (index == 3)
    assert helper_ui._linear_linkage_numerical_controls.visible == (index < 2)
    assert helper_ui._parallel_numerical_controls.visible == (index >= 2)
    if index < 2:
        assert helper_ui._linkage_rod_frames["p"].title.startswith("P:" if index == 1 else "O:")
        assert ("constant" in helper_ui._linkage_rod_frames["c"].title) == (index == 0)
    assert helper_ui._field_text("linkage_inverse_damping") == "0.0001"
    assert helper_ui._field_text("linkage_constraint_denominator_min") == "0.000001"
    assert "linkage_jacobian_abs_min" in helper_ui._fields


def test_ui_scrollable_setup_order_and_persistent_footer(helper_ui):
    import omni.ui as ui

    children = ui.Inspector.get_children
    root = children(helper_ui._window.frame)[0]
    assert helper_ui._form_scroll in children(root)
    assert children(root)[-1] == helper_ui._footer
    assert helper_ui._form_scroll.height.unit == ui.UnitType.FRACTION
    form = children(helper_ui._form_scroll)[0]
    titles = [widget.title for widget in children(form) if isinstance(widget, ui.CollapsableFrame)]
    assert titles.index("Type 3 Geometry (required)") < titles.index("Control and Limits")
    assert titles.index("Control and Limits") < titles.index("Optional Visual Display Targets")
    assert titles.index("Optional Visual Display Targets") < titles.index("Numerical Safeguards (advanced)")
    assert titles[-1] == "Generated Python Preview"
    assert helper_ui._linear_linkage_display_frame.collapsed
    assert helper_ui._display_frame.collapsed
    assert helper_ui._numerical_frame.collapsed
    assert "physical Isaac output joint(s) at 0 rad" in helper_ui._zero_pose_label.text
    assert not any(
        "parent_link" in key or "reference_start" in key or "reference_end" in key for key in helper_ui._fields
    )


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
def test_ui_type1_preview_contains_derived_calibration_and_clears_it_on_edit(helper_ui, topology):
    _, generator, fields, _ = _type1_display_fixture(topology, visual_zero_angle=0.21)
    helper_ui._set_mode(f"linear_{topology}")
    helper_ui._current_stage = lambda: generator._stage
    fields.update(
        linkage_root_link_prim_path="/rig/root",
        linkage_output_joint_prim_path="/rig/output_joint",
        linkage_joint_sign="-1",
        linkage_joint_position_offset="0.27",
    )
    for key, value in fields.items():
        helper_ui._set_field_text(key, value)

    helper_ui._on_generate_preview()

    assert "Generated preview" in helper_ui._status_label.text
    assert "physical joint zero assumed, not verified" in helper_ui._calibration_summary_label.text
    assert "-1.0 * q_isaac + 0.27 rad" in helper_ui._calibration_summary_label.text
    for name in ("display_a", "display_p", "display_c"):
        assert f"Display {name}: axes" in helper_ui._calibration_summary_label.text
    assert helper_ui._calibration_summary_label.text.count("Derived zero line (m)") == 3
    assert "snapshot" in helper_ui._preview_state_label.text
    helper_ui._set_field_text("linkage_joint_position_offset", "0.3")
    assert "0.27" not in helper_ui._calibration_summary_label.text
    assert "not current" in helper_ui._preview_state_label.text


@pytest.mark.parametrize("mode", ["linear", "rotary"])
@pytest.mark.parametrize("bounded", [False, True])
def test_ui_dual_model_preview_and_save_from_current_usd(helper_ui, usd_geometry, tmp_path, mode, bounded):
    stage, _ = usd_geometry
    helper_ui._set_mode(mode)
    helper_ui._current_stage = lambda: stage
    if bounded:
        for path, limits in (("/pitch", (-20.0, 140.0)), ("/roll", (-45.0, 30.0))):
            joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path))
            joint.CreateLowerLimitAttr(limits[0])
            joint.CreateUpperLimitAttr(limits[1])
    fields = {
        "root_link_prim_path": "/root",
        "foot_link_prim_path": "/foot",
        "joint_sign": "-1, 1",
        "joint_position_offset": "0.15, -0.3",
        "output_path": str(tmp_path / "dual_cfg.py"),
    }
    for index, (center, foot) in enumerate(
        zip(((1.0, 0.5, 0.0), (0.0, 0.5, 0.0)), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))), start=5
    ):
        _marker(stage, f"/A{index}", center)
        _marker(stage, f"/B{index}", foot)
        fields[f"{mode}_foot_anchor_{index}_xform"] = f"/B{index}"
        if mode == "linear":
            fields[f"base_anchor_{index}_xform"] = f"/A{index}"
        else:
            _marker(stage, f"/P{index}", (center[0], center[1], center[2] + 0.1))
            _marker(stage, f"/C{index}", (0.0, 0.0, 0.0))
            fields[f"motor_center_{index}_xform"] = f"/A{index}"
            fields[f"crank_pin_reference_{index}_xform"] = f"/P{index}"
            fields[f"crank_frame_{index}_xform"] = f"/C{index}"
    for key, value in fields.items():
        helper_ui._set_field_text(key, value)
    helper_ui._on_auto_chain()
    assert helper_ui._field_text("pitch_output_joint_name") == "pitch"
    assert helper_ui._field_text("roll_output_joint_name") == "roll"
    helper_ui._set_field_text("pitch_output_joint_name", "custom_pitch")
    helper_ui._on_auto_chain()
    assert helper_ui._field_text("pitch_output_joint_name") == "custom_pitch"

    helper_ui._on_generate_preview()

    assert "Generated preview" in helper_ui._status_label.text
    assert "Output DOFs [pitch, roll]: ['custom_pitch', 'roll']" in helper_ui._calibration_summary_label.text
    assert ("Motor branches:" in helper_ui._calibration_summary_label.text) == (mode == "rotary")
    generated = _snippet_kwargs(helper_ui._generated_text)
    if bounded:
        pitch_limit = (-math.radians(140.0) + 0.15, -math.radians(-20.0) + 0.15)
        roll_limit = (math.radians(-45.0) - 0.3, math.radians(30.0) - 0.3)
        assert generated["pitch_limit"] == pitch_limit
        assert generated["roll_limit"] == roll_limit
        UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/pitch")).GetUpperLimitAttr().Set(120.0)
    else:
        assert len(helper_ui._generation_warnings) == 2
        assert "pitch_limit" not in generated
        assert "roll_limit" not in generated
    helper_ui._on_save_file()
    assert (tmp_path / "dual_cfg.py").read_text(encoding="utf-8") == helper_ui._generated_text
    assert "Saved generated cfg" in helper_ui._status_label.text
    if bounded:
        pitch_limit = (-math.radians(120.0) + 0.15, -math.radians(-20.0) + 0.15)
        assert _snippet_kwargs(helper_ui._generated_text)["pitch_limit"] == pitch_limit


@pytest.mark.parametrize("topology", ["three_bar", "four_bar"])
def test_type1_display_sync_refreshes_current_state_and_writes_only_visual_joints(topology):
    from isaaclab_parallel_transmission.tasks.common.mdp.events import (
        sync_parallel_transmission_display_joints,
    )

    extension, generator, _, generated = _type1_display_fixture(topology)
    actuator = _type1_actuator_from_ui(extension, generator, generated)
    reference = actuator.cfg.class_type(
        actuator.cfg, joint_names=["output_joint"], joint_ids=[0], num_envs=3, device="cpu"
    )
    joint_pos = torch.tensor([[-0.12], [0.0], [0.16]])
    joint_vel = torch.full_like(joint_pos, 0.2)
    asset = SimpleNamespace(
        actuators={"parallel_transmission": actuator},
        data=SimpleNamespace(joint_pos=joint_pos, joint_vel=joint_vel),
    )
    display_asset = SimpleNamespace(
        find_joints=Mock(return_value=([2, 4, 1], actuator.display_joint_names)),
        set_joint_position_target=Mock(),
        set_joint_velocity_target=Mock(),
    )
    env = SimpleNamespace(
        scene={"robot": asset, "visual": display_asset}, num_envs=3, device="cpu", _sim_step_counter=0
    )
    for step in range(2):
        env._sim_step_counter = step
        asset.data.joint_pos = joint_pos + step * 0.02
        reference.compute_actuator_state(asset.data.joint_pos, joint_vel)
        sync_parallel_transmission_display_joints(env, [0, 2], display_asset_name="visual")
        torch.testing.assert_close(
            display_asset.set_joint_position_target.call_args.args[0], reference.display_joint_positions[[0, 2]]
        )
        torch.testing.assert_close(
            display_asset.set_joint_velocity_target.call_args.args[0], reference.display_joint_velocities[[0, 2]]
        )
        assert display_asset.set_joint_position_target.call_args.kwargs["joint_ids"] == [2, 4, 1]
    assert display_asset.find_joints.call_count == 1


def _type2_display_fixture(usd_geometry):
    stage, common = usd_geometry
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.RevoluteJoint(stage.GetPrimAtPath("/pitch")).GetAxisAttr().Set("Y")
    for path in ("/pitch", "/roll"):
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(path))
        joint.CreateLowerLimitAttr(-math.degrees(0.3))
        joint.CreateUpperLimitAttr(math.degrees(0.3))
    fields = dict(
        transmission_root_link="root",
        root_link_prim_path="/root",
        foot_link_name="foot",
        foot_link_prim_path="/foot",
        pitch_joint_prim_path="/pitch",
        roll_joint_prim_path="/roll",
        pitch_output_joint_name="pitch",
        roll_output_joint_name="roll",
        joint_sign="-1, 1",
        joint_position_offset="0.2, -0.1",
    )
    for index, start, end in (
        (5, (0.1, 0.2, 0.7), (0.15, 0.15, 0.0)),
        (6, (-0.1, -0.2, 0.65), (-0.15, -0.2, 0.0)),
    ):
        _marker(stage, f"/root/A{index}", start)
        _marker(stage, f"/foot/B{index}", end)
        for body in ("middle", "cylinder", "slider"):
            _marker(stage, f"/{body}{index}", (0, 0, 0))
        for number, body0, body1, axis in (
            (0, "/root", f"/middle{index}", "X"),
            (1, f"/middle{index}", f"/cylinder{index}", "Y"),
        ):
            joint = UsdPhysics.RevoluteJoint.Define(stage, f"/rod{index}_{number}")
            joint.CreateBody0Rel().SetTargets([body0])
            joint.CreateBody1Rel().SetTargets([body1])
            joint.CreateAxisAttr(axis)
            joint.CreateLocalPos0Attr(Gf.Vec3f(*start))
            joint.CreateLocalPos1Attr(Gf.Vec3f(*start))
            joint.CreateLowerLimitAttr(-70.0)
            joint.CreateUpperLimitAttr(70.0)
        slider = UsdPhysics.PrismaticJoint.Define(stage, f"/extension{index}")
        slider.CreateBody0Rel().SetTargets([f"/cylinder{index}"])
        slider.CreateBody1Rel().SetTargets([f"/slider{index}"])
        slider.CreateAxisAttr("Z")
        direction = (Gf.Vec3d(*start) - Gf.Vec3d(*end)).GetNormalized()
        rotation = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), direction).GetQuat())
        slider.CreateLocalRot0Attr(rotation)
        slider.CreateLocalRot1Attr(rotation)
        slider.CreateLocalPos0Attr(Gf.Vec3f(*start))
        slider.CreateLocalPos1Attr(Gf.Vec3f(*start))
        slider.CreateLowerLimitAttr(-0.2)
        slider.CreateUpperLimitAttr(0.2)
        fields.update(
            {
                f"base_anchor_{index}_xform": f"/root/A{index}",
                f"linear_foot_anchor_{index}_xform": f"/foot/B{index}",
                f"display_scalar_joint_{index}_name": f"extension{index}",
                f"display_scalar_joint_{index}_prim_path": f"/extension{index}",
                f"display_pair_joint_{index}_names": f"rod{index}_0, rod{index}_1",
                f"display_pair_joint_{index}_0_prim_path": f"/rod{index}_0",
                f"display_pair_joint_{index}_1_prim_path": f"/rod{index}_1",
            }
        )
    generator = ParallelTransmissionUsdCfgGenerator(stage)
    kwargs = generator.build_dual_linear_kwargs(
        **common,
        base_anchor_5_xform="/root/A5",
        base_anchor_6_xform="/root/A6",
        foot_anchor_5_xform="/foot/B5",
        foot_anchor_6_xform="/foot/B6",
    )
    kwargs.update(
        joint_sign=[-1, 1], joint_position_offset=[0.2, -0.1], pitch_limit=(-0.1, 0.5), roll_limit=(-0.4, 0.2)
    )
    return generator, kwargs, fields


def _fill_type2_display_ui(helper_ui, usd_geometry):
    generator, kwargs, fields = _type2_display_fixture(usd_geometry)
    helper_ui._current_stage = lambda: generator._stage
    for key, value in fields.items():
        helper_ui._set_field_text(key, value)
    return generator, kwargs, fields


@pytest.mark.parametrize("reversed_bodies", [False, True])
def test_type2_usd_motion_validation_checks_independent_and_combined_outputs(helper_ui, usd_geometry, reversed_bodies):
    generator, kwargs, _ = _fill_type2_display_ui(helper_ui, usd_geometry)
    if reversed_bodies:
        for index in (5, 6):
            for path in (f"/rod{index}_0", f"/rod{index}_1", f"/extension{index}"):
                joint = UsdPhysics.Joint(generator._stage.GetPrimAtPath(path))
                first, second = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
                joint.GetBody0Rel().SetTargets(second)
                joint.GetBody1Rel().SetTargets(first)
    kwargs["display_joint_targets"] = helper_ui._display_joint_targets(generator=generator, root_link_path="/root")
    generator.validate_dual_linear_display_limits(kwargs)
    for calibration in generator._linear_display_calibrations.values():
        assert calibration["samples"] >= 21 * 21
        assert calibration["max_error"] < 1.0e-6
    target = kwargs["display_joint_targets"][0]
    target["position_scale"] *= -1
    target["position_offset"] *= -1
    with pytest.raises(ValueError, match="closure.*pitch=.*roll="):
        generator.validate_dual_linear_display_limits(kwargs)


def test_type2_motion_check_detects_bad_display_gain_even_with_correct_slider_sign(helper_ui, usd_geometry):
    generator, kwargs, _ = _fill_type2_display_ui(helper_ui, usd_geometry)
    kwargs["display_joint_targets"] = helper_ui._display_joint_targets(generator=generator, root_link_path="/root")
    kwargs["display_joint_targets"][1]["position_scale"] = [0.5, 1.0]
    with pytest.raises(ValueError, match="closure"):
        generator.validate_dual_linear_display_limits(kwargs)


def test_ui_type2_calibration_is_atomic_and_invalidates_after_marker_or_usd_edits(helper_ui, usd_geometry):
    generator, _, _ = _fill_type2_display_ui(helper_ui, usd_geometry)
    helper_ui._on_calibrate_linear_displays()
    for index in (5, 6):
        assert helper_ui._field_text(f"display_scalar_joint_scale_{index}") == "-1"
        assert float(helper_ui._field_text(f"display_scalar_joint_offset_{index}")) > 0.6
        assert not helper_ui._fields[f"display_scalar_joint_scale_{index}"].enabled
    helper_ui._set_field_text("linear_foot_anchor_5_xform", "/new_marker")
    assert helper_ui._field_text("display_scalar_joint_offset_5") == ""
    helper_ui._set_field_text("linear_foot_anchor_5_xform", "/foot/B5")
    UsdPhysics.PrismaticJoint(generator._stage.GetPrimAtPath("/extension6")).GetAxisAttr().Set("")
    helper_ui._on_calibrate_linear_displays()
    assert "physics:axis" in helper_ui._status_label.text
    for index in (5, 6):
        assert helper_ui._field_text(f"display_scalar_joint_scale_{index}") == ""
        assert helper_ui._field_text(f"display_scalar_joint_offset_{index}") == ""


@pytest.mark.parametrize("problem", ["axis", "stroke", "rod_mapping"])
def test_ui_failed_display_validation_preserves_saved_file(helper_ui, usd_geometry, tmp_path, problem):
    generator, _, _ = _fill_type2_display_ui(helper_ui, usd_geometry)
    path = tmp_path / "calibrated.py"
    helper_ui._set_field_text("output_path", str(path))
    helper_ui._on_save_file()
    assert "Saved generated cfg" in helper_ui._status_label.text
    saved = path.read_text(encoding="utf-8")
    assert "USD FK:" in helper_ui._calibration_summary_label.text
    if problem == "axis":
        UsdPhysics.PrismaticJoint(generator._stage.GetPrimAtPath("/extension6")).GetAxisAttr().Set("")
    elif problem == "stroke":
        joint = UsdPhysics.PrismaticJoint(generator._stage.GetPrimAtPath("/extension6"))
        joint.GetLowerLimitAttr().Set(-0.00001)
        joint.GetUpperLimitAttr().Set(0.00001)
    else:
        helper_ui._set_field_text("display_pair_joint_scale_6", "0.5, 1")
    helper_ui._on_save_file()
    assert "Error:" in helper_ui._status_label.text
    assert helper_ui._generated_text == ""
    assert path.read_text(encoding="utf-8") == saved


def test_optional_display_drive_export_is_separate_executable_and_uses_exact_joint_names(helper_ui, usd_geometry):
    _, kwargs, _ = _fill_type2_display_ui(helper_ui, usd_geometry)
    kwargs = helper_ui._build_kwargs()
    assert "ImplicitActuatorCfg" not in helper_ui._format_cfg_snippet(kwargs)
    helper_ui._display_drive_checkbox.model.set_value(True)
    assert helper_ui._display_drive_controls.enabled
    namespace = {}
    exec(helper_ui._format_cfg_snippet(kwargs), namespace)
    display = namespace["PARALLEL_TRANSMISSION_DISPLAY_ACTUATOR_CFG"]
    main = namespace["PARALLEL_TRANSMISSION_ACTUATOR_CFG"]
    assert display.stiffness["extension5"] == 20000
    assert display.damping["rod6_1"] == 50
    assert display.effort_limit_sim["extension6"] == 2000
    assert display.effort_limit_sim["rod5_0"] == 200
    assert set(display.joint_names_expr) == {"extension5", "extension6", "rod5_0", "rod5_1", "rod6_0", "rod6_1"}
    assert main.joint_names_expr == ["pitch", "roll"]
    assert "display_drive" not in namespace["PARALLEL_TRANSMISSION_KWARGS"]


@pytest.mark.parametrize("kind", ["prismatic", "revolute"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("stiffness", "0"),
        ("stiffness", "-1"),
        ("damping", "-1"),
        ("damping", "nan"),
        ("effort_limit", "0"),
        ("effort_limit", "inf"),
    ],
)
def test_display_drive_export_rejects_invalid_values(helper_ui, kind, field, value):
    helper_ui._display_drive_checkbox.model.set_value(True)
    helper_ui._set_field_text(f"display_drive_{kind}_{field}", value)
    kwargs = dict(
        output_joint_names=["pitch", "roll"],
        display_joint_targets=[
            dict(joint_type=kind, joint_names=["visual"]),
        ],
    )
    with pytest.raises(ValueError):
        helper_ui._display_drive_kwargs(kwargs)


def test_display_drives_cannot_claim_an_effective_output_joint(helper_ui):
    helper_ui._display_drive_checkbox.model.set_value(True)
    with pytest.raises(ValueError, match="overlaps"):
        helper_ui._display_drive_kwargs(
            dict(output_joint_name="pitch", display_joint_targets=[dict(joint_type="revolute", joint_names=["pitch"])])
        )


@pytest.mark.skipif(
    os.environ.get("ISAACLAB_TEST_SCHAEFFLER_LEG_ASSET") != "1",
    reason="Opt-in check of the packaged Schaeffler USD asset.",
)
def test_schaeffler_usd_prismatic_calibration():
    from isaaclab_parallel_transmission.robots.schaeffler_bipedal_leg_right import (
        SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG,
        SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG,
        SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG,
        SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG,
    )

    stage = Usd.Stage.Open(SCHAEFFLER_BIPEDAL_LEG_RIGHT_CFG.spawn.usd_path)
    assert stage is not None
    stage.SetEditTarget(stage.GetSessionLayer())
    prefix = "/schaeffler_bipedal_left"
    for root, joint_name, start, end, sign, length in (
        (
            "right_hip_pitch_rod_cd_link",
            "right_hip_pitch_be2_pres_jnt",
            "right_hip_pitch_be1_link",
            "right_hip_pitch_rod_bc_link",
            1.0,
            0.31000007007632074,
        ),
        (
            "right_hip_pitch_rod_cd_link",
            "right_knee_eb2_pres_jnt",
            "right_knee_eb1_link",
            "right_knee_bc_link",
            -1.0,
            0.30848806594962996,
        ),
        ("right_knee_cd_link", "right_ankle_l_pres_jnt", "right_ankle_4_link", "right_ankle_5_link", -1.0, 0.3),
        ("right_knee_cd_link", "right_ankle_r_pres_jnt", "right_ankle_1_link", "right_ankle_2_link", -1.0, 0.3),
    ):
        kwargs = dict(
            root_link_path=f"{prefix}/{root}",
            joint_names=[joint_name],
            joint_type="prismatic",
            source="linear_length",
            actuator_index=0,
            joint_prim_path=f"{prefix}/joints/{joint_name}",
            reference_line_start_xform=f"{prefix}/{start}",
            reference_line_end_xform=f"{prefix}/{end}",
        )
        joint = UsdPhysics.PrismaticJoint(stage.GetPrimAtPath(kwargs["joint_prim_path"]))
        print(f"{joint_name}: authored physics:axis={joint.GetAxisAttr().Get()!r}")
        if joint.GetAxisAttr().Get() not in ("X", "Y", "Z"):
            with pytest.raises(ValueError, match="physics:axis"):
                ParallelTransmissionUsdCfgGenerator(stage).build_display_joint_target_kwargs(**kwargs)
            # Diagnostic only: the known PhysX X fallback is explicit in an anonymous session layer.
            # No asset/root layer is modified or saved.
            joint.GetAxisAttr().Set("X")
        target = ParallelTransmissionUsdCfgGenerator(stage).build_display_joint_target_kwargs(**kwargs)
        assert target["position_scale"] == sign
        assert target["position_offset"] == pytest.approx(-sign * length, abs=2.0e-6)
    for cfg, working_range in (
        (SCHAEFFLER_BIPEDAL_LEG_RIGHT_HIP_PITCH_CFG, (-0.2, 0.2)),
        (SCHAEFFLER_BIPEDAL_LEG_RIGHT_KNEE_PITCH_CFG, (-0.1, 0.8)),
        (SCHAEFFLER_BIPEDAL_LEG_RIGHT_ANKLE_PITCH_ROLL_CFG, (-0.25, 0.25)),
    ):
        generator = ParallelTransmissionUsdCfgGenerator(stage)
        kwargs = cfg.to_dict()
        dual = "base_anchors" in kwargs
        for target in kwargs["display_joint_targets"]:
            if target["joint_type"] != "prismatic":
                continue
            index = target["actuator_index"] + 5
            generated = generator.build_display_joint_target_kwargs(
                root_link_path=f"{prefix}/{cfg.transmission_root_link}",
                joint_names=target["joint_names"],
                joint_type="prismatic",
                source="linear_length",
                actuator_index=target["actuator_index"],
                joint_prim_path=target["joint_prim_path"],
                reference_line_start_xform=kwargs[f"base_anchor_{index}_xform"] if dual else cfg.actuator_mount_xform,
                reference_line_end_xform=kwargs[f"foot_anchor_{index}_xform"] if dual else cfg.driven_pin_home_xform,
            )
            target.update(position_scale=generated["position_scale"], position_offset=generated["position_offset"])
        if dual:
            kwargs.update(pitch_limit=working_range, roll_limit=working_range)
            generator.validate_dual_linear_display_limits(kwargs)
        else:
            kwargs["output_joint_limit"] = working_range
            generator.validate_linear_linkage_limits(kwargs)
        print("\n".join(generator.display_calibration_summary))
    assert not stage.GetRootLayer().dirty
