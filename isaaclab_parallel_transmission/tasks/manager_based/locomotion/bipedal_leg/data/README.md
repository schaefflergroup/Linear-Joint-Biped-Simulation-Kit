# Schaeffler running reference

**English** | [简体中文](README_zh-CN.md)

The JSON manifest maps the joint columns in `schaeffler_bipedal_leg_run.npz`
and selects frames `64:155` at 50 Hz for AMP and [motion replay](../README.md#replay-the-reference-motion).

For resets and replay, `root_height_offset: 0.17` raises the root by 0.17 m
to keep the feet above the ground. Adjust this offset if you change the clip,
joint frames or foot geometry. The loader leaves the recording unchanged.
