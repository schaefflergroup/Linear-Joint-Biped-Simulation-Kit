# Schaeffler 跑步参考动作

[English](README.md) | **简体中文**

JSON 清单为 `schaeffler_bipedal_leg_run.npz` 中的关节列建立映射，并以 50 Hz 选取帧 `64:155`，
供 AMP 和[动作回放](../README_zh-CN.md#replay-the-reference-motion)使用。

重置和回放时，`root_height_offset: 0.17` 会将根部抬高 0.17 m，使双脚保持在地面上方。
如果更换动作片段、关节帧或足部几何，请相应调整此偏移量。加载器不会修改录制数据。
