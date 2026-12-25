# 连杆机构几何查看器

[English](README.md) | **简体中文**

在浏览器中查看四种连杆机构，并观察驱动器与输出关节如何运动。查看器使用示意几何，可独立于 Isaac Sim 运行。

<a id="open-the-viewer"></a>
## 打开查看器

在仓库根目录运行：

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory docs/diagrams
```

在支持 WebGL 2 的浏览器中打开 <http://127.0.0.1:8000/>。Three.js 已随项目本地打包。
按 **Ctrl+C** 停止服务器。

| 机构 | 调节项 | 显示值 |
| --- | --- | --- |
| Type 1A：转角杠杆 | 输出角度，-10° 至 30° | 执行器长度 AB |
| Type 1B：四杆机构 | 输出角度，-20° 至 20° | 执行器长度 AB |
| Type 2：双线性驱动 | 俯仰 ±6°，横滚 ±5° | 两个执行器长度 |
| Type 3：双旋转驱动 | 俯仰 ±6°，横滚 ±5° | 两个曲柄角度 |

选择 **Reference pose** 可返回零位姿。滑块范围仅用于示意图。请在[配置字段](../../README_zh-CN.md#point-definitions)
中使用机器人自身的几何和限位。运行时角度使用弧度。

## 力矩如何传到机器人

![力矩和状态流向](../images/torque-flow.png)

查看器只显示几何。在 Isaac Lab 中，[控制器](../actuators/drive_feedback_zh-CN.md)
设置驱动器力或转矩。执行器根据当前连杆几何将驱动力映射为关节转矩。PhysX 推进机器人状态，
并返回下一步状态。

请参阅[基准测试说明](../benchmarks/README_zh-CN.md)测量执行器开销；图示资源维护说明目前仅提供[英文版](../images/README.md)。
