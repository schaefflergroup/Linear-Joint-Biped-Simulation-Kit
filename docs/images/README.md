# Mechanism illustrations

Use these figures with the [point definitions](../../README.md#point-definitions)
and [interactive viewer](../diagrams/README.md). They are schematics; configure
your robot from its USD geometry.

| Image | Content |
| --- | --- |
| [mechanisms.png](mechanisms.png) | Overview of all four mechanisms. |
| [type1a-points.png](type1a-points.png) | Bell-crank points A, B, C and O. |
| [type1b-points.png](type1b-points.png) | Four-bar points A, B, C, O and input pivot P. |
| [type2-points.png](type2-points.png) | Dual linear drives A5-B5 and A6-B6. |
| [type3-points.png](type3-points.png) | Dual rotary drives M5-C5-B5 and M6-C6-B6. |
| [torque-flow.png](torque-flow.png) | Commands, transmission effort, PhysX and state feedback. |

To update a linkage figure, open the viewer, select the mechanism and click
**Reference pose**. Capture `#geometry-figure` with your browser's DevTools.
Use the same viewport size for all four figures.

The viewer's [mechanisms.js](../diagrams/mechanisms.js) defines the schematic
geometry; [diagrams.js](../diagrams/diagrams.js) renders it and positions labels.
Three.js is distributed under its [MIT license](../diagrams/vendor/LICENSE.three.txt).
