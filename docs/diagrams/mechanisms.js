import * as THREE from 'three';

export const colors = {
  frame: 0x667980, link: 0xa5b2b7, metal: 0xcad5d8,
  drive: 0xd99a39, driveDark: 0x976121, output: 0x168580, dark: 0x22363f,
};
const v = (p) => new THREE.Vector3(...p);
const distance = (a, b) => v(a).distanceTo(v(b));
const rotate2 = (p, center, angle) => [
  center[0] + Math.cos(angle) * (p[0] - center[0]) - Math.sin(angle) * (p[1] - center[1]),
  center[1] + Math.sin(angle) * (p[0] - center[0]) + Math.cos(angle) * (p[1] - center[1]), 0,
];

// Schaeffler knee points below are expressed in a rotated 2-D drawing frame, with A at zero.
// Type 2 uses the AGIB wrist's anchor arrangement, enlarged uniformly by 3.4.
// Type 1A and the vertically stacked Type 3 motors are schematic packaging, not CAD.
export function state(type, pitch = 0, roll = 0) {
  if (type === 'type1a') {
    const a = [0.35, -0.1, 0], o = [0, 0, 0];
    const b = rotate2([0.2, 0, 0], o, pitch);
    // The output is the shaft at O; C is a reference point on the same rigid crank.
    const c = rotate2([0.16, 0, 0], o, pitch);
    return { a, o, b, c, length: distance(a, b), closure: Math.abs(distance(b, c) - 0.04) };
  }
  if (type === 'type1b') {
    // schaeffler_bipedal_leg_right.py: _KNEE_A/B/C/P and output_pivot.
    const planar = ([x, , z]) => [-z - 0.06480978429317474, 0.021880529820919037 - x, 0];
    const a = [0, 0, 0];
    const p = planar([0.005853465758264065, 0, -0.35754601657390594]);
    const o = planar([0.021880529820919037, 0, -0.42290978133678436]);
    const b0 = planar([0.11491414718329906, 0, -0.3589349836111069]);
    const c0 = planar([0.06688052974641323, 0, -0.42290978133678436]);
    const c = rotate2(c0, o, pitch);
    const d = distance(p, c), r = distance(p, b0), coupler = distance(b0, c0);
    const along = (r * r - coupler * coupler + d * d) / (2 * d);
    const h2 = r * r - along * along;
    if (h2 <= 0) throw new Error('Illustrative four-bar pose is not reachable.');
    const u = v(c).sub(v(p)).multiplyScalar(1 / d);
    const homeBranch = Math.sign((c0[0] - p[0]) * (b0[1] - p[1]) - (c0[1] - p[1]) * (b0[0] - p[0]));
    const b = v(p).addScaledVector(u, along).addScaledVector(new THREE.Vector3(-u.y, u.x, 0), homeBranch * Math.sqrt(h2)).toArray();
    return { a, p, o, b, c, length: distance(a, b), closure: Math.max(
      Math.abs(distance(p, b) - r), Math.abs(distance(b, c) - coupler), Math.abs(distance(o, c) - distance(o, c0)),
    ) };
  }
  const pivot = [0, 0.075, 0];
  // AGIB: roll first, then pitch, connected through a central cross and two yokes.
  const firstRotation = new THREE.Matrix4().makeRotationZ(roll);
  const rotation = firstRotation.clone().multiply(new THREE.Matrix4().makeRotationX(-pitch));
  const anchors = type === 'type2'
    ? [[-0.068, 0.03121604273700227, 0.04033061710243091], [0.068, 0.03121604273700227, 0.04033061710243091]]
    : [[-0.12, -0.045, 0.10], [0.12, -0.045, 0.10]];
  const feet = anchors.map((p) => v(p).applyMatrix4(rotation).add(v(pivot)).toArray());
  const mounts = type === 'type2'
    ? [[-0.067014, 0.4813, 0.051], [0.067014, 0.4813, 0.051]]
    : [[0, 0.495, 0.035], [0, 0.310, 0.035]];
  const common = { pivot, rotation, firstRotation, anchors, feet, mounts, closure: 0 };
  if (type === 'type2') return { ...common, lengths: feet.map((p, i) => distance(p, mounts[i])) };
  if (type !== 'type3') throw new Error(`Unknown mechanism ${type}`);
  const radius = 0.075, homeAngles = [3.6, -0.45];
  const rods = [], phases = [], crankPins = [];
  for (let i = 0; i < 2; i++) {
    const homePin = v(mounts[i]).add(new THREE.Vector3(radius * Math.cos(homeAngles[i]), radius * Math.sin(homeAngles[i]), 0));
    const rod = homePin.distanceTo(v(anchors[i]).add(v(pivot)));
    const delta = v(feet[i]).sub(v(mounts[i]));
    const lever = Math.hypot(delta.x, delta.y);
    const cosine = (delta.lengthSq() + radius * radius - rod * rod) / (2 * radius * lever);
    if (Math.abs(cosine) >= 1) throw new Error('Illustrative rotary-crank pose is not reachable.');
    const centerPhase = Math.atan2(delta.y, delta.x), offset = Math.acos(cosine);
    const candidates = [centerPhase + offset, centerPhase - offset].map(angle =>
      angle + Math.round((homeAngles[i] - angle) / (2 * Math.PI)) * 2 * Math.PI);
    const phase = candidates.sort((a, b) => Math.abs(a - homeAngles[i]) - Math.abs(b - homeAngles[i]))[0];
    const pin = v(mounts[i]).add(new THREE.Vector3(radius * Math.cos(phase), radius * Math.sin(phase), 0)).toArray();
    rods.push(rod); phases.push(phase); crankPins.push(pin);
  }
  return { ...common, rods, phases, radius, crankPins,
    closure: Math.max(...rods.map((rod, i) => Math.abs(distance(crankPins[i], feet[i]) - rod))) };
}

function material(color, metalness = 0.3) {
  return new THREE.MeshStandardMaterial({ color, roughness: 0.42, metalness });
}
function mesh(group, geometry, color, position = [0, 0, 0]) {
  const result = new THREE.Mesh(geometry, material(color));
  result.position.copy(v(position));
  group.add(result);
  return result;
}
function bar(group, a, b, radius, color, radiusEnd = radius) {
  const delta = v(b).sub(v(a));
  const obj = mesh(group, new THREE.CylinderGeometry(radiusEnd, radius, delta.length(), 24), color);
  obj.position.copy(v(a).add(v(b)).multiplyScalar(0.5));
  obj.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), delta.normalize());
  return obj;
}
function box(group, size, center, color) { return mesh(group, new THREE.BoxGeometry(...size), color, center); }
function joint(group, p, radius = 0.013, color = colors.metal) {
  mesh(group, new THREE.SphereGeometry(radius, 24, 16), color, p);
}
function axle(group, p, axis = [0, 0, 1], radius = 0.027) {
  const d = v(axis).multiplyScalar(0.035);
  bar(group, v(p).sub(d).toArray(), v(p).add(d).toArray(), radius, colors.dark);
  const cap = v(p).addScaledVector(v(axis), 0.039).toArray();
  bar(group, cap, v(cap).addScaledVector(v(axis), 0.003).toArray(), radius * 0.67, colors.metal);
}
function link(group, a, b, width, color) {
  const delta = v(b).sub(v(a));
  const obj = box(group, [width, delta.length(), 0.022], v(a).add(v(b)).multiplyScalar(0.5).toArray(), color);
  obj.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), delta.normalize());
  [a, b].forEach((p) => bar(group, [p[0], p[1], p[2] - 0.011], [p[0], p[1], p[2] + 0.014], width * 0.55, color));
}
function actuator(group, a, b, scale = 1) {
  const delta = v(b).sub(v(a));
  const at = (t) => v(a).addScaledVector(delta, t).toArray();
  bar(group, a, at(0.12), 0.010 * scale, colors.metal);
  bar(group, at(0.08), at(0.64), 0.024 * scale, colors.drive);
  bar(group, at(0.06), at(0.12), 0.028 * scale, colors.driveDark);
  bar(group, at(0.60), at(0.67), 0.028 * scale, colors.driveDark);
  bar(group, at(0.64), b, 0.010 * scale, colors.metal);
  [a, b].forEach((p) => joint(group, p, 0.018 * scale));
}
function curvedArrow(group, center, radius, start, end, color, plane = 'xy') {
  const points = [];
  for (let i = 0; i <= 42; i++) {
    const angle = start + (end - start) * i / 42;
    const p = plane === 'xy' ? [Math.cos(angle) * radius, Math.sin(angle) * radius, 0]
      : [0, Math.cos(angle) * radius, Math.sin(angle) * radius];
    points.push(v(center).add(v(p)));
  }
  const curve = new THREE.CatmullRomCurve3(points);
  mesh(group, new THREE.TubeGeometry(curve, 42, 0.0024, 8, false), color);
  const tip = mesh(group, new THREE.ConeGeometry(0.008, 0.018, 16), color);
  tip.position.copy(points.at(-1));
  tip.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), points.at(-1).clone().sub(points.at(-2)).normalize());
}
function ground(group, width, floor, centerX = 0) {
  box(group, [width, 0.024, 0.145], [centerX, floor, -0.025], colors.frame);
  for (const side of [-1, 1]) {
    const bolt = [centerX + side * (width / 2 - 0.03), floor + 0.017, 0.025];
    bar(group, bolt, [bolt[0], bolt[1] + 0.008, bolt[2]], 0.006, colors.metal);
  }
}
function support(group, p, floor) {
  box(group, [0.039, p[1] - floor, 0.054], [p[0], (p[1] + floor) / 2, -0.043], colors.frame);
  axle(group, p);
}

export function createMechanism(type, pitch = 0, roll = 0) {
  const group = new THREE.Group();
  const s = state(type, pitch, roll);
  if (type === 'type1a' || type === 'type1b') {
    if (type === 'type1a') {
      ground(group, 0.47, -0.137, 0.17);
      support(group, s.a, -0.137); support(group, s.o, -0.137);
      // One driven crank and a coaxial output flange: no free-ended second bar.
      link(group, s.o, s.b, 0.038, colors.output);
    } else {
      // The ground is one fixed support, not a fourth moving rigid bar.
      box(group, [0.413, 0.046, 0.040], [0.18, 0.040, -0.045], colors.frame);
      for (const p of [s.a, s.p, s.o]) {
        box(group, [0.026, 0.060, 0.048], [p[0], 0.025, -0.024], colors.frame);
        axle(group, p, [0, 0, 1], 0.017);
      }
      link(group, s.p, s.b, 0.022, colors.link);
      link(group, [s.b[0], s.b[1], 0.020], [s.c[0], s.c[1], 0.020], 0.020, colors.link);
      link(group, s.o, s.c, 0.025, colors.output);
      axle(group, [s.c[0], s.c[1], 0.015], [0, 0, 1], 0.013);
    }
    actuator(group, [s.a[0], s.a[1], 0.039], [s.b[0], s.b[1], 0.039], type === 'type1a' ? 1 : 0.66);
    bar(group, s.a, [s.a[0], s.a[1], 0.039], 0.010, colors.metal);
    bar(group, s.b, [s.b[0], s.b[1], 0.039], 0.011, colors.metal);
    const front = [s.o[0], s.o[1], 0.067];
    bar(group, s.o, front, 0.020, colors.metal);
    bar(group, front, [front[0], front[1], 0.077], type === 'type1a' ? 0.039 : 0.018, colors.output);
    for (let i = 0; i < 4; i++) {
      const r = type === 'type1a' ? 0.026 : 0.011, angle = i * Math.PI / 2;
      const p = [front[0] + r * Math.cos(angle), front[1] + r * Math.sin(angle), 0.078];
      bar(group, p, [p[0], p[1], 0.081], 0.0035, colors.metal);
    }
    curvedArrow(group, [s.o[0], s.o[1], 0.087], type === 'type1a' ? 0.058 : 0.030,
      0.2, 2.6, colors.output);
    return { group, state: s };
  }

  // Continuous base -> fixed yoke -> cross -> output yoke -> output plate.
  const baseHeight = type === 'type2' ? 0.4813 : 0.60;
  const stemZ = type === 'type2' ? 0 : -0.065;
  box(group, [type === 'type2' ? 0.235 : 0.21, 0.028, 0.14], [0, baseHeight + 0.025, stemZ], colors.frame);
  box(group, [0.030, baseHeight - s.pivot[1] - 0.059, 0.031],
    [0, (baseHeight + s.pivot[1] + 0.059) / 2, stemZ], colors.frame);
  for (const side of [-1, 1]) {
    const p = [side * 0.081, baseHeight + 0.042, stemZ];
    bar(group, p, [p[0], p[1] + 0.007, p[2]], 0.007, colors.metal);
  }
  const fixedYoke = new THREE.Group(); fixedYoke.name = 'fixed-yoke'; fixedYoke.position.copy(v(s.pivot));
  box(fixedYoke, [0.030, 0.020, 0.108 + Math.abs(stemZ)], [0, 0.065, stemZ / 2], colors.frame);
  for (const side of [-1, 1]) {
    box(fixedYoke, [0.027, 0.064, 0.014], [0, 0.028, side * 0.044], colors.frame);
    bar(fixedYoke, [0, 0, side * 0.036], [0, 0, side * 0.054], 0.017, colors.dark);
  }
  group.add(fixedYoke);
  const cross = new THREE.Group(); cross.name = 'central-cross';
  cross.position.copy(v(s.pivot)); cross.quaternion.setFromRotationMatrix(s.firstRotation);
  box(cross, [0.024, 0.026, 0.024], [0, 0, 0], colors.metal);
  bar(cross, [-0.052, 0, 0], [0.052, 0, 0], 0.011, colors.metal);
  bar(cross, [0, 0, -0.046], [0, 0, 0.046], 0.011, colors.metal);
  group.add(cross);
  const platform = new THREE.Group();
  platform.name = 'output-yoke-and-plate';
  platform.position.copy(v(s.pivot)); platform.quaternion.setFromRotationMatrix(s.rotation);
  for (const side of [-1, 1]) {
    box(platform, [0.015, 0.080, 0.027], [side * 0.050, -0.034, 0], colors.output);
    bar(platform, [side * 0.043, 0, 0], [side * 0.060, 0, 0], 0.017, colors.dark);
  }
  box(platform, [0.118, 0.020, 0.030], [0, -0.076, 0], colors.output);
  box(platform, [type === 'type2' ? 0.215 : 0.33, 0.020, type === 'type2' ? 0.15 : 0.22],
    [0, -0.096, type === 'type2' ? 0.023 : 0.038], colors.output);
  for (const p of s.anchors) {
    box(platform, [0.018, p[1] + 0.086, 0.029], [p[0], (p[1] - 0.086) / 2, p[2]], colors.output);
    joint(platform, p, 0.013, colors.metal);
  }
  group.add(platform);
  for (let i = 0; i < 2; i++) {
    if (type === 'type2') {
      const mount = s.mounts[i];
      box(group, [0.025, 0.038, 0.028], [mount[0], mount[1] + 0.009, mount[2]], colors.frame);
      actuator(group, mount, s.feet[i], 0.66);
    } else {
      const mount = s.mounts[i];
      box(group, [0.064, 0.090, 0.026], [0, mount[1], -0.057], colors.frame);
      bar(group, [0, mount[1], mount[2] - 0.085], [0, mount[1], mount[2] - 0.012], 0.070, colors.drive);
      bar(group, [0, mount[1], mount[2] - 0.025], [0, mount[1], mount[2] - 0.009], 0.076, colors.driveDark);
      bar(group, [0, mount[1], mount[2] - 0.008], [0, mount[1], mount[2] - 0.004], 0.062, colors.metal);
      link(group, mount, s.crankPins[i], 0.023, colors.drive);
      joint(group, mount, 0.015, colors.dark);
      bar(group, s.crankPins[i], s.feet[i], 0.009, colors.link);
      joint(group, s.crankPins[i], 0.015);
      joint(group, s.feet[i], 0.013);
      curvedArrow(group, [0, mount[1], mount[2] + 0.027], 0.055, i === 0 ? 0.4 : 2.0,
        i === 0 ? 2.4 : 4.0, colors.driveDark);
    }
  }
  curvedArrow(group, [type === 'type2' ? 0.16 : 0.205, -0.01, 0.018], 0.048, -0.4, 0.8, colors.output, 'yz');
  curvedArrow(group, [0, -0.02, type === 'type2' ? 0.16 : 0.22], 0.050, 0.2, 1.2, colors.output);
  return { group, state: s };
}

export function validateMechanisms() {
  const records = [];
  for (const type of ['type1a', 'type1b', 'type2', 'type3']) {
    let maxClosure = 0, minLength = Infinity, maxLength = 0, count = 0;
    const rollSteps = type.startsWith('type1') ? [0] : Array.from({ length: 13 }, (_, i) => (i - 6) * 0.015);
    for (let i = 0; i <= 24; i++) {
      const pitch = (i - 12) * 0.01;
      for (const roll of rollSteps) {
        const result = state(type, pitch, roll);
        maxClosure = Math.max(maxClosure, result.closure);
        const lengths = result.lengths || result.rods || [result.length];
        minLength = Math.min(minLength, ...lengths); maxLength = Math.max(maxLength, ...lengths);
        count++;
      }
    }
    if (maxClosure > 1e-10 || minLength <= 0) throw new Error(`${type}: geometry check failed.`);
    if (type === 'type2' || type === 'type3') {
      const model = createMechanism(type);
      for (const name of ['fixed-yoke', 'central-cross', 'output-yoke-and-plate']) {
        if (!model.group.getObjectByName(name)) throw new Error(`${type}: missing central joint component ${name}.`);
      }
      if (type === 'type3' && model.state.mounts[0][1] - model.state.mounts[1][1] <= 2 * 0.076) {
        throw new Error('Type 3 motor housings overlap vertically.');
      }
    }
    records.push({ mechanism: type, poses: count, maximumClosureErrorMetres: maxClosure,
      minimumLengthMetres: minLength, maximumLengthMetres: maxLength });
  }
  return records;
}
