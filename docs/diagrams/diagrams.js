import * as THREE from 'three';
import { createMechanism, state } from './mechanisms.js';

const palette = { ink: '#22363f', drive: '#b47b23', output: '#168580' };
const byId = (id) => document.getElementById(id);
const radians = (degrees) => degrees * Math.PI / 180;

function rendererFor(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor('#ffffff');
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  return renderer;
}

const pointSlots = {
  type1b: [
    ['a', 'A', 'Actuator mount', 'Fixed', 54, 180, 'right'],
    ['p', 'P', 'Input pivot', 'Fixed', 715, 15, 'bottom'],
    ['o', 'O', 'Output pivot', 'Fixed · output axis', 1120, 148, 'left'],
    ['b', 'B', 'Driven pin', 'Moving · actuator end', 725, 410, 'top'],
    ['c', 'C', 'Output pin', 'Moving · coupler end', 1120, 356, 'left'],
  ],
  type1a: [
    ['a', 'A', 'Actuator mount', 'Fixed', 1090, 343, 'left'],
    ['o', 'O', 'Output pivot', 'Fixed · shared axis', 60, 180, 'right'],
    ['b', 'B', 'Driven pin', 'Moving · actuator end', 925, 25, 'bottom'],
    ['c', 'C', 'Output reference', 'Moving · same crank', 290, 15, 'right'],
  ],
  type2: [
    ['mounts', 'A5', 'Base anchor', 'Fixed · drive 5', 198, 36, 'right', 0],
    ['mounts', 'A6', 'Base anchor', 'Fixed · drive 6', 982, 52, 'left', 1],
    ['feet', 'B5', 'Output anchor', 'Moving · drive 5', 198, 322, 'right', 0],
    ['feet', 'B6', 'Output anchor', 'Moving · drive 6', 982, 338, 'left', 1],
  ],
  type3: [
    ['mounts', 'M5', 'Motor center', 'Fixed · drive 5', 198, 18, 'right', 0],
    ['crankPins', 'C5', 'Crank pin', 'Moving · drive 5', 198, 153, 'right', 0],
    ['feet', 'B5', 'Output anchor', 'Moving · drive 5', 198, 350, 'right', 0],
    ['mounts', 'M6', 'Motor center', 'Fixed · drive 6', 982, 90, 'left', 1],
    ['crankPins', 'C6', 'Crank pin', 'Moving · drive 6', 982, 225, 'left', 1],
    ['feet', 'B6', 'Output anchor', 'Moving · drive 6', 982, 376, 'left', 1],
  ],
};

function pointLabels(type, state, camera) {
  const overlay = byId('point-overlay');
  const viewWidth = overlay.viewBox.baseVal.width;
  const leaders = [], labels = [];
  for (const [key, letter, title, motion, x, y, side, branch] of pointSlots[type]) {
    const front = key === 'o' ? 0.079 : (key === 'c' ? 0.045 : 0.055);
    const point = branch === undefined ? [state[key][0], state[key][1], front] : state[key][branch];
    const projected = new THREE.Vector3(...point).project(camera);
    const px = (projected.x + 1) * viewWidth / 2, py = (1 - projected.y) * 255;
    const width = 260, height = 76;
    const end = { left: [x, y + height / 2], right: [x + width, y + height / 2],
      top: [x + width / 2, y], bottom: [x + width / 2, y + height] }[side];
    const color = { b: palette.drive, crankPins: palette.drive, c: palette.output, feet: palette.output }[key] || palette.ink;
    if (viewWidth < 1440) {
      end[0] = branch === 0 ? 94 : viewWidth - 94;
      labels.push(`<g><circle cx="${end[0]}" cy="${end[1]}" r="26" fill="${color}"/>
        <text x="${end[0]}" y="${end[1]}" class="point-name">${letter}</text>
        <text x="${end[0]}" y="${end[1] + 54}" text-anchor="middle" class="point-title">${title}</text></g>`);
    } else {
      labels.push(`<g><rect x="${x}" y="${y}" width="${width}" height="${height}" rx="8" fill="white" stroke="#d9e3e0"/>
        <circle cx="${x + 29}" cy="${y + 30}" r="19" fill="${color}"/>
        <text x="${x + 29}" y="${y + 29}" class="point-name">${letter}</text>
        <text x="${x + 58}" y="${y + 30}" class="point-title">${title}</text>
        <text x="${x + 58}" y="${y + 55}" class="point-state">${motion}</text></g>`);
    }
    leaders.push(`<path d="M ${px} ${py} L ${end[0]} ${end[1]}" fill="none" stroke="${color}" stroke-width="1.8"/>
      <circle data-point="${letter}" cx="${px}" cy="${py}" r="5.5" fill="white" stroke="${color}" stroke-width="2.5"/>`);
  }
  overlay.innerHTML = leaders.join('') + labels.join('');
  overlay.setAttribute('aria-label', pointSlots[type].map(
    ([, letter, title, motion]) => `${letter}: ${title}, ${motion}.`
  ).join(' '));
}

function setupGeometry() {
  const canvas = byId('geometry-canvas'), renderer = rendererFor(canvas);
  const output = byId('angle'), roll = byId('roll');
  const homePhases = state('type3').phases;
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x7d9398, 2.4));
  const light = new THREE.DirectionalLight(0xffffff, 3.0);
  light.position.set(-0.6, 0.8, 1.4); scene.add(light);
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.01, 10);
  let mechanism;
  function draw() {
    const type = byId('mechanism').value, angle = Number(output.value), tilt = Number(roll.value);
    if (mechanism) {
      scene.remove(mechanism.group);
      mechanism.group.traverse((object) => {
        object.geometry?.dispose();
        if (object.material) object.material.dispose();
      });
    }
    mechanism = createMechanism(type, radians(angle), radians(tilt));
    scene.add(mechanism.group);
    renderer.setSize(canvas.clientWidth, canvas.clientHeight, false);
    renderer.render(scene, camera);
    pointLabels(type, mechanism.state, camera);
    byId('angle-value').textContent = `${angle.toFixed(1)}°`;
    byId('roll-value').textContent = `${tilt.toFixed(1)}°`;
    const pose = angle === 0 && tilt === 0 ? 'Reference pose' : 'Current pose';
    byId('pose-caption').textContent = type.startsWith('type1')
      ? `${pose} · q = ${angle.toFixed(1)}°`
      : `${pose} · Pitch ${angle.toFixed(1)}° · Roll ${tilt.toFixed(1)}°`;
    const { length, lengths, phases } = mechanism.state;
    if (lengths) {
      byId('length-value').textContent = lengths.map((value, index) =>
        `A${5 + index}–B${5 + index} = ${(value * 1000).toFixed(2)} mm`).join(' · ');
    } else if (phases) {
      byId('length-value').textContent = phases.map((phase, index) =>
        `Crank ${5 + index} = ${((phase - homePhases[index]) * 180 / Math.PI).toFixed(1)}°`).join(' · ');
    } else {
      byId('length-value').textContent = `AB = ${(length * 1000).toFixed(2)} mm`;
    }
  }

  function fitGeometry() {
    const viewWidth = !roll.parentElement.hidden && canvas.clientWidth < 800 ? 640 : 1440;
    byId('geometry-stage').style.aspectRatio = `${viewWidth} / 510`;
    byId('point-overlay').setAttribute('viewBox', `0 0 ${viewWidth} 510`);
    camera.right = camera.top * viewWidth / 510;
    camera.left = -camera.right;
    camera.updateProjectionMatrix();
    draw();
  }

  function resetPose() {
    const type = byId('mechanism').value, paired = !type.startsWith('type1');
    byId('angle-label').textContent = paired ? 'Pitch' : 'Output angle';
    roll.parentElement.hidden = !paired;
    [output.min, output.max] = paired ? [-6, 6] : (type === 'type1a' ? [-10, 30] : [-20, 20]);
    output.value = roll.value = 0;
    camera.top = { type1a: 0.155, type1b: 0.385 * 510 / 1440, type2: 0.355, type3: 0.435 }[type];
    camera.bottom = -camera.top;
    if (paired) {
      const linear = type === 'type2';
      const center = linear ? 0.23 : 0.28;
      camera.position.set(0.5, center + 0.3, 1.25);
      camera.lookAt(0, center, 0.035);
      byId('geometry-title').textContent = linear ? 'Type 2 · Dual linear' : 'Type 3 · Dual rotary crank';
      byId('members').textContent = linear
        ? 'A5–B5 and A6–B6 are variable-length drives acting on the same output.'
        : 'M5–C5 and M6–C6 are the cranks. C5–B5 and C6–B6 are fixed-length rods.';
      byId('geometry-note').textContent = linear
        ? 'AGIB X1 wrist schematic enlarged 3.4 times. Lengths describe the drawing, not the physical wrist.'
        : 'Schematic stacked motors. Crank angles are measured from the reference pose.';
      byId('point-frames').textContent = (linear
        ? 'A5 and A6 are fixed in the root frame. '
        : 'M5 and M6 are fixed in the root frame. C5 and C6 rotate about those centers. ')
        + 'B5 and B6 are specified in the output-link frame and move with pitch and roll. The numbers identify drives, not axes.';
    } else {
      camera.position.set(0.165, 0.065, 1.2);
      camera.lookAt(0.185, -0.023, 0);
      byId('geometry-title').textContent = type === 'type1b' ? 'Type 1B · A / B / C / P / O' : 'Type 1A · A / B / C / O';
      byId('members').textContent = type === 'type1b'
        ? 'AB drive · PB input rocker · BC coupler · CO output rocker · OP fixed ground'
        : 'AB drive · OB and OC belong to one rigid crank · O is the shared input/output pivot';
      byId('geometry-note').textContent = type === 'type1b'
        ? 'Schaeffler knee reference geometry in a drawing frame. “Fixed” means fixed to the transmission root link.'
        : 'Schematic bell-crank. No separate P parameter; C is a reference on the same rigid crank, not another free link.';
      byId('point-frames').textContent = 'Enter Type 1 points in metres in the transmission-root zero frame. A, O and the Type 1B pivot P are fixed. Configure B and C at the physical output-joint zero pose.';
    }
    camera.updateMatrixWorld();
    fitGeometry();
  }
  output.addEventListener('input', draw);
  roll.addEventListener('input', draw);
  byId('mechanism').addEventListener('change', resetPose);
  byId('reset').addEventListener('click', resetPose);
  window.addEventListener('resize', fitGeometry);
  resetPose();
}

try {
  setupGeometry();
  document.documentElement.dataset.ready = 'true';
} catch (error) {
  byId('viewer-error').hidden = false;
  byId('viewer-error').textContent = `The diagrams could not start: ${error.message}. Serve this folder over localhost and use a browser with WebGL 2 support. Static figures are available in docs/images.`;
  console.error(error);
}
