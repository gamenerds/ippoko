// The avatar page. The Swift side (AvatarView.swift) drives it through `window.avatar` and listens on the `avatar` message handler.
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { Performer } from './performer.js';

const FPS = 30;
const FADE_MS = 280;
const FIELD_OF_VIEW = 16;

const stage = document.getElementById('stage');
const previous = document.getElementById('previous');
const renderer = new THREE.WebGLRenderer({ canvas: stage, alpha: true, antialias: true, powerPreference: 'low-power' });
renderer.setPixelRatio(Math.max(2, window.devicePixelRatio)); // 2x also on a 1x display, where the thin hair strands need it

const scene = new THREE.Scene();
const key = new THREE.DirectionalLight(0xffffff, 2.3);
key.position.set(0.5, 1, 1.6);
scene.add(key, new THREE.AmbientLight(0xffffff, 0.55));
const camera = new THREE.PerspectiveCamera(FIELD_OF_VIEW, 1, 0.1, 20);
const gaze = new THREE.Object3D();
scene.add(gaze);

const performer = new Performer();
let vrm = null;
let latestLoad = 0;
let framing = null;
let holdUntil = 0; // the pose holds still while outfits cross-fade, so the face doesn't ghost

const tell = (message) => window.webkit?.messageHandlers?.avatar?.postMessage(message);

// Vertical metres shown above and below the head bone, so every outfit of a character keeps the same face position.
function frame() {
  const { clientWidth: width, clientHeight: height } = document.documentElement;
  renderer.setSize(width, height, false);
  if (!framing) return;
  const { above, below, head } = framing;
  const distance = (above + below) / 2 / Math.tan(THREE.MathUtils.degToRad(FIELD_OF_VIEW / 2));
  const y = head.y + (above - below) / 2;
  camera.aspect = width / height;
  camera.position.set(head.x, y, head.z + distance);
  camera.lookAt(head.x, y, head.z);
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', frame);

async function load(url) {
  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  const loaded = (await loader.loadAsync(url)).userData.vrm;
  if (!loaded) throw new Error('not a VRM file');
  VRMUtils.rotateVRM0(loaded);
  VRMUtils.combineSkeletons(loaded.scene);
  loaded.scene.traverse((node) => { node.frustumCulled = false; });
  if (loaded.lookAt) loaded.lookAt.target = gaze;
  return loaded;
}

function keepLastFrame() {
  previous.width = stage.width;
  previous.height = stage.height;
  renderer.render(scene, camera); // the drawing buffer is only readable right after a render
  previous.getContext('2d').drawImage(stage, 0, 0);
  previous.getAnimations().forEach((a) => a.cancel());
  previous.style.opacity = 1;
  holdUntil = performance.now() + FADE_MS;
}

function fadeLastFrame() {
  previous.style.opacity = 0;
  holdUntil = performance.now() + FADE_MS;
  previous.animate([{ opacity: 1 }, { opacity: 0 }], { duration: FADE_MS, easing: 'ease-in-out' });
}

// Shaders and textures are made ready while the old outfit is still moving, so the swap itself doesn't stutter.
async function prepare(model) {
  await renderer.compileAsync(model, camera, scene);
  const textures = new Set();
  model.traverse((node) => [node.material ?? []].flat().forEach((material) => {
    for (const value of [...Object.values(material), ...Object.values(material.uniforms ?? {}).map((u) => u.value)]) {
      if (value?.isTexture) textures.add(value);
    }
  }));
  let uploaded = 0;
  for (const texture of textures) {
    renderer.initTexture(texture);
    if (vrm && ++uploaded % 6 === 0) await new Promise(requestAnimationFrame);
  }
}

// Shows one finished outfit. The pose lives in `performer`, so the new model picks it up mid-motion.
async function show(id, url, { above, below }) {
  const request = ++latestLoad;
  try {
    const next = await load(url);
    await prepare(next.scene);
    if (request !== latestLoad) return VRMUtils.deepDispose(next.scene);
    const head = next.humanoid.getRawBoneNode('head').getWorldPosition(new THREE.Vector3());
    performer.apply(next, gaze, head, 0);
    next.update(0);
    next.springBoneManager?.reset();
    for (let i = 0; i < 20; i++) next.update(1 / FPS);
    const swapping = vrm !== null;
    if (swapping) {
      keepLastFrame();
      scene.remove(vrm.scene);
      VRMUtils.deepDispose(vrm.scene);
    }
    vrm = next;
    scene.add(vrm.scene);
    framing = { above, below, head };
    frame();
    renderer.render(scene, camera);
    if (swapping) requestAnimationFrame(fadeLastFrame);
    tell({ type: 'shown', id });
  } catch (error) {
    if (request === latestLoad) tell({ type: 'failed', id, reason: String(error) });
  }
}

let last = performance.now();
function tick(now) {
  requestAnimationFrame(tick);
  const elapsed = now - last;
  if (elapsed < 1000 / FPS - 4) return;
  last = now;
  if (!vrm) return;
  const delta = Math.min(elapsed / 1000, 0.1);
  if (now >= holdUntil) performer.apply(vrm, gaze, framing.head, delta);
  vrm.update(delta);
  renderer.render(scene, camera);
}
requestAnimationFrame(tick);

window.avatar = {
  show,
  setActivity: (activity) => performer.setActivity(activity),
  speak: (frames, frameRate, delay) => performer.speak(frames, frameRate, delay),
  pause: () => performer.pause(),
  resume: () => performer.resume(),
  hush: () => performer.hush(),
  // Read by the native render check.
  inspect: () => ({ ...performer.inspect(), headOnScreen: vrm && screenPosition('head') }),
};

function screenPosition(bone) {
  const p = vrm.humanoid.getRawBoneNode(bone).getWorldPosition(new THREE.Vector3()).project(camera);
  return [(p.x + 1) / 2, (1 - p.y) / 2];
}

frame();
tell({ type: 'ready' });
