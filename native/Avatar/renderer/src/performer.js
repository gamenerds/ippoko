// What the character does, independent of which outfit is loaded: an activity picks a target pose and the pose eases
// towards it, with blinks, breathing, glances, nods and playback-driven lips on top. Angles are radians.

// pitch + looks down, yaw + turns to the viewer's right, roll + tilts; lean + towards the viewer; smile/lids are 0...1.
const REST = { pitch: 0, yaw: 0, roll: 0, lean: 0, smile: 0.12, lids: 0, gazeX: 0, gazeY: 0, energy: 1, nod: 0 };
export const ACTIVITIES = {
  idle: { ...REST },
  attentive: { ...REST, pitch: 0.02, roll: 0.07, lean: 0.04, smile: 0.25, energy: 0.7 },
  hearing: { ...REST, pitch: 0.05, yaw: -0.07, roll: 0.18, lean: 0.12, smile: 0.35, energy: 0.45, nod: 1 },
  thinking: { ...REST, pitch: -0.07, yaw: 0.14, roll: -0.06, smile: 0, gazeX: 0.5, gazeY: 0.45, energy: 0.6 },
  speaking: { ...REST, lean: 0.03, smile: 0.2, energy: 1.5 },
  resting: { ...REST, pitch: 0.08, smile: 0.05, lids: 0.25, energy: 0.5 },
};
const EASE_PER_SECOND = 5;
const NOD_SECONDS = 0.75;
const NOD_ANGLE = 0.11;
const BLINK_SECONDS = 0.16;
const ARM_ANGLE = 1.28;

const between = (low, high) => low + Math.random() * (high - low);
const clock = () => performance.now() / 1000;
const clamp01 = (x) => Math.min(1, Math.max(0, x));

export class Performer {
  activity = 'idle';
  pose = { ...REST };
  time = 0;
  blinkAt = 1.5;
  glanceAt = 5;
  glance = { x: 0, y: 0, until: 0 };
  nodAt = Infinity;
  clips = [];
  pausedAt = null;
  mouth = { open: 0, bright: 0 };
  lids = 0;
  nodding = 0;

  setActivity(activity) {
    if (!ACTIVITIES[activity] || activity === this.activity) return;
    this.activity = activity;
    this.nodAt = ACTIVITIES[activity].nod ? this.time + 0.35 : Infinity;
  }

  // frames is [open, bright, open, bright, ...] for a clip that starts playing `delay` seconds from now. While paused,
  // the clip's times are on the clock as it stood at the pause, so a negative delay means it starts right at the pause.
  speak(frames, frameRate, delay) {
    const start = clock() + delay;
    this.clips = this.clips.filter((clip) => clip.end > (this.pausedAt ?? clock()));
    this.clips.push({ frames, frameRate, start, end: start + frames.length / 2 / frameRate });
  }

  // Playback stopped mid-clip (the audio output changed): the mouth closes until it resumes.
  pause() { this.pausedAt ??= clock(); }

  // Everything still to be heard at the pause is heard that much later.
  resume() {
    if (this.pausedAt === null) return;
    const shift = clock() - this.pausedAt;
    for (const clip of this.clips) {
      if (clip.end <= this.pausedAt) continue;
      clip.start += shift;
      clip.end += shift;
    }
    this.pausedAt = null;
  }

  hush() {
    this.clips = [];
    this.pausedAt = null;
  }

  inspect() { return { activity: this.activity, mouth: this.mouth.open, roll: this.pose.roll, nod: this.nodding, lids: this.lids }; }

  apply(vrm, gaze, head, delta) {
    this.time += delta;
    const ease = 1 - Math.exp(-EASE_PER_SECOND * delta);
    for (const k in this.pose) this.pose[k] += (ACTIVITIES[this.activity][k] - this.pose[k]) * ease;
    this.#updateMouth(delta);
    this.#updateGlance();
    this.lids = Math.max(this.pose.lids, this.#blink());
    this.nodding = this.#nod();
    this.#moveBones(vrm);
    this.#setFace(vrm);
    gaze.position.set(head.x + this.glance.x + this.pose.gazeX, head.y + 0.05 + this.glance.y + this.pose.gazeY, head.z + 2);
  }

  #updateMouth(delta) {
    const now = clock();
    const clip = this.pausedAt === null && this.clips.find((c) => now >= c.start && now < c.end);
    let open = 0, bright = this.mouth.bright;
    if (clip) {
      const i = 2 * Math.min(clip.frames.length / 2 - 1, Math.floor((now - clip.start) * clip.frameRate));
      open = clip.frames[i];
      bright = clip.frames[i + 1];
    }
    this.mouth.open += (open - this.mouth.open) * (1 - Math.exp(-(open > this.mouth.open ? 34 : 20) * delta));
    this.mouth.bright += (bright - this.mouth.bright) * (1 - Math.exp(-18 * delta));
    if (!clip && this.mouth.open < 0.01) this.mouth.open = 0;
  }

  #updateGlance() {
    if (this.time > this.glanceAt) {
      const wander = this.activity === 'idle' || this.activity === 'resting' ? 0.5 : 0.07;
      this.glance = { x: between(-wander, wander), y: between(-wander, wander) / 2, until: this.time + between(0.6, 1.6) };
      this.glanceAt = this.time + between(4, 9);
    }
    if (this.time > this.glance.until) this.glance = { x: 0, y: 0, until: Infinity };
  }

  #blink() {
    const t = (this.time - this.blinkAt) / BLINK_SECONDS;
    if (t < 0) return 0;
    if (t < 1) return Math.sin(Math.PI * t);
    this.blinkAt = this.time + (Math.random() < 0.15 ? 0.12 : between(2.2, 5.5));
    return 0;
  }

  // One or two dips, then a pause, for as long as someone is talking to the character.
  #nod() {
    const t = (this.time - this.nodAt) / NOD_SECONDS;
    if (t < 0) return 0;
    if (t < 1) return Math.sin(Math.PI * t) ** 2 * NOD_ANGLE * this.pose.nod;
    this.nodAt = ACTIVITIES[this.activity].nod ? this.time + (Math.random() < 0.4 ? 0.02 : between(1.4, 3)) : Infinity;
    return 0;
  }

  #moveBones(vrm) {
    const { pose, time: t } = this;
    const sway = (speed, phase) => Math.sin(t * speed + phase) * 0.6 + Math.sin(t * speed * 0.43 + phase * 2.1) * 0.4;
    const voice = this.mouth.open * 0.05;
    const pitch = pose.pitch + this.nodding + sway(0.8, 0) * 0.014 * pose.energy - voice;
    const yaw = pose.yaw + sway(0.55, 1) * 0.035 * pose.energy;
    const roll = pose.roll + sway(0.67, 2) * 0.02 * pose.energy;
    const breath = Math.sin(t * 1.7);
    const facing = vrm.meta.metaVersion === '0' ? -1 : 1; // VRM 0.x bones face the other way, which flips pitch and roll
    const turn = (name, x, y, z) => vrm.humanoid.getNormalizedBoneNode(name)?.rotation.set(facing * x, y, facing * z);
    turn('spine', pose.lean * 0.5, sway(0.4, 3) * 0.012, sway(0.31, 4) * 0.008);
    turn('chest', pose.lean * 0.5 - breath * 0.008, 0, 0);
    turn('upperChest', -breath * 0.01, 0, 0);
    turn('neck', pitch * 0.4 - pose.lean * 0.4, yaw * 0.4, roll * 0.4);
    turn('head', pitch * 0.6 - pose.lean * 0.3, yaw * 0.6, roll * 0.6);
    turn('leftShoulder', 0, 0, -breath * 0.008);
    turn('rightShoulder', 0, 0, breath * 0.008);
    turn('leftUpperArm', 0, 0, -ARM_ANGLE);
    turn('rightUpperArm', 0, 0, ARM_ANGLE);
  }

  #setFace(vrm) {
    const { open, bright } = this.mouth;
    const set = (name, value) => vrm.expressionManager?.setValue(name, value);
    set('aa', open * (1 - Math.abs(bright - 0.45)) * 0.85);
    set('ih', open * clamp01((bright - 0.45) * 1.8) * 0.8);
    set('ou', open * clamp01((0.4 - bright) * 2) * 0.6);
    set('blink', this.lids);
    set('relaxed', this.pose.smile * (1 - this.lids));
  }
}
