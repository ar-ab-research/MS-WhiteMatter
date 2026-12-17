// one webgl canvas behind all three panes. each pane is drawn into its own rectangle
// of the canvas with the same quad and shader, looking along a different axis.
import * as THREE from "three";
import { VIEWS, fitRect, sliceCoord, windowRange } from "./geometry.mjs";
import { emptyTexture } from "./volume.js";

const VERTEX = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}`;

const FRAGMENT = /* glsl */ `
precision highp float;
precision highp int;
precision highp sampler3D;

uniform sampler3D uBackground;
uniform sampler3D uMasks;      // bit 1 lesion, bit 2 black hole, bit 4 reference mask
uniform sampler3D uTracts;     // 0 outside, 1..6 one code per tested tract
uniform sampler3D uSkeleton;
uniform sampler3D uPos;        // -log10 p, scaled so 255 is uPWhite
uniform sampler3D uNeg;
uniform int uAxis;
uniform bool uFlipH;
uniform float uSlice;
uniform vec3 uTexel;
uniform float uLow;
uniform float uSpan;
uniform int uMaskBits;         // which mask bits to draw
uniform bool uOutline;
uniform float uOpacity;
uniform int uTractBits;        // bit n-1 set: draw tract n
uniform float uTractAlpha;
uniform vec3 uTractColors[6];
uniform vec3 uLesionColor;
uniform vec3 uBlackHoleColor;
uniform vec3 uReferenceColor;
uniform bool uShowSkeleton;
uniform vec3 uSkeletonColor;
uniform bool uShowStat;
uniform float uStatFrom;       // the byte value of -log10(alpha), as 0..1
uniform vec3 uPosLow;
uniform vec3 uPosHigh;
uniform vec3 uNegLow;
uniform vec3 uNegHigh;

in vec2 vUv;
out vec4 fragColor;

vec3 position(vec2 uv) {
  float h = uFlipH ? 1.0 - uv.x : uv.x;
  if (uAxis == 2) return vec3(h, uv.y, uSlice);
  if (uAxis == 1) return vec3(h, uSlice, uv.y);
  return vec3(uSlice, uv.x, uv.y);
}

void steps(out vec3 a, out vec3 b) {
  if (uAxis == 2) { a = vec3(uTexel.x, 0.0, 0.0); b = vec3(0.0, uTexel.y, 0.0); }
  else if (uAxis == 1) { a = vec3(uTexel.x, 0.0, 0.0); b = vec3(0.0, 0.0, uTexel.z); }
  else { a = vec3(0.0, uTexel.y, 0.0); b = vec3(0.0, 0.0, uTexel.z); }
}

int byteAt(sampler3D s, vec3 p) { return int(texture(s, p).r * 255.0 + 0.5); }
bool hasBit(vec3 p, int bit) { return (byteAt(uMasks, p) & bit) != 0; }

// in the mask, with at least one in-plane neighbour outside it
bool onEdge(vec3 p, int bit) {
  if (!hasBit(p, bit)) return false;
  vec3 a; vec3 b;
  steps(a, b);
  return !(hasBit(p + a, bit) && hasBit(p - a, bit) && hasBit(p + b, bit) && hasBit(p - b, bit));
}

vec3 statColour(float v, vec3 low, vec3 high) {
  return mix(low, high, clamp((v - uStatFrom) / max(1.0 - uStatFrom, 1e-3), 0.0, 1.0));
}

void main() {
  vec3 p = position(vUv);
  float grey = clamp((texture(uBackground, p).r - uLow) / uSpan, 0.0, 1.0);
  vec3 colour = vec3(grey);

  if (uTractBits != 0) {
    int code = byteAt(uTracts, p);
    if (code > 0 && code <= 6 && ((uTractBits >> (code - 1)) & 1) == 1) {
      colour = mix(colour, uTractColors[code - 1], uTractAlpha);
    }
  }
  if (uShowSkeleton && texture(uSkeleton, p).r > 0.0) colour = mix(colour, uSkeletonColor, 0.85);
  if (uShowStat) {
    float pos = texture(uPos, p).r;
    float neg = texture(uNeg, p).r;
    if (pos >= uStatFrom && pos > 0.0) colour = statColour(pos, uPosLow, uPosHigh);
    else if (neg >= uStatFrom && neg > 0.0) colour = statColour(neg, uNegLow, uNegHigh);
  }
  if ((uMaskBits & 1) != 0) {
    if (uOutline) {
      if (onEdge(p, 1)) colour = mix(colour, uLesionColor, max(uOpacity, 0.8));
    } else if (hasBit(p, 1)) {
      colour = mix(colour, uLesionColor, uOpacity);
    }
  }
  if ((uMaskBits & 2) != 0 && hasBit(p, 2)) colour = mix(colour, uBlackHoleColor, max(uOpacity, 0.7));
  // the expert mask is always a line, so it reads on top of a filled prediction
  if ((uMaskBits & 4) != 0 && onEdge(p, 4)) colour = uReferenceColor;

  fragColor = vec4(colour, 1.0);
}`;

const colour = (hex) => new THREE.Color(hex);

export class SliceRenderer {
  constructor(canvas, palette) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false });
    this.renderer.setClearColor(0x000000, 1);
    this.renderer.autoClear = false;
    this.empty = emptyTexture();
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
    this.scene = new THREE.Scene();
    const e = this.empty;
    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: VERTEX,
      fragmentShader: FRAGMENT,
      depthTest: false,
      uniforms: {
        uBackground: { value: e }, uMasks: { value: e }, uTracts: { value: e },
        uSkeleton: { value: e }, uPos: { value: e }, uNeg: { value: e },
        uAxis: { value: 2 }, uFlipH: { value: true }, uSlice: { value: 0.5 },
        uTexel: { value: new THREE.Vector3(1, 1, 1) },
        uLow: { value: 0 }, uSpan: { value: 1 },
        uMaskBits: { value: 0 }, uOutline: { value: false }, uOpacity: { value: 0.55 },
        uTractBits: { value: 0 }, uTractAlpha: { value: 0.45 },
        uTractColors: { value: palette.tracts.map(colour) },
        uLesionColor: { value: colour(palette.lesion) },
        uBlackHoleColor: { value: colour(palette.blackHole) },
        uReferenceColor: { value: colour(palette.reference) },
        uShowSkeleton: { value: false }, uSkeletonColor: { value: colour(palette.skeleton) },
        uShowStat: { value: false }, uStatFrom: { value: 0.3 },
        uPosLow: { value: colour(palette.posLow) }, uPosHigh: { value: colour(palette.posHigh) },
        uNegLow: { value: colour(palette.negLow) }, uNegHigh: { value: colour(palette.negHigh) },
      },
    });
    this.scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.material));
    this.dims = [1, 1, 1];
    this.volume = null;
  }

  setVolume(volume) {
    this.volume = volume;
    this.dims = volume.meta.dims;
    const t = volume.textures;
    const u = this.material.uniforms;
    u.uMasks.value = t.masks ?? this.empty;
    u.uTracts.value = t.tracts ?? this.empty;
    u.uSkeleton.value = t.skeleton ?? this.empty;
    u.uTexel.value.set(1 / this.dims[0], 1 / this.dims[1], 1 / this.dims[2]);
  }

  sliceRect(viewName, pane) {
    const view = VIEWS[viewName];
    return fitRect(pane.clientWidth, pane.clientHeight, this.dims[view.h], this.dims[view.v]);
  }

  draw(panes, state) {
    const { renderer, canvas } = this;
    if (!this.volume) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.round(canvas.clientWidth * ratio);
    const height = Math.round(canvas.clientHeight * ratio);
    if (canvas.width !== width || canvas.height !== height) renderer.setSize(width, height, false);
    renderer.setScissorTest(false);
    renderer.clear();
    renderer.setScissorTest(true);

    const u = this.material.uniforms;
    const t = this.volume.textures;
    u.uBackground.value = t[state.background] ?? this.empty;
    const range = windowRange(state.level, state.width);
    u.uLow.value = range.low;
    u.uSpan.value = range.span;
    u.uMaskBits.value = t.masks ? state.maskBits : 0;
    u.uOutline.value = state.outline;
    u.uOpacity.value = state.opacity;
    u.uTractBits.value = t.tracts ? state.tractBits : 0;
    u.uShowSkeleton.value = Boolean(t.skeleton) && state.showSkeleton;
    const stat = state.stat && t[`${state.stat}_pos`];
    u.uShowStat.value = Boolean(stat);
    if (stat) {
      u.uPos.value = t[`${state.stat}_pos`];
      u.uNeg.value = t[`${state.stat}_neg`] ?? this.empty;
      u.uStatFrom.value = state.statFrom;
    }

    const frame = canvas.getBoundingClientRect();
    for (const [viewName, pane] of Object.entries(panes)) {
      const view = VIEWS[viewName];
      const box = pane.getBoundingClientRect();
      const rect = this.sliceRect(viewName, pane);
      if (rect.w < 1 || rect.h < 1) continue;
      const x = (box.left - frame.left + rect.x) * ratio;
      // webgl counts rows from the bottom of the canvas
      const y = (frame.bottom - box.top - rect.y - rect.h) * ratio;
      renderer.setViewport(x, y, rect.w * ratio, rect.h * ratio);
      renderer.setScissor(x, y, rect.w * ratio, rect.h * ratio);
      u.uAxis.value = view.axis;
      u.uFlipH.value = view.flipH;
      u.uSlice.value = sliceCoord(state.voxel[view.axis], this.dims[view.axis]);
      renderer.render(this.scene, this.camera);
    }
  }
}
