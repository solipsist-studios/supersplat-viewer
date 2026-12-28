import { FloatPacking, PIXELFORMAT_RGBA16F, PIXELFORMAT_RGBA32F, PIXELFORMAT_RGBA32U, Vec2 } from 'playcanvas';
import type { Entity, GSplatResource } from 'playcanvas';

import type { AvatarFile } from '../parsers/avatar';

import { jointTransforms } from './avatar-math';
import type { AvatarPose } from './avatar-math';

// GPU evaluation of the .cavatar motion model on the engine's unified gsplat pipeline, by the same mechanism as
// trigs-motion.ts: the work-buffer modifier moves the splats before the engine sorts them.
//
// A texel per splat in two textures, and five per control row in a third:
//
//   avatarRest  RGBA32F  rest position | first control row
//   avatarSkin  RGBA32U  neck, head weight (half floats) | group | which controls the splat has, a bit each (2 x 32)
//   avatarRows  RGBA16F  z2.omega | 0    z2.nu | dscale.x    z1.omega | dscale.y    z1.nu | dscale.z    dcolor | 0
//
// A splat's rows are in the order of their controls, so a row's place is the number of lower bits set. Only the rows
// whose control is active are read. Looking through all rows for them took 9 ms a frame for 200k splats on an XREAL
// Aura (cumuli-avatar, docs/results). The engine calls the centre, rotation and colour hooks in that order for one
// splat, so the first evaluates and the others reuse it. A colour-only pass skips the first two, which `avatarDone`
// covers. Rows are found from `splat.uv`, never from `splat.index`: some Adreno GPUs keep only 16 bits of that (see
// load-asog.ts).

const TEXELS_PER_ROW = 5;
// a row never wraps to the next line of the texture
const ROWS_PER_LINE = 409;
const MAX_CONTROLS = 64;
const MAX_GROUPS = 8;

const glslModifyChunk = /* glsl */ `
uniform highp sampler2D avatarRest;
uniform highp usampler2D avatarSkin;
uniform highp sampler2D avatarRows;
uniform vec4 avatarWeights[${MAX_CONTROLS / 4}];
uniform highp uvec2 avatarActive;
uniform vec4 avatarPivots[${MAX_GROUPS}];
uniform vec4 avatarNeckTurn;
uniform vec3 avatarNeckMove;
uniform vec4 avatarHeadTurn;
uniform vec3 avatarHeadMove;

bool avatarDone = false;
vec3 avatarDisp;
vec4 avatarTurn;
vec3 avatarLogScale;
vec3 avatarColor;

highp int avatarBits(highp uint v) {
    v -= (v >> 1u) & 0x55555555u;
    v = (v & 0x33333333u) + ((v >> 2u) & 0x33333333u);
    v = (v + (v >> 4u)) & 0x0f0f0f0fu;
    return int((v * 0x01010101u) >> 24u);
}
vec3 avatarRotate(vec4 q, vec3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
vec4 avatarQuatMul(vec4 a, vec4 b) {
    return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

void avatarEval() {
    if (avatarDone) { return; }
    avatarDone = true;
    highp vec4 rest = texelFetch(avatarRest, splat.uv, 0);
    highp uvec4 own = texelFetch(avatarSkin, splat.uv, 0);
    highp vec2 skin = unpackHalf2x16(own.x);
    highp int first = int(rest.w);
    vec3 om = vec3(0.0);
    vec3 nu = vec3(0.0);
    avatarLogScale = vec3(0.0);
    avatarColor = vec3(0.0);
    for (int word = 0; word < 2; word++) {
        highp uint all = own[2 + word];
        highp uint left = all & avatarActive[word];
        while (left != 0u) {
            highp uint below = (left & (~left + 1u)) - 1u;
            left &= left - 1u;
            int c = word * 32 + avatarBits(below);
            highp int row = first + avatarBits(all & below);
            ivec2 at = ivec2((row % ${ROWS_PER_LINE}) * ${TEXELS_PER_ROW}, row / ${ROWS_PER_LINE});
            float w = avatarWeights[c >> 2][c & 3];
            vec4 a = texelFetch(avatarRows, at, 0);
            vec4 b = texelFetch(avatarRows, at + ivec2(1, 0), 0);
            vec4 d = texelFetch(avatarRows, at + ivec2(2, 0), 0);
            vec4 e = texelFetch(avatarRows, at + ivec2(3, 0), 0);
            vec4 f = texelFetch(avatarRows, at + ivec2(4, 0), 0);
            float w1 = 2.0 * (1.0 - w) * w;
            float w2 = w * w;
            om += w1 * d.xyz + w2 * a.xyz;
            nu += w1 * e.xyz + w2 * b.xyz;
            avatarLogScale += w * vec3(b.w, d.w, e.w);
            avatarColor += w * f.xyz;
        }
        first += avatarBits(all);
    }
    float t = length(om);
    vec4 turn = vec4((t < 1e-2 ? 0.5 - t * t / 48.0 : sin(0.5 * t) / t) * om, cos(0.5 * t));
    vec4 pivot = avatarPivots[own.y];
    vec3 arm = pivot.w * (rest.xyz - pivot.xyz);
    vec3 face = nu + avatarRotate(turn, arm) - arm;
    vec3 x = rest.xyz + face;
    vec3 xn = avatarRotate(avatarNeckTurn, x) + avatarNeckMove;
    vec3 xh = avatarRotate(avatarHeadTurn, x) + avatarHeadMove;
    avatarDisp = face + skin.x * (xn - x) + skin.y * (xh - x);
    vec4 joint = normalize(skin.x * avatarNeckTurn + skin.y * avatarHeadTurn + vec4(0.0, 0.0, 0.0, 1.0 - skin.x - skin.y));
    avatarTurn = avatarQuatMul(joint, turn);
}

void modifySplatCenter(inout vec3 center) {
    avatarEval();
    center += avatarRotate(model_rotation, avatarDisp * model_scale);
}
void modifySplatRotationScale(vec3 originalCenter, vec3 modifiedCenter, inout vec4 rotation, inout vec3 scale) {
    avatarEval();
    rotation = avatarQuatMul(vec4(avatarRotate(model_rotation, avatarTurn.xyz), avatarTurn.w), rotation);
    scale *= exp(avatarLogScale);
}
void modifySplatColor(vec3 center, inout vec4 color) {
    avatarEval();
    color.xyz = max(color.xyz + avatarColor, vec3(0.0));
}
`;

const wgslModifyChunk = /* wgsl */ `
var avatarRest: texture_2d<uff>;
var avatarSkin: texture_2d<u32>;
var avatarRows: texture_2d<uff>;
uniform avatarWeights: array<vec4f, ${MAX_CONTROLS / 4}>;
uniform avatarActive: vec2u;
uniform avatarPivots: array<vec4f, ${MAX_GROUPS}>;
uniform avatarNeckTurn: vec4f;
uniform avatarNeckMove: vec3f;
uniform avatarHeadTurn: vec4f;
uniform avatarHeadMove: vec3f;

var<private> avatarDone: bool = false;
var<private> avatarDisp: vec3f;
var<private> avatarTurn: vec4f;
var<private> avatarLogScale: vec3f;
var<private> avatarColor: vec3f;

fn avatarRotate(q: vec4f, v: vec3f) -> vec3f {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
fn avatarQuatMul(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

fn avatarEval() {
    if (avatarDone) { return; }
    avatarDone = true;
    let rest = textureLoad(avatarRest, splat.uv, 0);
    let own = textureLoad(avatarSkin, splat.uv, 0);
    let skin = unpack2x16float(own.x);
    var first = i32(rest.w);
    var om = vec3f(0.0);
    var nu = vec3f(0.0);
    avatarLogScale = vec3f(0.0);
    avatarColor = vec3f(0.0);
    for (var word = 0; word < 2; word++) {
        let all = own[2 + word];
        var left = all & uniform.avatarActive[word];
        while (left != 0u) {
            let bit = firstTrailingBit(left);
            left &= left - 1u;
            let c = word * 32 + i32(bit);
            let row = first + i32(countOneBits(all & ((1u << bit) - 1u)));
            let at = vec2i((row % ${ROWS_PER_LINE}) * ${TEXELS_PER_ROW}, row / ${ROWS_PER_LINE});
            let w = uniform.avatarWeights[c >> 2][c & 3];
            let a = textureLoad(avatarRows, at, 0);
            let b = textureLoad(avatarRows, at + vec2i(1, 0), 0);
            let d = textureLoad(avatarRows, at + vec2i(2, 0), 0);
            let e = textureLoad(avatarRows, at + vec2i(3, 0), 0);
            let f = textureLoad(avatarRows, at + vec2i(4, 0), 0);
            let w1 = 2.0 * (1.0 - w) * w;
            let w2 = w * w;
            om += w1 * d.xyz + w2 * a.xyz;
            nu += w1 * e.xyz + w2 * b.xyz;
            avatarLogScale += w * vec3f(b.w, d.w, e.w);
            avatarColor += w * f.xyz;
        }
        first += i32(countOneBits(all));
    }
    let t = length(om);
    var qk = 0.5 - t * t / 48.0;
    if (t >= 1e-2) { qk = sin(0.5 * t) / t; }
    let turn = vec4f(qk * om, cos(0.5 * t));
    let pivot = uniform.avatarPivots[own.y];
    let arm = pivot.w * (rest.xyz - pivot.xyz);
    let face = nu + avatarRotate(turn, arm) - arm;
    let x = rest.xyz + face;
    let xn = avatarRotate(uniform.avatarNeckTurn, x) + uniform.avatarNeckMove;
    let xh = avatarRotate(uniform.avatarHeadTurn, x) + uniform.avatarHeadMove;
    avatarDisp = face + skin.x * (xn - x) + skin.y * (xh - x);
    let joint = normalize(skin.x * uniform.avatarNeckTurn + skin.y * uniform.avatarHeadTurn + vec4f(0.0, 0.0, 0.0, 1.0 - skin.x - skin.y));
    avatarTurn = avatarQuatMul(joint, turn);
}

fn modifySplatCenter(center: ptr<function, vec3f>) {
    avatarEval();
    *center += avatarRotate(uniform.model_rotation, avatarDisp * uniform.model_scale);
}
fn modifySplatRotationScale(originalCenter: vec3f, modifiedCenter: vec3f, rotation: ptr<function, vec4f>, scale: ptr<function, vec3f>) {
    avatarEval();
    *rotation = avatarQuatMul(vec4f(avatarRotate(uniform.model_rotation, avatarTurn.xyz), avatarTurn.w), *rotation);
    *scale = *scale * exp(avatarLogScale);
}
fn modifySplatColor(center: vec3f, color: ptr<function, vec4f>) {
    avatarEval();
    *color = vec4f(max((*color).xyz + avatarColor, vec3f(0.0)), (*color).w);
}
`;

// Which controls each splat has, a bit each, and its rows in the order of those bits.
const orderRows = (file: AvatarFile) => {
    const masks = new Uint32Array(file.count * 2);
    const order = new Uint32Array(file.rows);
    for (let i = 0; i < file.count; i++) {
        const [from, to] = [file.start[i], file.start[i + 1]];
        for (let r = from; r < to; r++) {
            const c = file.control[r];
            const word = i * 2 + (c >> 5);
            const bit = 1 << (c & 31);
            if (masks[word] & bit) throw new Error(`cavatar: splat ${i} has control ${c} twice`);
            masks[word] |= bit;
            let k = r;
            for (; k > from && file.control[order[k - 1]] > c; k--) order[k] = order[k - 1];
            order[k] = r;
        }
    }
    return { masks, order };
};

// The control rows in texture order. Kept apart from the engine so that it can be read on its own.
const packRows = (file: AvatarFile, order: Uint32Array) => {
    const width = ROWS_PER_LINE * TEXELS_PER_ROW;
    const height = Math.max(1, Math.ceil(file.rows / ROWS_PER_LINE));
    const data = new Uint16Array(width * height * 4);
    for (let i = 0; i < file.rows; i++) {
        const r = order[i];
        const o = i * TEXELS_PER_ROW * 4;
        for (let k = 0; k < 3; k++) {
            data[o + k] = file.z2[r * 6 + k];
            data[o + 4 + k] = file.z2[r * 6 + 3 + k];
            data[o + 8 + k] = file.z1[r * 6 + k];
            data[o + 12 + k] = file.z1[r * 6 + 3 + k];
            data[o + 16 + k] = file.dcolor[r * 3 + k];
            data[o + 7 + 4 * k] = file.dscale[r * 3 + k];
        }
    }
    return { width, height, data };
};

// Create the motion textures on the resource, which binds them to the work-buffer material. Must run before the
// entity's gsplat component receives the resource.
const createAvatarTextures = (resource: GSplatResource, file: AvatarFile) => {
    if (file.controls.length > MAX_CONTROLS) {
        throw new Error(`cavatar: ${file.controls.length} controls; at most ${MAX_CONTROLS} are supported`);
    }
    const streams = resource.streams;
    const dims = streams.textureDimensions;
    const rest = new Float32Array(dims.x * dims.y * 4);
    const { masks, order } = orderRows(file);
    const skin = new Uint32Array(dims.x * dims.y * 4);
    for (let i = 0; i < file.count; i++) {
        rest.set([file.xyz[i * 3], file.xyz[i * 3 + 1], file.xyz[i * 3 + 2], file.start[i]], i * 4);
        skin[i * 4] = (FloatPacking.float2Half(file.skin[i * 2 + 1]) << 16) | FloatPacking.float2Half(file.skin[i * 2]);
        skin[i * 4 + 1] = file.group[i];
        skin[i * 4 + 2] = masks[i * 2];
        skin[i * 4 + 3] = masks[i * 2 + 1];
    }
    const rows = packRows(file, order);
    const limit = resource.device.maxTextureSize;
    if (rows.height > limit) {
        throw new Error(
            `cavatar: ${file.rows} control rows need a texture ${rows.height} high; this GPU allows ${limit}`
        );
    }
    streams.textures.set('avatarRest', streams.createTexture('avatarRest', PIXELFORMAT_RGBA32F, dims, rest));
    streams.textures.set('avatarSkin', streams.createTexture('avatarSkin', PIXELFORMAT_RGBA32U, dims, skin));
    streams.textures.set(
        'avatarRows',
        streams.createTexture('avatarRows', PIXELFORMAT_RGBA16F, new Vec2(rows.width, rows.height), rows.data)
    );
};

const bindAvatarModifier = (entity: Entity) => {
    entity.gsplat!.setWorkBufferModifier({ glsl: glslModifyChunk, wgsl: wgslModifyChunk });
};

// The point each group turns about, with w = 1 where there is one.
const pivotUniform = (file: AvatarFile) => {
    if (file.pivots.length > MAX_GROUPS) {
        throw new Error(`cavatar: ${file.pivots.length} groups; at most ${MAX_GROUPS} are supported`);
    }
    const out = new Float32Array(MAX_GROUPS * 4);
    file.pivots.forEach((p, g) => p && out.set([...p, 1], g * 4));
    return out;
};

// Hand the shader a pose. Each parameter marks the work buffer dirty, so only call when something changed.
const setAvatarParams = (entity: Entity, file: AvatarFile, weights: Float32Array, pose: AvatarPose) => {
    const component = entity.gsplat;
    if (!component) {
        return;
    }
    const { qn, tn, qh, th } = jointTransforms(file, pose);
    const packed = new Float32Array(MAX_CONTROLS);
    packed.set(weights);
    const active = new Uint32Array(2);
    for (let c = 0; c < weights.length; c++) if (weights[c] > 0) active[c >> 5] |= 1 << (c & 31);
    component.setParameter('avatarWeights[0]', packed);
    component.setParameter('avatarActive', active);
    component.setParameter('avatarPivots[0]', pivotUniform(file));
    component.setParameter('avatarNeckTurn', qn);
    component.setParameter('avatarNeckMove', tn);
    component.setParameter('avatarHeadTurn', qh);
    component.setParameter('avatarHeadMove', th);
};

export { bindAvatarModifier, createAvatarTextures, glslModifyChunk, setAvatarParams, wgslModifyChunk };
