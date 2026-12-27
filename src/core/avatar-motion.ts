import { PIXELFORMAT_RGBA16F, PIXELFORMAT_RGBA32F, Vec2 } from 'playcanvas';
import type { Entity, GSplatResource } from 'playcanvas';

import { halfToFloat } from '../parsers/avatar';
import type { AvatarFile } from '../parsers/avatar';

import { jointTransforms } from './avatar-math';
import type { AvatarPose } from './avatar-math';

// GPU evaluation of the .cavatar motion model on the engine's unified gsplat pipeline, by the same mechanism as
// trigs-motion.ts: the work-buffer modifier moves the splats before the engine sorts them.
//
// Two RGBA32F textures have a texel per splat, one RGBA16F texture has five per control row:
//
//   avatarRest  rest position | first control row       avatarSkin  neck, head weight | control rows | 0
//   avatarRows  z2.omega | control    z2.nu | dscale.x    z1.omega | dscale.y    z1.nu | dscale.z    dcolor | 0
//
// Only the first texel of a row is read when its control is at 0, so a face at rest costs little. The engine calls the
// centre, rotation and colour hooks in that order for one splat, so the first evaluates and the others reuse it. A
// colour-only pass skips the first two, which `avatarDone` covers. Rows are found from `splat.uv`, never from
// `splat.index`: some Adreno GPUs keep only 16 bits of that (see load-asog.ts).

const TEXELS_PER_ROW = 5;
// a row never wraps to the next line of the texture
const ROWS_PER_LINE = 409;
const MAX_CONTROLS = 64;

const glslModifyChunk = /* glsl */ `
uniform highp sampler2D avatarRest;
uniform highp sampler2D avatarSkin;
uniform highp sampler2D avatarRows;
uniform vec4 avatarWeights[${MAX_CONTROLS / 4}];
uniform vec3 avatarCentre;
uniform vec4 avatarNeckTurn;
uniform vec3 avatarNeckMove;
uniform vec4 avatarHeadTurn;
uniform vec3 avatarHeadMove;

bool avatarDone = false;
vec3 avatarDisp;
vec4 avatarTurn;
vec3 avatarLogScale;
vec3 avatarColor;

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
    highp vec4 skin = texelFetch(avatarSkin, splat.uv, 0);
    highp int first = int(rest.w);
    int count = int(skin.z);
    vec3 om = vec3(0.0);
    vec3 nu = vec3(0.0);
    avatarLogScale = vec3(0.0);
    avatarColor = vec3(0.0);
    for (int k = 0; k < count; k++) {
        highp int row = first + k;
        ivec2 at = ivec2((row % ${ROWS_PER_LINE}) * ${TEXELS_PER_ROW}, row / ${ROWS_PER_LINE});
        vec4 a = texelFetch(avatarRows, at, 0);
        int c = int(a.w + 0.5);
        float w = avatarWeights[c >> 2][c & 3];
        if (w > 0.0) {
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
    }
    float t2 = dot(om, om);
    float t = sqrt(t2);
    bool small = t2 < 1e-4;
    float ca = small ? 1.0 - t2 / 6.0 : sin(t) / t;
    float cb = small ? 0.5 - t2 / 24.0 : (1.0 - cos(t)) / t2;
    float cc = small ? 1.0 / 6.0 - t2 / 120.0 : (t - sin(t)) / (t2 * t);
    float qk = small ? 0.5 - t2 / 48.0 : sin(0.5 * t) / t;
    vec3 wx = cross(om, rest.xyz - avatarCentre);
    vec3 wn = cross(om, nu);
    vec3 face = ca * wx + cb * cross(om, wx) + nu + cb * wn + cc * cross(om, wn);
    vec3 x = rest.xyz + face;
    vec3 xn = avatarRotate(avatarNeckTurn, x) + avatarNeckMove;
    vec3 xh = avatarRotate(avatarHeadTurn, x) + avatarHeadMove;
    avatarDisp = face + skin.x * (xn - x) + skin.y * (xh - x);
    vec4 joint = normalize(skin.x * avatarNeckTurn + skin.y * avatarHeadTurn + vec4(0.0, 0.0, 0.0, 1.0 - skin.x - skin.y));
    avatarTurn = avatarQuatMul(joint, vec4(qk * om, cos(0.5 * t)));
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
var avatarSkin: texture_2d<uff>;
var avatarRows: texture_2d<uff>;
uniform avatarWeights: array<vec4f, ${MAX_CONTROLS / 4}>;
uniform avatarCentre: vec3f;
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
    let skin = textureLoad(avatarSkin, splat.uv, 0);
    let first = i32(rest.w);
    let count = i32(skin.z);
    var om = vec3f(0.0);
    var nu = vec3f(0.0);
    avatarLogScale = vec3f(0.0);
    avatarColor = vec3f(0.0);
    for (var k = 0; k < count; k++) {
        let row = first + k;
        let at = vec2i((row % ${ROWS_PER_LINE}) * ${TEXELS_PER_ROW}, row / ${ROWS_PER_LINE});
        let a = textureLoad(avatarRows, at, 0);
        let c = i32(a.w + 0.5);
        let w = uniform.avatarWeights[c >> 2][c & 3];
        if (w > 0.0) {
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
    }
    let t2 = dot(om, om);
    let t = sqrt(t2);
    var ca = 1.0 - t2 / 6.0;
    var cb = 0.5 - t2 / 24.0;
    var cc = 1.0 / 6.0 - t2 / 120.0;
    var qk = 0.5 - t2 / 48.0;
    if (t2 >= 1e-4) {
        ca = sin(t) / t;
        cb = (1.0 - cos(t)) / t2;
        cc = (t - sin(t)) / (t2 * t);
        qk = sin(0.5 * t) / t;
    }
    let wx = cross(om, rest.xyz - uniform.avatarCentre);
    let wn = cross(om, nu);
    let face = ca * wx + cb * cross(om, wx) + nu + cb * wn + cc * cross(om, wn);
    let x = rest.xyz + face;
    let xn = avatarRotate(uniform.avatarNeckTurn, x) + uniform.avatarNeckMove;
    let xh = avatarRotate(uniform.avatarHeadTurn, x) + uniform.avatarHeadMove;
    avatarDisp = face + skin.x * (xn - x) + skin.y * (xh - x);
    let joint = normalize(skin.x * uniform.avatarNeckTurn + skin.y * uniform.avatarHeadTurn + vec4f(0.0, 0.0, 0.0, 1.0 - skin.x - skin.y));
    avatarTurn = avatarQuatMul(joint, vec4f(qk * om, cos(0.5 * t)));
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

// Small whole numbers as half floats (control indices, at most 63).
const HALF_INDEX = (() => {
    const table = new Uint16Array(MAX_CONTROLS);
    for (let h = 0; h < 0x7c00; h++) {
        const v = halfToFloat(h);
        if (v < MAX_CONTROLS && Number.isInteger(v)) table[v] = h;
    }
    return table;
})();

// The control rows in texture order. Kept apart from the engine so that it can be read on its own.
const packRows = (file: AvatarFile) => {
    const width = ROWS_PER_LINE * TEXELS_PER_ROW;
    const height = Math.max(1, Math.ceil(file.rows / ROWS_PER_LINE));
    const data = new Uint16Array(width * height * 4);
    for (let r = 0; r < file.rows; r++) {
        const o = r * TEXELS_PER_ROW * 4;
        for (let k = 0; k < 3; k++) {
            data[o + k] = file.z2[r * 6 + k];
            data[o + 4 + k] = file.z2[r * 6 + 3 + k];
            data[o + 8 + k] = file.z1[r * 6 + k];
            data[o + 12 + k] = file.z1[r * 6 + 3 + k];
            data[o + 16 + k] = file.dcolor[r * 3 + k];
            data[o + 7 + 4 * k] = file.dscale[r * 3 + k];
        }
        data[o + 3] = HALF_INDEX[file.control[r]];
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
    const skin = new Float32Array(dims.x * dims.y * 4);
    for (let i = 0; i < file.count; i++) {
        rest.set([file.xyz[i * 3], file.xyz[i * 3 + 1], file.xyz[i * 3 + 2], file.start[i]], i * 4);
        skin.set([file.skin[i * 2], file.skin[i * 2 + 1], file.start[i + 1] - file.start[i], 0], i * 4);
    }
    const rows = packRows(file);
    const limit = resource.device.maxTextureSize;
    if (rows.height > limit) {
        throw new Error(
            `cavatar: ${file.rows} control rows need a texture ${rows.height} high; this GPU allows ${limit}`
        );
    }
    streams.textures.set('avatarRest', streams.createTexture('avatarRest', PIXELFORMAT_RGBA32F, dims, rest));
    streams.textures.set('avatarSkin', streams.createTexture('avatarSkin', PIXELFORMAT_RGBA32F, dims, skin));
    streams.textures.set(
        'avatarRows',
        streams.createTexture('avatarRows', PIXELFORMAT_RGBA16F, new Vec2(rows.width, rows.height), rows.data)
    );
};

const bindAvatarModifier = (entity: Entity) => {
    entity.gsplat!.setWorkBufferModifier({ glsl: glslModifyChunk, wgsl: wgslModifyChunk });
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
    component.setParameter('avatarWeights[0]', packed);
    component.setParameter('avatarCentre', file.centre);
    component.setParameter('avatarNeckTurn', qn);
    component.setParameter('avatarNeckMove', tn);
    component.setParameter('avatarHeadTurn', qh);
    component.setParameter('avatarHeadMove', th);
};

export { bindAvatarModifier, createAvatarTextures, glslModifyChunk, setAvatarParams, wgslModifyChunk };
