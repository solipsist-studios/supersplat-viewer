// The .cavatar motion model on the CPU, in double precision: the reference the shader (avatar-motion.ts) is written
// from, and what gives the WebGL sorter its centers. It follows cumuli_avatar.model.evaluate, which the test compares
// it with. Quaternions here are xyzw, as in the engine.

import type { AvatarFile } from '../parsers/avatar';

type Quat4 = [number, number, number, number];

// The neck's and the head's local rotations.
type AvatarPose = { neck: Quat4; head: Quat4 };

type AvatarState = { center: number[]; rotation: Quat4; logScale: number[]; color: number[] };

const REST_POSE: AvatarPose = { neck: [0, 0, 0, 1], head: [0, 0, 0, 1] };

const cross = (a: ArrayLike<number>, b: ArrayLike<number>) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
];

const quatMul = (a: Quat4, b: Quat4): Quat4 => {
    const c = cross(a, b);
    return [
        a[3] * b[0] + b[3] * a[0] + c[0],
        a[3] * b[1] + b[3] * a[1] + c[1],
        a[3] * b[2] + b[3] * a[2] + c[2],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]
    ];
};

const quatRotate = (q: Quat4, v: ArrayLike<number>) => {
    const t = cross(q, v);
    const u = cross(q, [t[0] + q[3] * v[0], t[1] + q[3] * v[1], t[2] + q[3] * v[2]]);
    return [v[0] + 2 * u[0], v[1] + 2 * u[1], v[2] + 2 * u[2]];
};

// What the joints do to every splat: the neck's rotation and offset, and the head's, which hangs on the neck.
// A point goes to rotation * x + offset.
const jointTransforms = (file: Pick<AvatarFile, 'joints'>, pose: AvatarPose) => {
    const { neck: jn, head: jh } = file.joints;
    const positive = (q: Quat4): Quat4 => (q[3] < 0 ? [-q[0], -q[1], -q[2], -q[3]] : q);
    const qn = positive(pose.neck);
    const qh = positive(quatMul(pose.neck, pose.head));
    const rn = quatRotate(qn, jn);
    const tn = [jn[0] - rn[0], jn[1] - rn[1], jn[2] - rn[2]];
    const moved = quatRotate(qn, jh);
    const rh = quatRotate(qh, jh);
    const th = [moved[0] + tn[0] - rh[0], moved[1] + tn[1] - rh[1], moved[2] + tn[2] - rh[2]];
    return { qn, tn, qh, th };
};

type Joints = ReturnType<typeof jointTransforms>;

type AvatarRows = {
    z1: Float32Array;
    z2: Float32Array;
    dscale?: Float32Array;
    dcolor?: Float32Array;
};

const evalAvatarSplat = (
    file: AvatarFile,
    rows: AvatarRows,
    i: number,
    weights: ArrayLike<number>,
    joints: Joints
): AvatarState => {
    const z = [0, 0, 0, 0, 0, 0];
    const logScale = [0, 0, 0];
    const color = [0, 0, 0];
    let moving = false;
    for (let r = file.start[i]; r < file.start[i + 1]; r++) {
        const w = weights[file.control[r]];
        if (w === 0) continue;
        moving = true;
        const a = 2 * (1 - w) * w;
        const b = w * w;
        for (let k = 0; k < 6; k++) z[k] += a * rows.z1[r * 6 + k] + b * rows.z2[r * 6 + k];
        for (let k = 0; k < 3; k++) {
            if (rows.dscale) logScale[k] += w * rows.dscale[r * 3 + k];
            if (rows.dcolor) color[k] += w * rows.dcolor[r * 3 + k];
        }
    }
    let x = [file.xyz[i * 3], file.xyz[i * 3 + 1], file.xyz[i * 3 + 2]];
    let q: Quat4 = [file.quat[i * 4 + 1], file.quat[i * 4 + 2], file.quat[i * 4 + 3], file.quat[i * 4]];
    if (moving) {
        const om = [z[0], z[1], z[2]];
        const nu = [z[3], z[4], z[5]];
        const t = Math.hypot(...om);
        const qk = t < 1e-3 ? 0.5 - (t * t) / 48 : Math.sin(t / 2) / t;
        const turn: Quat4 = [qk * om[0], qk * om[1], qk * om[2], Math.cos(t / 2)];
        const pivot = file.pivots[file.group[i]];
        const arm = pivot ? x.map((v, k) => v - pivot[k]) : [0, 0, 0];
        const turned = quatRotate(turn, arm);
        x = x.map((v, k) => v + nu[k] + turned[k] - arm[k]);
        q = quatMul(turn, q);
    }
    const sn = file.skin[i * 2];
    const sh = file.skin[i * 2 + 1];
    const s0 = 1 - sn - sh;
    const xn = quatRotate(joints.qn, x);
    const xh = quatRotate(joints.qh, x);
    const center = x.map((v, k) => s0 * v + sn * (xn[k] + joints.tn[k]) + sh * (xh[k] + joints.th[k]));
    const blend = [0, 1, 2, 3].map((k) => (k === 3 ? s0 : 0) + sn * joints.qn[k] + sh * joints.qh[k]) as Quat4;
    q = quatMul(blend, q);
    const l = Math.hypot(...q);
    return { center, rotation: q.map((v) => v / l) as Quat4, logScale, color };
};

// What evalAvatarCenters reads of a file, and of a pose.
type CentersInput = Pick<AvatarFile, 'count' | 'pivots' | 'group' | 'xyz' | 'skin' | 'start' | 'control'> &
    Pick<AvatarRows, 'z1' | 'z2'>;

// The centers of all splats, for a sorter on the CPU: evalAvatarSplat without the rest and without allocating, as it
// runs over every splat several times a second. Self-contained, because avatar-centers.ts sends its source to a worker.
// A splat that no active weight or joint moves keeps its rest place.
const evalAvatarCenters = (file: CentersInput, weights: ArrayLike<number>, joints: Joints, out: Float32Array) => {
    const { count, pivots, group, xyz, skin, start, control, z1, z2 } = file;
    const [nx, ny, nz, nw] = joints.qn;
    const [hx, hy, hz, hw] = joints.qh;
    const [tnx, tny, tnz] = joints.tn;
    const [thx, thy, thz] = joints.th;
    const turned = nw < 1 || hw < 1;
    // each control's shares of its two curve points
    const a1 = new Float64Array(weights.length);
    const a2 = new Float64Array(weights.length);
    for (let c = 0; c < weights.length; c++) {
        a1[c] = 2 * (1 - weights[c]) * weights[c];
        a2[c] = weights[c] * weights[c];
    }
    for (let i = 0, o = 0; i < count; i++, o += 3) {
        let x = xyz[o];
        let y = xyz[o + 1];
        let z = xyz[o + 2];
        let vx = 0;
        let vy = 0;
        let vz = 0;
        for (let r = start[i], end = start[i + 1]; r < end; r++) {
            const b = a2[control[r]];
            if (b === 0) continue;
            const a = a1[control[r]];
            const k = r * 6;
            vx += a * z1[k + 3] + b * z2[k + 3];
            vy += a * z1[k + 4] + b * z2[k + 4];
            vz += a * z1[k + 5] + b * z2[k + 5];
        }
        x += vx;
        y += vy;
        z += vz;
        const pivot = pivots[group[i]];
        if (pivot) {
            let ox = 0;
            let oy = 0;
            let oz = 0;
            for (let r = start[i], end = start[i + 1]; r < end; r++) {
                const a = a1[control[r]];
                const b = a2[control[r]];
                const k = r * 6;
                ox += a * z1[k] + b * z2[k];
                oy += a * z1[k + 1] + b * z2[k + 1];
                oz += a * z1[k + 2] + b * z2[k + 2];
            }
            const t = Math.sqrt(ox * ox + oy * oy + oz * oz);
            if (t > 0) {
                const s = Math.sin(t / 2) / t;
                const w = Math.cos(t / 2);
                ox *= s;
                oy *= s;
                oz *= s;
                const dx = xyz[o] - pivot[0];
                const dy = xyz[o + 1] - pivot[1];
                const dz = xyz[o + 2] - pivot[2];
                const ux = oy * dz - oz * dy + w * dx;
                const uy = oz * dx - ox * dz + w * dy;
                const uz = ox * dy - oy * dx + w * dz;
                x += 2 * (oy * uz - oz * uy);
                y += 2 * (oz * ux - ox * uz);
                z += 2 * (ox * uy - oy * ux);
            }
        }
        const sn = skin[i * 2];
        const sh = skin[i * 2 + 1];
        if (turned && sn + sh > 0) {
            // v + 2 q x (q x v + w v), for the neck and the head
            let ax = ny * z - nz * y + nw * x;
            let ay = nz * x - nx * z + nw * y;
            let az = nx * y - ny * x + nw * z;
            const ex = 2 * (ny * az - nz * ay) + tnx;
            const ey = 2 * (nz * ax - nx * az) + tny;
            const ez = 2 * (nx * ay - ny * ax) + tnz;
            ax = hy * z - hz * y + hw * x;
            ay = hz * x - hx * z + hw * y;
            az = hx * y - hy * x + hw * z;
            x += sn * ex + sh * (2 * (hy * az - hz * ay) + thx);
            y += sn * ey + sh * (2 * (hz * ax - hx * az) + thy);
            z += sn * ez + sh * (2 * (hx * ay - hy * ax) + thz);
        }
        out[o] = x;
        out[o + 1] = y;
        out[o + 2] = z;
    }
};

export { evalAvatarCenters, evalAvatarSplat, jointTransforms, REST_POSE };
export type { AvatarPose, AvatarRows, CentersInput, Joints, Quat4 };
