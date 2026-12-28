// .cavatar: a head or person that is driven by face weights and neck joints instead of a clock.
// This file describes what a .cavatar file *is* and reads one. core/load-avatar.ts puts it on the GPU.
//
// A zip of meta.json and one little-endian array per file (cumuli-avatar, docs/cavatar-format.md):
//
//   per splat    xyz, quat (wxyz), scale (linear), opacity (linear), rgb, skin (neck, head), group, count
//   per control  control (index into meta.controls), z1, z2 (omega, nu), dscale (log), dcolor
//
// `count` says how many control rows a splat has; the rows of all splats follow each other in splat order.
// This file imports nothing, so the tests can run it in node as it is.

const AVATAR_FORMAT = 'cavatar';
const AVATAR_VERSION = 2;

type AvatarJoints = { neck: [number, number, number]; head: [number, number, number] };

type AvatarFile = {
    count: number;
    rows: number;
    // names of the weights that drive it, in the order `control` indexes
    controls: string[];
    // for each value of `group`, the point those splats turn about; null when each turns in place
    pivots: ([number, number, number] | null)[];
    joints: AvatarJoints;
    xyz: Float32Array;
    quat: Float32Array;
    scale: Float32Array;
    opacity: Float32Array;
    rgb: Float32Array;
    skin: Float32Array;
    group: Uint8Array;
    // first control row of each splat, with the total at the end
    start: Uint32Array;
    control: Uint8Array;
    // half floats, as stored: the shader reads them without conversion
    z1: Uint16Array;
    z2: Uint16Array;
    dscale: Uint16Array;
    dcolor: Uint16Array;
};

const isAvatarFilename = (filename: string): boolean => filename.toLowerCase().endsWith('.cavatar');

const halfToFloat = (h: number): number => {
    const sign = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 31;
    const m = h & 1023;
    if (e === 0) return sign * m * 2 ** -24;
    if (e === 31) return m ? NaN : sign * Infinity;
    return sign * (1 + m / 1024) * 2 ** (e - 15);
};

const widen = (a: Uint16Array): Float32Array => {
    const out = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) out[i] = halfToFloat(a[i]);
    return out;
};

// `files` holds the unzipped entries by name.
const parseAvatar = (files: Map<string, Uint8Array>): AvatarFile => {
    const need = (name: string): Uint8Array => {
        const file = files.get(name);
        if (!file) throw new Error(`cavatar: ${name} is missing`);
        return file;
    };
    const meta = JSON.parse(new TextDecoder().decode(need('meta.json')));
    if (meta.format !== AVATAR_FORMAT || meta.version !== AVATAR_VERSION) {
        throw new Error(`cavatar: cannot read format ${meta.format} version ${meta.version}`);
    }
    const read = (name: string, type: string, per: number, rows: number) => {
        const spec = meta.arrays?.[name];
        if (!spec || spec.type !== type) throw new Error(`cavatar: ${name} should be ${type}, not ${spec?.type}`);
        const size = { u1: 1, f2: 2, f4: 4 }[type]!;
        const bytes = need(spec.file);
        if (bytes.byteLength !== rows * per * size) {
            throw new Error(`cavatar: ${name} holds ${bytes.byteLength} bytes, not ${rows * per * size}`);
        }
        // a copy, because an entry may start at an offset that the wider types cannot be read from
        const buffer = bytes.slice().buffer;
        if (type === 'u1') return new Uint8Array(buffer);
        return type === 'f2' ? new Uint16Array(buffer) : new Float32Array(buffer);
    };
    const n = meta.count as number;
    const half = (name: string, per: number) => widen(read(name, 'f2', per, n) as Uint16Array);
    const counts = read('count', 'u1', 1, n) as Uint8Array;
    const start = new Uint32Array(n + 1);
    for (let i = 0; i < n; i++) start[i + 1] = start[i] + counts[i];
    const rows = start[n];
    const control = read('control', 'u1', 1, rows) as Uint8Array;
    const controls = meta.controls as string[];
    if (control.some((c) => c >= controls.length)) throw new Error('cavatar: a control index is out of range');
    const row = (name: string, per: number) => read(name, 'f2', per, rows) as Uint16Array;
    return {
        count: n,
        rows,
        controls,
        pivots: (meta.groups as string[]).map((name) => meta.pivots?.[name] ?? null),
        joints: meta.joints,
        xyz: read('xyz', 'f4', 3, n) as Float32Array,
        quat: half('quat', 4),
        scale: half('scale', 3),
        opacity: half('opacity', 1),
        rgb: half('rgb', 3),
        skin: half('skin', 2),
        group: read('group', 'u1', 1, n) as Uint8Array,
        start,
        control,
        z1: row('z1', 6),
        z2: row('z2', 6),
        dscale: row('dscale', 3),
        dcolor: row('dcolor', 3)
    };
};

export { halfToFloat, isAvatarFilename, parseAvatar };
export type { AvatarFile, AvatarJoints };
