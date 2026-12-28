import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

// The reader and the CPU model are plain TypeScript with no engine imports, so node runs them as they are.
import { evalAvatarCenters, evalAvatarSplat, jointTransforms } from '../src/core/avatar-math.ts';
import { inflateRaw, parseZipEntries } from '../src/core/zip.ts';
import { halfToFloat, isAvatarFilename, parseAvatar } from '../src/parsers/avatar.ts';

const fixture = (name) => readFileSync(fileURLToPath(new URL(`./fixtures/avatar/${name}`, import.meta.url)));
const zip = fixture('small.cavatar');
const files = new Map();
for (const e of parseZipEntries(zip.buffer.slice(zip.byteOffset, zip.byteOffset + zip.byteLength))) {
    files.set(e.filename, e.deflated ? await inflateRaw(e.data) : e.data);
}
const file = parseAvatar(files);
const expected = JSON.parse(fixture('expected.json').toString());
const widen = (a) => Float32Array.from(a, halfToFloat);
const rows = { z1: widen(file.z1), z2: widen(file.z2), dscale: widen(file.dscale), dcolor: widen(file.dcolor) };
const xyzw = ([w, x, y, z]) => [x, y, z, w];
const near = (got, want, tolerance, what) =>
    got.forEach((v, k) => assert.ok(Math.abs(v - want[k]) < tolerance, `${what}[${k}]: ${v}, expected ${want[k]}`));

describe('.cavatar reader', () => {
    it('names the file by its extension', () => {
        assert.equal(isAvatarFilename('a/Head.CAVATAR'), true);
        assert.equal(isAvatarFilename('head.ply'), false);
    });

    it('reads the splats and their control rows', () => {
        assert.equal(file.count, expected.count);
        assert.equal(file.rows, expected.rows);
        assert.equal(file.controls.length, 52);
        assert.equal(file.start[file.count], file.rows);
    });

    it('refuses another version, a missing array and a short one', () => {
        const meta = JSON.parse(new TextDecoder().decode(files.get('meta.json')));
        const withMeta = (m) => new Map(files).set('meta.json', new TextEncoder().encode(JSON.stringify(m)));
        assert.throws(() => parseAvatar(withMeta({ ...meta, version: 99 })), /version 99/);
        const without = new Map(files);
        without.delete('z1.bin');
        assert.throws(() => parseAvatar(without), /z1.bin is missing/);
        assert.throws(() => parseAvatar(new Map(files).set('xyz.bin', new Uint8Array(12))), /xyz holds 12 bytes/);
    });
});

describe('the avatar model on the CPU', () => {
    it('matches cumuli_avatar.model.evaluate for every splat', () => {
        for (const c of expected.cases) {
            const joints = jointTransforms(file, { neck: xyzw(c.neck), head: xyzw(c.head) });
            for (let i = 0; i < file.count; i++) {
                const s = evalAvatarSplat(file, rows, i, c.weights, joints);
                near(s.center, c.xyz[i], 1e-6, 'center');
                near(s.logScale, c.logScale[i], 1e-5, 'logScale');
                near(s.color, c.color[i], 1e-5, 'color');
                const want = xyzw(c.quat[i]);
                const same = Math.abs(s.rotation.reduce((sum, v, k) => sum + v * want[k], 0));
                assert.ok(same > 1 - 1e-6, `rotation of splat ${i}: ${same}`);
            }
        }
    });

    it('gives the sorter the same centers, also from its source alone', () => {
        // a worker gets the function as text, so it must not lean on this module
        const fromSource = new Function(`return ${evalAvatarCenters.toString()}`)();
        for (const c of expected.cases) {
            const joints = jointTransforms(file, { neck: xyzw(c.neck), head: xyzw(c.head) });
            for (const evaluate of [evalAvatarCenters, fromSource]) {
                const out = new Float32Array(file.count * 3);
                evaluate({ ...file, z1: rows.z1, z2: rows.z2 }, c.weights, joints, out);
                near(Array.from(out), c.xyz.flat(), 1e-6, 'centers');
            }
        }
    });
});
