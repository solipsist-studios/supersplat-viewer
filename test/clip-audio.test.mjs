import assert from 'node:assert/strict';
import { registerHooks } from 'node:module';
import { describe, it } from 'node:test';

// The viewer's modules import each other without an extension, which its bundler resolves and node does not.
registerHooks({
    resolve(specifier, context, next) {
        try {
            return next(specifier, context);
        } catch (err) {
            if (specifier.startsWith('.')) return next(`${specifier}.ts`, context);
            throw err;
        }
    }
});
const { ClipAudio } = await import('../src/core/clip-audio.ts');
const { SogstGroupAssembler } = await import('../src/core/sogst-group-assembler.ts');
const { readAsogAudio } = await import('../src/parsers/asog-audio.ts');

class Emitter extends EventTarget {
    handlers = new Map();
    on(name, fn) {
        this.handlers.set(fn, name);
    }
    off(name, fn) {
        this.handlers.delete(fn);
    }
    fire(name, ...args) {
        for (const [fn, n] of [...this.handlers]) if (n === name) fn(...args);
    }
}

// A context whose clock the test turns, and which remembers what was started and stopped.
class FakeContext {
    currentTime = 0;
    state = 'suspended';
    outputLatency = 0;
    destination = {};
    sources = [];
    resume() {
        this.state = 'running';
        return Promise.resolve();
    }
    close() {
        this.state = 'closed';
        return Promise.resolve();
    }
    createGain() {
        return { gain: { value: 1, setTargetAtTime: () => 0 }, connect: (n) => n, disconnect: () => 0 };
    }
    createBufferSource() {
        const source = {
            playbackRate: { value: 1 },
            stopped: false,
            connect: (n) => n,
            disconnect: () => 0,
            start: (when, offset) => Object.assign(source, { offset, at: this.currentTime }),
            stop: () => {
                source.stopped = true;
            }
        };
        this.sources.push(source);
        return source;
    }
}

const DURATION = 4;
const DT = 1 / 60;

const setup = ({ unlocked = true, length = DURATION, latency = 0 } = {}) => {
    const app = new Emitter();
    const events = new Emitter();
    const page = Object.assign(new EventTarget(), { hidden: false });
    const target = new EventTarget();
    const context = new FakeContext();
    context.outputLatency = latency;
    const state = {
        animationTime: 0,
        animationPaused: false,
        animationSpeed: 1,
        animationLoopMode: 'repeat',
        hasSound: false,
        muted: false
    };
    let clock = 0;
    let direction = 1;
    const audio = new ClipAudio(
        { app, events, state },
        { createContext: () => context, unlocked: () => unlocked, now: () => clock * 1000, target, page }
    );
    // one frame, the way ClockAnimation and the .sogst driver move the clip
    const frame = (dt = DT, held = false) => {
        clock += dt;
        context.currentTime += dt;
        if (!state.animationPaused && !held) {
            let t = state.animationTime + dt * state.animationSpeed * direction;
            if (t > DURATION) {
                if (state.animationLoopMode === 'pingpong') {
                    t = 2 * DURATION - t;
                    direction = -1;
                } else t %= DURATION;
            } else if (t < 0) {
                t = -t;
                direction = 1;
            }
            state.animationTime = t;
        }
        app.fire('update', dt);
    };
    const run = (seconds, held) => {
        for (let i = 0; i < Math.round(seconds / DT); i++) frame(DT, held);
    };
    const current = () => context.sources.filter((s) => !s.stopped);
    const heard = () => {
        const [s] = current();
        return s.offset + (context.currentTime - s.at) * s.playbackRate.value;
    };
    audio.use({ duration: length });
    return { app, events, page, target, context, state, audio, frame, run, current, heard };
};

const close = (a, b, within = 0.02) => assert.ok(Math.abs(a - b) <= within, `${a} is not ${b}`);

describe('clip sound', () => {
    it('starts once and stays with the picture without being touched', () => {
        const t = setup();
        assert.equal(t.state.hasSound, true);
        t.run(3);
        assert.equal(t.context.sources.length, 1);
        close(t.heard(), t.state.animationTime);
    });

    it('starts again with every loop', () => {
        const t = setup();
        t.run(DURATION * 2.5);
        assert.equal(t.context.sources.length, 3);
        assert.equal(t.current().length, 1);
        close(t.heard(), t.state.animationTime);
    });

    it('waits for a gesture, then joins at the place the clip has reached', () => {
        const t = setup({ unlocked: false });
        t.run(1);
        assert.equal(t.context.sources.length, 0);
        t.target.dispatchEvent(new Event('pointerdown'));
        t.run(0.5);
        close(t.context.sources[0].offset, 1, 0.05);
        close(t.heard(), t.state.animationTime);
    });

    it('is quiet while paused, and picks up where the clip does', () => {
        const t = setup();
        t.run(1);
        t.state.animationPaused = true;
        t.run(0.5);
        assert.equal(t.current().length, 0);
        t.state.animationPaused = false;
        t.run(0.5);
        close(t.heard(), t.state.animationTime);
    });

    it('follows a jump, even a small one', () => {
        const t = setup();
        t.run(1);
        for (const to of [3, 3.03]) {
            t.state.animationTime = to;
            t.events.fire('scrubAnim', to);
            t.frame();
            close(t.heard(), t.state.animationTime);
        }
        assert.equal(t.context.sources.length, 3);
    });

    it('runs at the speed of the clip', () => {
        const t = setup();
        t.run(0.5);
        t.state.animationSpeed = 0.5;
        t.run(2);
        assert.equal(t.current()[0].playbackRate.value, 0.5);
        assert.equal(t.context.sources.length, 2);
        close(t.heard(), t.state.animationTime);
    });

    it('is silent on the way back of a bounce', () => {
        const t = setup();
        t.state.animationLoopMode = 'pingpong';
        t.run(DURATION + 1);
        assert.equal(t.current().length, 0);
        t.run(DURATION);
        assert.equal(t.current().length, 1);
        close(t.heard(), t.state.animationTime);
    });

    it('stops while the clip is held up, and when the page is hidden', () => {
        const t = setup();
        t.run(1);
        t.run(0.5, true);
        assert.equal(t.current().length, 0);
        t.run(0.2);
        assert.equal(t.current().length, 1);
        t.page.hidden = true;
        t.page.dispatchEvent(new Event('visibilitychange'));
        assert.equal(t.current().length, 0);
    });

    it('can be muted, ends before a longer clip does, and allows for the output delay', () => {
        const t = setup({ length: 2, latency: 0.1 });
        t.run(1);
        close(t.heard(), t.state.animationTime + 0.1);
        t.state.muted = true;
        t.frame();
        assert.equal(t.current().length, 0);
        t.state.muted = false;
        t.run(0.3);
        assert.equal(t.current().length, 1);
        t.run(1.2);
        assert.equal(t.current().length, 0);
    });

    it('is put back when it drifts, and leaves nothing behind', () => {
        const t = setup();
        t.run(1);
        t.context.currentTime += 0.2;
        t.frame();
        assert.equal(t.context.sources.length, 2);
        close(t.heard(), t.state.animationTime);
        t.audio.destroy();
        assert.equal(t.current().length, 0);
        assert.equal(t.context.state, 'closed');
        assert.equal(t.app.handlers.size + t.events.handlers.size, 0);
    });
});

const meta = (extra = {}) => ({
    format: 'sogst',
    version: 1,
    count: 3,
    means: { mins: [0, 0, 0], maxs: [1, 1, 1], files: ['means_l.webp', 'means_u.webp'] },
    quats: { files: ['quats.webp'] },
    scales: { codebook: [0], files: ['scales.webp'] },
    sh0: { codebook: [0], files: ['sh0.webp'] },
    motion: { mins: [0, 0, 0], maxs: [1, 1, 1], files: ['motion_l.webp', 'motion_u.webp'] },
    trbf: { center_codebook: [0], sigma_codebook: [0], files: ['trbf.webp'] },
    time: { min: 0, max: 1, fps: 30 },
    segments: { duration: 0.5, persistent: [0, 1], list: [{ t0: 0, t1: 1, range: [1, 3] }] },
    streams: {
        persistent: 'persistent',
        segments: ['seg_000'],
        reveal_bytes: 1,
        geometry_bytes: 1,
        sh_deferred: false
    },
    ...extra
});
const SOUND = { audio: { mime: 'audio/mpeg', files: ['audio.mp3'] } };
const FILES = ['means_l', 'means_u', 'quats', 'scales', 'sh0', 'motion_l', 'motion_u', 'trbf'].map((n) => `${n}.webp`);

// Feed entries to an assembler: the steps, and the units a cache would keep.
const assemble = (entries) => {
    const assembler = new SogstGroupAssembler();
    const steps = [];
    const units = [];
    const take = ({ step, unit }) => {
        if (step) steps.push(step);
        if (unit) units.push(unit);
    };
    entries.forEach(([name, bytes], i) => take(assembler.accept(name, bytes, i * 100)));
    take(assembler.finish());
    return { steps, units };
};

const archive = (manifest, soundAt) => {
    const entries = [['meta.json', new TextEncoder().encode(JSON.stringify(manifest))]];
    for (const prefix of ['persistent', 'seg_000']) {
        FILES.forEach((name, i) => entries.push([`${prefix}/${name}`, new Uint8Array([i])]));
    }
    if (soundAt !== undefined) entries.splice(soundAt, 0, ['audio.mp3', new Uint8Array([7, 8, 9])]);
    return entries;
};

describe('the soundtrack of a streamed .sogst', () => {
    const kinds = (steps) => steps.map((s) => s.kind);

    for (const [where, at] of [
        ['after the manifest', 1],
        ['inside a group', 5],
        ['at the end', 17]
    ]) {
        it(`is found ${where}, and is there again in a replay of the cache`, () => {
            const { steps, units } = assemble(archive(meta(SOUND), at));
            const audio = steps.find((s) => s.kind === 'audio');
            assert.deepEqual([...audio.bytes], [7, 8, 9]);
            assert.equal(audio.mime, 'audio/mpeg');
            assert.deepEqual(
                kinds(steps).filter((k) => k !== 'audio'),
                ['meta', 'group', 'group']
            );
            const replayed = assemble(units.flat().map((e) => [e.name, new Uint8Array(e.bytes)]));
            assert.deepEqual(kinds(replayed.steps), kinds(steps));
            assert.deepEqual([...replayed.steps.find((s) => s.kind === 'audio').bytes], [7, 8, 9]);
        });
    }

    it('changes nothing for a clip without one, nor for a stray file of that name', () => {
        assert.deepEqual(kinds(assemble(archive(meta())).steps), ['meta', 'group', 'group']);
        assert.deepEqual(kinds(assemble(archive(meta(), 1)).steps), ['meta', 'group', 'group']);
    });
});

describe('the soundtrack of an .asog', () => {
    const file = (audio) => {
        const manifest = new TextEncoder().encode(
            JSON.stringify({
                format: 'asog',
                streams: [],
                ...(audio && { audio: { mime: 'audio/mpeg', byteOffset: 8, byteLength: 3 } })
            })
        );
        const bytes = new Uint8Array(256 + 11);
        bytes.set(new TextEncoder().encode('ASOG'));
        const view = new DataView(bytes.buffer);
        [64, manifest.length, 256, 11].forEach((v, i) => view.setBigUint64(16 + 8 * i, BigInt(v), true));
        bytes.set(manifest, 64);
        bytes.set([7, 8, 9], 264);
        return bytes.buffer;
    };
    const server = (buffer, ranges) => {
        const asked = [];
        const fetcher = (url, { headers }) => {
            asked.push(headers.Range);
            const [from, to] = headers.Range.slice(6).split('-').map(Number);
            return Promise.resolve(
                ranges
                    ? new Response(buffer.slice(from, to + 1), { status: 206 })
                    : new Response(buffer.slice(0), { status: 200 })
            );
        };
        return { asked, fetcher };
    };

    it('is read in three small pieces, or from the whole file where ranges are not answered', async () => {
        for (const ranges of [true, false]) {
            const { asked, fetcher } = server(file(true), ranges);
            const audio = await readAsogAudio('x.asog', fetcher);
            assert.deepEqual([...new Uint8Array(audio.bytes)], [7, 8, 9]);
            assert.equal(audio.mime, 'audio/mpeg');
            assert.equal(asked.length, ranges ? 3 : 1);
        }
    });

    it('is absent from a silent clip, and another kind of file is refused', async () => {
        assert.equal(await readAsogAudio('x.asog', server(file(false), true).fetcher), null);
        await assert.rejects(readAsogAudio('x.asog', server(new ArrayBuffer(300), true).fetcher), /not an .asog/);
    });
});
