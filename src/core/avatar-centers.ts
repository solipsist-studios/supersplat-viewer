import { halfToFloat } from '../parsers/avatar';
import type { AvatarFile } from '../parsers/avatar';

import { evalAvatarCenters } from './avatar-math';
import type { CentersInput, Joints } from './avatar-math';

// Works out a posed avatar's splat centers in a worker, for the engine's CPU sorter (WebGL). On the main thread this
// held up frames: 60k splats cost 70 ms on an XREAL Aura with the first version of evalAvatarCenters.

type Request = { weights: Float32Array; joints: Joints; out: Float32Array };

// Runs inside the worker, from its source: it may use only its arguments.
const centersWorker = (evaluate: typeof evalAvatarCenters) => {
    let file: CentersInput | null = null;
    self.onmessage = (e: MessageEvent<CentersInput | Request>) => {
        if (!file) {
            file = e.data as CentersInput;
            return;
        }
        const { weights, joints, out } = e.data as Request;
        evaluate(file, weights, joints, out);
        self.postMessage(out, { transfer: [out.buffer] });
    };
};

class AvatarCenters {
    private readonly worker: Worker;
    private spare: Float32Array | null;

    // `ready` gets each result, valid during the call; `idle` follows when the next request can be made.
    constructor(file: AvatarFile, ready: (centers: Float32Array) => void, idle: () => void) {
        const source = `(${centersWorker.toString()})(${evalAvatarCenters.toString()})`;
        const url = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));
        this.worker = new Worker(url);
        URL.revokeObjectURL(url);
        this.spare = new Float32Array(file.count * 3);
        this.worker.onmessage = (e: MessageEvent<Float32Array>) => {
            ready(e.data);
            this.spare = e.data;
            idle();
        };
        this.worker.onerror = (e) => console.error('avatar: the sorter gets no new centers:', e.message);
        const { count, pivots, group, xyz, skin, start, control } = file;
        const z1 = Float32Array.from(file.z1, halfToFloat);
        const z2 = Float32Array.from(file.z2, halfToFloat);
        const input: CentersInput = { count, pivots, group, xyz, skin, start, control, z1, z2 };
        this.worker.postMessage(input, [z1.buffer, z2.buffer]);
    }

    // One request runs at a time.
    get busy() {
        return !this.spare;
    }

    request(weights: Float32Array, joints: Joints) {
        const out = this.spare;
        if (!out) return;
        this.spare = null;
        const message: Request = { weights, joints, out };
        this.worker.postMessage(message, [out.buffer]);
    }

    destroy() {
        this.worker.terminate();
    }
}

export { AvatarCenters };
