import { Entity, GSplatData, GSplatResource, Vec3 } from 'playcanvas';
import type { AppBase } from 'playcanvas';

import { parseAvatar } from '../parsers/avatar';
import type { AvatarFile } from '../parsers/avatar';
import type { Config, Global } from '../types';

import { AvatarCenters } from './avatar-centers';
import { jointTransforms, REST_POSE } from './avatar-math';
import type { AvatarPose, Quat4 } from './avatar-math';
import { bindAvatarModifier, createAvatarTextures, setAvatarParams } from './avatar-motion';
import { inflateRaw, parseZipEntries } from './zip';

// .cavatar loading: a GSplatResource at rest, the motion textures of avatar-motion.ts, and an AvatarPlayer that turns
// face weights and joint rotations into uniforms. Nothing is uploaded per frame.

const SH_C0 = 0.28209479177387814;
// Least time between two refreshes of the CPU sorter's centers (WebGL).
const CENTERS_INTERVAL_MS = 120;

const PROPERTIES = 'x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split(' ');

const gsplatData = (count: number, column: (name: string) => Float32Array) =>
    new GSplatData([
        {
            name: 'vertex',
            count,
            properties: PROPERTIES.map((name) => ({
                name,
                type: 'float' as const,
                byteSize: 4,
                storage: column(name)
            }))
        }
    ]);

// The rest splats in PLY convention (log scale, logit opacity, wxyz rotation), which the engine builds textures from.
const restData = (file: AvatarFile) => {
    const pick = (a: Float32Array, per: number, k: number, map = (v: number) => v) => {
        const out = new Float32Array(file.count);
        for (let i = 0; i < out.length; i++) out[i] = map(a[i * per + k]);
        return out;
    };
    const logit = (v: number) => {
        const o = Math.min(Math.max(v, 1e-5), 1 - 1e-5);
        return Math.log(o / (1 - o));
    };
    return gsplatData(file.count, (name) => {
        const k = Number(name.slice(-1));
        if (name.startsWith('f_dc')) return pick(file.rgb, 3, k, (v) => (v - 0.5) / SH_C0);
        if (name.startsWith('scale')) return pick(file.scale, 3, k, (v) => Math.log(Math.max(v, 1e-9)));
        if (name.startsWith('rot')) return pick(file.quat, 4, k);
        if (name === 'opacity') return pick(file.opacity, 1, 0, logit);
        return pick(file.xyz, 3, 'xyz'.indexOf(name));
    });
};

class AvatarPlayer {
    readonly file: AvatarFile;
    private readonly global: Global;
    private readonly entity: Entity;
    private readonly weights: Float32Array;
    private readonly index: Map<string, number>;
    private pose: AvatarPose = REST_POSE;
    private centers: AvatarCenters | null = null;
    private stale = false;
    private timer: ReturnType<typeof setTimeout> | null = null;
    private sortedAt = 0;

    constructor(global: Global, entity: Entity, file: AvatarFile) {
        this.global = global;
        this.entity = entity;
        this.file = file;
        this.weights = new Float32Array(file.controls.length);
        this.index = new Map(file.controls.map((name, i) => [name, i]));
        this.apply();
        entity.once('destroy', () => {
            if (this.timer !== null) clearTimeout(this.timer);
            this.centers?.destroy();
            if (global.avatar === this) global.avatar = null;
        });
    }

    // A weight that is not named is 0, so each call describes the whole face.
    setWeights(weights: Readonly<Record<string, number>>) {
        this.weights.fill(0);
        for (const [name, value] of Object.entries(weights)) {
            const i = this.index.get(name);
            if (i !== undefined && Number.isFinite(value)) this.weights[i] = Math.min(Math.max(value, 0), 1);
        }
        this.apply();
    }

    setPose(neck: Quat4, head: Quat4) {
        const unit = (q: Quat4): Quat4 => {
            const l = Math.hypot(...q);
            if (!(l > 0) || !Number.isFinite(l))
                throw new Error('setHeadPose: a rotation must be a finite, non-zero quaternion');
            return [q[0] / l, q[1] / l, q[2] / l, q[3] / l];
        };
        this.pose = { neck: unit(neck), head: unit(head) };
        this.apply();
    }

    private apply() {
        setAvatarParams(this.entity, this.file, this.weights, this.pose);
        this.global.app.renderNextFrame = true;
        if (!this.global.app.graphicsDevice.isWebGPU) this.scheduleSort();
    }

    // On WebGPU the engine sorts what the shader wrote. On WebGL it sorts `resource.centers` on the CPU, which this
    // brings up to date, at a limited rate and once more after the last change.
    private scheduleSort() {
        this.stale = true;
        if (this.timer !== null || this.centers?.busy) return;
        const wait = Math.max(0, CENTERS_INTERVAL_MS - (performance.now() - this.sortedAt));
        this.timer = setTimeout(() => {
            this.timer = null;
            this.stale = false;
            this.sortedAt = performance.now();
            this.centers ??= new AvatarCenters(
                this.file,
                (centers) => this.sort(centers),
                () => this.stale && this.scheduleSort()
            );
            this.centers.request(this.weights, jointTransforms(this.file, this.pose));
        }, wait);
    }

    private sort(centers: Float32Array) {
        const resource = this.entity.gsplat?.resource as GSplatResource | undefined;
        if (!resource?.centers) return;
        (resource.centers as Float32Array).set(centers);
        resource.centersVersion++;
        this.global.app.renderNextFrame = true;
    }
}

const loadAvatar = async (
    app: AppBase,
    config: Config,
    global: Global,
    buffer: ArrayBuffer,
    onProgress: (progress: number) => void
): Promise<Entity> => {
    const files = new Map<string, Uint8Array>();
    await Promise.all(
        parseZipEntries(buffer).map(async (e) => {
            files.set(e.filename, e.deflated ? await inflateRaw(e.data) : e.data);
        })
    );
    onProgress(60);
    const file = parseAvatar(files);
    const resource = new GSplatResource(app.graphicsDevice, restData(file));
    // the engine has made its textures; keep only the count and property names
    resource.gsplatData = gsplatData(file.count, () => new Float32Array(0));
    createAvatarTextures(resource, file);
    // room for a turned head
    resource.aabb.halfExtents.add(new Vec3(0.05, 0.05, 0.05));

    const entity = new Entity('gsplat');
    entity.addComponent('gsplat', {});
    bindAvatarModifier(entity);
    entity.gsplat!.resource = resource;
    app.root.addChild(entity);
    const material = entity.gsplat!.material;
    if (material) {
        material.setDefine('GSPLAT_AA', config.aa);
        material.setParameter('alphaClip', 1 / 255);
        material.setParameter('alphaClipForward', 1 / 255);
    }
    global.avatar = new AvatarPlayer(global, entity, file);
    onProgress(100);
    return entity;
};

export { loadAvatar };
export type { AvatarPlayer };
