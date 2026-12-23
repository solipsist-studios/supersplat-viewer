import type { Entity, AppBase } from 'playcanvas';

import { ASOG_CHUNK_GLSL, ASOG_CHUNK_WGSL, AsogPlayer } from 'animated-sog/playcanvas';

import { ClockAnimation } from '../animation/clock-animation';
import { readAsogAudio } from '../parsers/asog-audio';
import type { Config, Global } from '../types';

import { attachClipAudio } from './clip-audio';

// .asog loading: animated-sog's own PlayCanvas player (MIT, github.com/arrival-space/animated-sog, `animated-sog/playcanvas`)
// decodes the file while it downloads and moves the splats in a work-buffer modifier. It reads its clock from a function, so it
// is handed the viewer's `state.animationTime`; this module adds the viewer's transport (ClockAnimation: play, pause, loop mode,
// speed, the timeline) and the entity the rest of the viewer looks for.
//
// The player stands a clip up with a half turn about z, as TRiGS files are y down. A .sogst or .trigsbin here carries its whole
// rotation in `sogstRotationDeg` (Studio computes it from the rig), so the player's own turn is undone and the entity named
// 'gsplat' carries the configured one, the same as for those formats.
//
// Its sound is off: it is placed for one speed and one direction, and this viewer has both a speed and a bounce. The file's sound is
// read on its own and follows the transport like that of a .sogst (clip-audio.ts).
//
// The player needs the engine's unified gsplat renderer and some of its internals (it names PlayCanvas 2.22.6 and later).

// Some Adreno GPUs (seen on a 640) keep only 16 bits of a uint held in a struct member, even a highp one. The engine's
// `splat.index` is such a member, so on those GPUs every splat past 65535 reads another splat's motion and the clip bursts
// apart. `splat.uv` is computed before it is stored and stays correct, so the index is rebuilt from it.
const SPLAT_INDEX_READ = 'int i = int(splat.index);';
const SPLAT_INDEX_FROM_UV = 'int i = splat.uv.y * int(splatTextureSize) + splat.uv.x;';

const loadAsog = async (
    app: AppBase,
    config: Config,
    global: Global,
    onProgress: (progress: number) => void
): Promise<Entity> => {
    const { state, events } = global;
    const player = await AsogPlayer.load(app, config.contentUrl, app.root, {
        audio: false,
        getTime: () => state.animationTime,
        onProgress: (p: number) => onProgress(Math.min(100, Math.trunc(p * 100)))
    });
    // the viewer looks for the gsplat component on the entity this returns, so that is the player's own entity
    const root = player.entity!;
    root.name = 'gsplat';
    if (ASOG_CHUNK_GLSL.includes(SPLAT_INDEX_READ)) {
        root.gsplat!.setWorkBufferModifier({
            glsl: ASOG_CHUNK_GLSL.replace(SPLAT_INDEX_READ, SPLAT_INDEX_FROM_UV),
            wgsl: ASOG_CHUNK_WGSL
        });
    } else {
        console.warn('asog: the motion shader changed; check that it no longer reads splat.index on Adreno GPUs');
    }
    const [x, y, z] = config.sogstRotationDeg ?? [0, 0, 0];
    root.setLocalEulerAngles(x, y, z);

    // the same material settings setupSplatAnim gives every animated clip
    const material = root.gsplat?.material;
    if (material) {
        material.setDefine('GSPLAT_AA', config.aa);
        material.setParameter('alphaClip', 1 / 1024);
        material.setParameter('alphaClipForward', 1 / 1024);
    }

    const animation = new ClockAnimation(player.duration);
    const detach = animation.attach(global);

    // Set synchronously (not deferred to 'firstFrame') so CameraManager, constructed right after this resolves, already knows the
    // content is 4DGS and skips its camera-anim-track defaults.
    state.has4DAnimation = true;
    state.hasAnimation = true;
    const onFirstFrame = () => {
        state.animationDuration = animation.duration;
    };
    events.once('firstFrame', onFirstFrame);

    let destroyed = false;
    root.once('destroy', () => {
        destroyed = true;
        detach();
        events.off('firstFrame', onFirstFrame);
        player.destroy();
    });
    readAsogAudio(config.contentUrl)
        .then((audio) => audio && !destroyed && attachClipAudio(global, audio.bytes, audio.mime))
        .catch((err: Error) => console.warn("The clip's sound could not be read; it plays without it.", err));
    return root;
};

export { loadAsog };
