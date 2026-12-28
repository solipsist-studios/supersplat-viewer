import { EventHandler, Vec3, platform, revision as engineRevision, version as engineVersion } from 'playcanvas';
import type { Entity, Texture } from 'playcanvas';

import {
    createApp,
    createViewerState,
    initCanvas,
    isGsaf,
    isPrefetchable,
    loadContent,
    loadSkybox,
    measureCanvas,
    resizeCanvas
} from './app-setup';
import { MeshCollision, loadVoxelCollision } from './collision';
import type { Collision } from './collision';
import { initEmbed } from './embed';
import { loadGsaf } from './gsaf/gsaf-player';
import { EmbedInputDevice } from './input/devices/external';
import { initLocalization } from './localization';
import type { CreateViewerOptions } from './options';
import { persistPreferences, readPreferences } from './preferences';
import { Quality, resolutionScaleFor } from './quality';
import { importSettings } from './settings';
import type { Config, Global, ViewerHandle } from './types';
import { initPoster, initUI } from './ui';
import uiHtml from './ui.html';
import { Viewer } from './viewer';
import { version as appVersion } from '../package.json';

const createImage = (url: string) => {
    const img = new Image();
    img.src = url;
    return img;
};

// the options with every default applied
const resolveConfig = (options: CreateViewerOptions): Config => ({
    contentUrl: options.contentUrl,
    contentFilename: options.contentFilename,
    posterUrl: options.posterUrl,
    skyboxUrl: options.skyboxUrl,
    collisionUrl: options.collisionUrl,
    gsafDecoderUrl: options.gsafDecoderUrl,
    zstdDecoderUrl: options.zstdDecoderUrl,
    poster: options.poster ?? (options.posterUrl ? createImage(options.posterUrl) : undefined),
    contents:
        options.contents ??
        (isPrefetchable(options.contentUrl, options.contentFilename) ? fetch(options.contentUrl) : undefined),
    renderer: options.renderer,
    ui: options.ui ?? true,
    reticle: options.reticle ?? false,
    noanim: options.noanim ?? false,
    nofx: options.nofx ?? false,
    hpr: options.hpr,
    ministats: options.ministats ?? false,
    colorize: options.colorize ?? false,
    fullload: options.fullload ?? false,
    vr: options.vr ?? false,
    aa: options.aa,
    stochastic: options.stochastic ?? false,
    // the direct source reads the engine's own splat files, not the container a gsaf sequence
    // plays through; the work buffer source reads whatever the engine copied
    splatSource: isGsaf(options.contentUrl, options.contentFilename) ? 'workbuffer' : (options.splatSource ?? 'direct'),
    // The stochastic renderer's temporal passes assume splats move only with the camera: an
    // animated sequence would ghost in the accumulation, and the occlusion cull, which forgets the
    // previous frame's depth only when a node goes away, would test a frame against the one before
    // it, which keeps its allocation. An explicit variant still overrides both
    variant: isGsaf(options.contentUrl, options.contentFilename)
        ? `taa:off,cull:off,${options.variant ?? ''}`
        : (options.variant ?? ''),
    budget: options.budget,
    framesInFlight: options.framesInFlight ?? 2,
    heatmap: options.heatmap ?? false,
    debug: options.debug ?? false,
    lang: options.lang,
    transparent: options.transparent ?? false,
    embed: options.embed ?? false,
    hostInput: options.hostInput ?? false,
    xrHandling: options.xrHandling ?? true,
    position: options.position,
    scale: options.scale,
    sogstGpuDecode: options.sogstGpuDecode ?? true,
    sogstRotationDeg: options.sogstRotationDeg,
    animLoopMode: options.animLoopMode,
    exposeGlobals: options.exposeGlobals ?? false,
    onInfo: options.onInfo
});

const createViewer = async (options: CreateViewerOptions): Promise<ViewerHandle> => {
    const { container } = options;
    const config = resolveConfig(options);

    // the instance root. The canvas and the ui markup are siblings under it, which scopes
    // everything the viewer looks up or attaches in the dom; the viewer owns it outright, so
    // nothing on the host's own element is read or written, and destroy() removes it whole
    const root = document.createElement('div');
    root.className = 'sse-viewer';
    if (config.ui) {
        root.innerHTML = uiHtml;
    } else {
        root.appendChild(document.createElement('canvas'));
    }

    container.appendChild(root);
    const canvas = root.querySelector('canvas');

    // create events
    const events = new EventHandler();

    // the poster covers the hidden canvas from the first moment, before the graphics device
    // exists. It is part of the ui, so a headless instance shows the canvas from the start and
    // its host covers the wait however it likes
    if (config.poster && config.ui) {
        initPoster(root, config.poster, events);
    }

    // resolve settings after showing the poster, including a fetch started by the document
    const settingsJson =
        typeof options.settings === 'string' ? await (await fetch(options.settings)).json() : await options.settings;

    const preferences = readPreferences(platform.mobile);

    // size the canvas backbuffer before the graphics device is created, so the swap
    // chain and any backbuffer-sized resources start at the correct resolution instead
    // of being recreated on the first frame's resize. a hidden embed keeps the default
    // canvas size here; the resize observer sizes it on reveal. Whether the stochastic renderer
    // draws is only known once the device exists, so this guesses from the flag and the setting
    const stochastic = config.stochastic === 'off' ? false : config.stochastic !== false || preferences.performanceMode;
    resizeCanvas(canvas, measureCanvas(canvas), resolutionScaleFor(preferences.quality, stochastic));

    const { app, camera, renderer } = await createApp(canvas, config);

    // translate the markup and get this instance's string lookup, before the ui reads any
    const localize = initLocalization(config.lang, root);

    // shared with the embed entry point, so the defaults live in one place and the two
    // bundles cannot drift (a missing field reads as `undefined` at runtime)
    const state = createViewerState(events, config);

    // the budget, renderer and resolution decisions, from the Quality slider and the Performance
    // Mode setting and the device class
    const quality = new Quality(app, config, state, events, renderer);

    const global: Global = {
        app,
        settings: importSettings(settingsJson),
        config,
        state,
        events,
        camera,
        renderer,
        root,
        container,
        localize,
        quality,
        avatar: null
    };

    const disposeCanvas = initCanvas(global);

    // start the application
    app.start();

    camera.addComponent('camera');

    // a load continuation can outlive a destroy, so anything that resumes after an await checks
    // this before touching the app
    let destroyed = false;

    // Load model: a gsaf sequence plays through its own player, which the viewer's timeline drives;
    // every other content goes through loadContent, which picks the handler from the filename and
    // rejects an unrecognised extension without fetching the body
    const onProgress = (progress: number) => {
        state.progress = progress;
    };
    // aborted by the viewer's destroy, which lets a gsaf load release its worker mid-wait
    const loading = new AbortController();
    const sequenceLoad = isGsaf(config.contentUrl, config.contentFilename)
        ? loadGsaf(
              app,
              config.contents ?? fetch(config.contentUrl),
              config.gsafDecoderUrl,
              onProgress,
              loading.signal
          ).catch((err: Error) => {
              if (!destroyed) console.log(err);
              throw err;
          })
        : null;
    const gsplatLoad = sequenceLoad
        ? sequenceLoad.then((player) => player.entity)
        : loadContent(app, config, global, onProgress, () => destroyed);

    // Load skybox (continue without if it fails — e.g. CORS, 404)
    const skyboxLoad =
        config.skyboxUrl &&
        loadSkybox(app, config.skyboxUrl)
            .then((asset) => {
                app.scene.envAtlas = asset.resource as Texture;
            })
            .catch((err: Error) => {
                console.warn('Failed to load skybox:', err);
            });

    // Load collision data (type determined by file extension)
    let collisionLoad: Promise<Collision> | undefined;
    if (config.collisionUrl) {
        const ext = new URL(config.collisionUrl, location.href).pathname.split('.').pop()?.toLowerCase();
        if (ext === 'glb') {
            collisionLoad = MeshCollision.fromGlb(app, config.collisionUrl).catch((err: Error): null => {
                console.warn('Failed to load mesh collision:', err);
                return null;
            });
        } else {
            collisionLoad = loadVoxelCollision(config.collisionUrl).catch((err: Error): null => {
                console.warn('Failed to load voxel data:', err);
                return null;
            });
        }
    }

    // Load and play sound
    let disposeAudio: (() => void) | undefined;
    if (global.settings.soundUrl) {
        const sound = new Audio(global.settings.soundUrl);
        sound.crossOrigin = 'anonymous';
        const unlock = () => {
            if (sound) {
                sound.play();
            }
        };
        root.addEventListener('click', unlock, {
            capture: true,
            once: true
        });
        disposeAudio = () => {
            root.removeEventListener('click', unlock, { capture: true });
            sound.pause();
        };
    }

    // Create the viewer
    const viewer = new Viewer(global, gsplatLoad, skyboxLoad, collisionLoad, sequenceLoad);
    viewer.onDestroy(persistPreferences(events));
    viewer.onDestroy(() => quality.destroy());

    // Enable the host-page bridge when embedded
    if (config.embed) {
        initEmbed(global, viewer);
    }

    // Position and scale the content entity: splats are authored at arbitrary origins and
    // scales. Re-applied when an XR session ends, so the page view always returns to the
    // configured transform whatever happened during the session.
    if (config.position || config.scale) {
        const { position, scale } = config;
        let contentEntity: Entity | null = null;
        const applyTransform = () => {
            if (!contentEntity) return;
            if (position) contentEntity.setLocalPosition(position[0], position[1], position[2]);
            if (scale) contentEntity.setLocalScale(scale[0], scale[1], scale[2]);
        };
        gsplatLoad
            .then((entity) => {
                contentEntity = entity;
                applyTransform();
                app.renderNextFrame = true;
            })
            .catch(() => {
                /* a load failure is reported through state */
            });
        const xrEnd = app.xr?.on('end', () => {
            applyTransform();
            app.renderNextFrame = true;
        });
        viewer.onDestroy(() => xrEnd?.off());
    }

    // Host-fed input flows through the shared controller pipeline. The input controller exists
    // once loading completes, so the device is registered on the first frame; deltas queued
    // before then wait in the device.
    const hostInputDevice = new EmbedInputDevice();
    events.once('firstFrame', () => {
        viewer.inputController?.extraDevices.push(hostInputDevice);
    });

    const cameraTarget = new Vec3();

    const avatar = () => {
        if (!global.avatar) {
            throw new Error('No avatar is loaded: face weights need .cavatar content');
        }
        return global.avatar;
    };

    const handle: ViewerHandle = {
        app,
        state,
        events,
        annotations: global.settings.annotations,
        captureFrame: (captureOptions) => viewer.captureFrame(captureOptions),
        seek: (time) => viewer.seek(time),
        frameScene: () => viewer.frameScene(),
        resetCamera: () => viewer.resetCamera(),
        toggleWalk: () => viewer.toggleWalk(),
        selectAnnotation: (index) => viewer.selectAnnotation(index),
        setMoveInput: (x, z) => viewer.setMoveInput(x, z),
        requestFullscreen: () => viewer.requestFullscreen(),
        exitFullscreen: () => viewer.exitFullscreen(),
        startXR: (mode) => viewer.startXR(mode),
        endXR: () => viewer.endXR(),
        getCameraPose: () => {
            // the camera manager is only assigned when loading completes
            const active = viewer.cameraManager?.camera;
            if (!active) {
                return null;
            }
            active.calcFocusPoint(cameraTarget);
            return {
                position: [active.position.x, active.position.y, active.position.z],
                target: [cameraTarget.x, cameraTarget.y, cameraTarget.z],
                fov: active.fov
            };
        },
        input: (deltas) => {
            if (deltas.rotate) {
                hostInputDevice.queueRotate(deltas.rotate[0], deltas.rotate[1]);
            }
            if (typeof deltas.zoom === 'number') {
                hostInputDevice.queueZoom(deltas.zoom);
            }
            app.renderNextFrame = true;
        },
        get faceControls() {
            return global.avatar?.file.controls ?? [];
        },
        setFaceWeights: (weights) => avatar().setWeights(weights),
        setHeadPose: ({ neck = [0, 0, 0, 1], head = [0, 0, 0, 1] }) => avatar().setPose(neck, head),
        destroy: () => viewer.destroy()
    };

    // The built-in controls use the same handle returned to an embedding host.
    const disposeUI = config.ui
        ? initUI(
              global,
              handle,
              () => viewer.picker,
              () => viewer.cameraManager?.transitionProgress() ?? 1
          )
        : null;
    viewer.onDestroy(() => {
        destroyed = true;
        loading.abort();
    });
    viewer.onDestroy(disposeCanvas);
    if (disposeUI) {
        viewer.onDestroy(disposeUI);
    }
    if (disposeAudio) {
        viewer.onDestroy(disposeAudio);
    }

    return handle;
};

console.log(`SuperSplat Viewer v${appVersion} | Engine v${engineVersion} (${engineRevision})`);

export type { CaptureResult } from './capture';
export type { CreateViewerOptions, ViewerAssets, ViewerFlags } from './options';
export type { CameraPose, CaptureOptions, QualityLevel, ViewerHandle, ViewerState, XrMode } from './types';
export { createViewer };
