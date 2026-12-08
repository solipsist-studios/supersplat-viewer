/* eslint-disable no-unused-vars */
interface Window {
    // Handoff from the document's inline bootstrap to the module: createViewer's options minus
    // the container and the settings. `settings` is a plain object when the embedder inlined
    // one into the #sse-bootstrap block, and a promise of the fetched json otherwise.
    sse: {
        options: Omit<import('./src/options').CreateViewerOptions, 'container' | 'settings'>,
        settings: object | Promise<object>
    }

    firstFrame?: () => void;

    app?: import('playcanvas').AppBase;

    scrubTo?: (time: number) => Promise<void>;

    captureFrame?: (options?: { time?: number; width?: number; height?: number; supersample?: number }) => Promise<{ width: number; height: number; data: string }>;

    animationDuration?: number;

    // Embed mode: start an XR session. Exposed as a window function so a
    // same-origin host can call it SYNCHRONOUSLY from its own click handler —
    // WebKit tracks user activation per call stack, so a postMessage task hop
    // would lose the gesture and requestSession would be rejected.
    startXr?: (mode: 'AR' | 'VR') => void;

    getCameraState?: () => {
        position: [number, number, number];
        angles: [number, number, number];
        distance: number;
        fov: number;
        mode: 'orbit' | 'anim' | 'fly' | 'walk';
    };

    setCameraState?: (snapshot: {
        position: [number, number, number];
        angles: [number, number, number];
        distance: number;
        fov: number;
        mode: 'orbit' | 'anim' | 'fly' | 'walk';
    }) => void;
}

declare module 'playcanvas/scripts/esm/xr/xr-controllers.mjs' {
    const XrControllers: typeof pc.Script;
    export { XrControllers };
}

declare module 'playcanvas/scripts/esm/xr/xr-navigation.mjs' {
    const XrNavigation: typeof pc.Script;
    export { XrNavigation };
}

declare module 'playcanvas/scripts/esm/parsers/spz-parser.mjs' {
    class SpzParser {
        constructor(app: pc.AppBase);
        canParse(context: { ext: string }): boolean;
        load(
            url: string | { load: string; original: string },
            callback: (err: string | null, resource?: unknown) => void,
            asset?: pc.Asset
        ): void;
    }
    export { SpzParser };
}

declare module 'playcanvas/scripts/esm/xr/xr-manipulation.mjs' {
    class XrManipulation extends pc.Script {
        target: pc.Entity | null;
        scalePivot: 'feet' | 'hands';
        reset(): void;
    }
    export { XrManipulation };
}

declare module '*.html' {
    const content: string;
    export default content;
}

declare module '*.css' {
    const content: string;
    export default content;
}

declare module '*.js' {
    const content: string;
    export default content;
}

declare module '*.wasm' {
    const content: string;
    export default content;
}

// animated-sog ships JavaScript with JSDoc only; this is the part the viewer uses.
declare module 'animated-sog/playcanvas' {
    export const ASOG_CHUNK_GLSL: string;
    export const ASOG_CHUNK_WGSL: string;
    export class AsogPlayer {
        static load(app: pc.AppBase, source: string | URL | Response | Blob | ArrayBuffer | ArrayBufferView, parent: pc.Entity, options?: {
            getTime?: () => number;
            audio?: boolean;
            volume?: number;
            positional?: boolean;
            layers?: number[];
            onProgress?: (progress: number) => void;
            name?: string;
        }): Promise<AsogPlayer>;
        entity: pc.Entity | null;
        duration: number;
        numSplats: number;
        time: number;
        bounds: { min: number[]; max: number[] } | null;
        destroy(): void;
    }
}

// Engine internals the .sogst sorter (src/core/sogst-sorter.ts) builds its
// worker from. Not part of the engine's public API: they are imported by
// path from the package's build tree, and only their source text and the
// bin-weight helper the worker needs are used.
declare module 'playcanvas/build/playcanvas/src/scene/gsplat-unified/gsplat-unified-sort-worker.js' {
    export function UnifiedSortWorker(): void;
}

declare module 'playcanvas/build/playcanvas/src/scene/gsplat-unified/gsplat-sort-bin-weights.js' {
    export class GSplatSortBinWeights {}
}
