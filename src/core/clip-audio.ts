import type { Global } from '../types';

// The soundtrack inside a 4DGS clip (.sogst or .asog). It follows the clip's own clock, `state.animationTime`: the sound at time t is
// the one that belongs to the picture at t, whatever the transport does. The clip never waits for it.
//
// A browser starts sound only after the visitor has clicked or typed somewhere, so the clip begins muted. The speaker button turns the
// sound on, and its click is the gesture the browser wants. A host that clears `muted` itself gets sound from the first gesture on.

// How far (seconds of wall time) sound and picture may be apart before the sound is started again in the right place. Below this
// nobody notices, and every restart can be heard.
const MAX_DRIFT = 0.06;

// The clip counts as held up (buffering, or the tab stopped drawing) when its time has stood still for this long, in ms.
const STALL_MS = 120;

// A start or stop is faded over this many seconds, which keeps it from clicking.
const FADE = 0.004;

type Playing = {
    source: AudioBufferSourceNode;
    gain: GainNode;
    // where in the sound it started, at which moment of the context's clock, and how fast it runs
    offset: number;
    startedAt: number;
    rate: number;
};

type ClipAudioHost = Pick<Global, 'app' | 'state' | 'events'>;

type ClipAudioOptions = {
    createContext?: () => AudioContext;
    // whether the visitor has already used the page, which allows sound at once
    unlocked?: () => boolean;
    now?: () => number;
    // where gestures are heard, and the page whose visibility counts
    target?: EventTarget;
    page?: Document;
};

const GESTURES = ['pointerdown', 'pointerup', 'keydown'];

class ClipAudio {
    // how often the sound was put back in place, for tests and for looking into stutter
    restarts = 0;

    private context: AudioContext | null = null;
    private buffer: AudioBuffer | null = null;
    private playing: Playing | null = null;
    private lastTime = 0;
    private movedAt = 0;
    private backwards = false;
    private destroyed = false;
    private readonly disposers: (() => void)[] = [];
    private readonly global: ClipAudioHost;
    private readonly options: Required<ClipAudioOptions>;

    constructor(global: ClipAudioHost, options: ClipAudioOptions = {}) {
        this.global = global;
        this.options = {
            createContext: () => new AudioContext(),
            unlocked: () => navigator.userActivation?.hasBeenActive ?? false,
            now: () => performance.now(),
            target: globalThis.window,
            page: globalThis.document,
            ...options
        };
        const { app, events, state } = global;
        const update = () => this.sync();
        // a jump starts the sound again even when it lands close by
        const jump = () => this.stop();
        const hide = () => {
            if (this.options.page.hidden) this.stop();
        };
        app.on('update', update);
        events.on('scrubAnim', jump);
        this.options.page.addEventListener('visibilitychange', hide);
        this.disposers.push(
            () => app.off('update', update),
            () => events.off('scrubAnim', jump),
            () => this.options.page.removeEventListener('visibilitychange', hide)
        );
        this.lastTime = state.animationTime;
    }

    // Decode the sound and get ready to play it. A sound this browser cannot decode leaves the clip silent.
    async load(bytes: ArrayBuffer, mime: string): Promise<void> {
        try {
            // decoding needs no permission to play
            const buffer = await new OfflineAudioContext(2, 1, 48000).decodeAudioData(bytes);
            this.use(buffer);
        } catch (err) {
            if (!this.destroyed) {
                console.warn(`This browser cannot play the clip's sound (${mime}); the clip plays without it.`, err);
            }
        }
    }

    use(buffer: AudioBuffer) {
        if (this.destroyed) {
            return;
        }
        this.buffer = buffer;
        this.global.state.hasSound = true;
        if (this.options.unlocked()) {
            this.unlock();
            return;
        }
        const { target } = this.options;
        const gesture = () => {
            forget();
            this.unlock();
        };
        const forget = () => GESTURES.forEach((name) => target.removeEventListener(name, gesture, true));
        GESTURES.forEach((name) => target.addEventListener(name, gesture, true));
        this.disposers.push(forget);
    }

    destroy() {
        this.destroyed = true;
        this.stop();
        this.disposers.forEach((dispose) => dispose());
        this.disposers.length = 0;
        this.context?.close().catch(() => {
            /* it was closed already */
        });
        this.context = null;
        this.buffer = null;
    }

    private unlock() {
        if (this.destroyed) {
            return;
        }
        this.context ??= this.options.createContext();
        this.context.resume().catch(() => {
            /* not allowed yet: sync() tries again while it is suspended */
        });
    }

    private stop() {
        const { playing, context } = this;
        this.playing = null;
        if (playing && context) {
            const at = context.currentTime;
            playing.gain.gain.setTargetAtTime(0, at, FADE);
            playing.source.stop(at + FADE * 6);
        }
    }

    private start(offset: number, rate: number) {
        const context = this.context!;
        const source = context.createBufferSource();
        const gain = context.createGain();
        source.buffer = this.buffer;
        source.playbackRate.value = rate;
        gain.gain.value = 0;
        gain.gain.setTargetAtTime(1, context.currentTime, FADE);
        source.connect(gain).connect(context.destination);
        source.onended = () => {
            source.disconnect();
            gain.disconnect();
        };
        source.start(0, offset);
        this.playing = { source, gain, offset, startedAt: context.currentTime, rate };
        this.restarts++;
    }

    // Where the sound that is playing has got to.
    private position(): number {
        const { offset, startedAt, rate } = this.playing!;
        return offset + (this.context!.currentTime - startedAt) * rate;
    }

    // Once per frame: keep the sound with the picture.
    private sync() {
        const { state } = this.global;
        const time = state.animationTime;
        const moved = time - this.lastTime;
        this.lastTime = time;
        const now = this.options.now();
        if (moved !== 0) {
            this.movedAt = now;
            // time runs back on the return leg of a bounce; in any other mode it only jumps back, at the end of the clip
            this.backwards = state.animationLoopMode === 'pingpong' && moved < 0;
        }
        const { context, buffer } = this;
        if (!context || !buffer) {
            return;
        }
        const rate = state.animationSpeed ?? 1;
        // what is heard now left the audio graph this long ago
        const ahead = (context.outputLatency || context.baseLatency || 0) * rate;
        const wanted = time + ahead;
        const audible =
            !state.animationPaused &&
            !state.muted &&
            !this.backwards &&
            context.state === 'running' &&
            now - this.movedAt < STALL_MS &&
            !this.options.page.hidden &&
            wanted < buffer.duration;
        if (!audible) {
            if (this.playing) {
                this.stop();
            }
            return;
        }
        if (this.playing) {
            const drift = Math.abs(this.position() - wanted) / rate;
            if (moved >= 0 && this.playing.rate === rate && drift <= MAX_DRIFT) {
                return;
            }
            this.stop();
        }
        this.start(wanted, rate);
    }
}

// Give a clip its sound, for as long as the app lives.
const attachClipAudio = (global: Global, bytes: ArrayBuffer, mime: string) => {
    const audio = new ClipAudio(global);
    global.app.once('destroy', () => audio.destroy());
    void audio.load(bytes, mime);
};

export { attachClipAudio, ClipAudio };
