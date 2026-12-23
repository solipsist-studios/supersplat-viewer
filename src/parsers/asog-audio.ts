// The soundtrack of an .asog file, read on its own. The file is a 64-byte header, a JSON manifest and a payload; the manifest's
// `audio` says where in the payload the sound is. A server that answers ranges sends only those three pieces.

const HEADER_BYTES = 64;
const MAGIC = 0x474f5341; // "ASOG", little-endian

type AsogAudio = { bytes: ArrayBuffer; mime: string };

const readAsogAudio = async (url: string, fetcher: typeof fetch = fetch): Promise<AsogAudio | null> => {
    let whole: ArrayBuffer | null = null;
    const read = async (start: number, length: number): Promise<ArrayBuffer> => {
        if (!whole) {
            const response = await fetcher(url, { headers: { Range: `bytes=${start}-${start + length - 1}` } });
            if (!response.ok) {
                throw new Error(`Failed to fetch ${url}: ${response.status} ${response.statusText}`);
            }
            const body = await response.arrayBuffer();
            if (response.status === 206) {
                return body;
            }
            whole = body; // ranges are not supported: this is the file
        }
        return whole.slice(start, start + length);
    };
    const header = new DataView(await read(0, HEADER_BYTES));
    if (header.byteLength < HEADER_BYTES || header.getUint32(0, true) !== MAGIC) {
        throw new Error('asog: not an .asog file');
    }
    const u64 = (offset: number) => Number(header.getBigUint64(offset, true));
    const manifest = JSON.parse(new TextDecoder().decode(await read(u64(16), u64(24))));
    const audio = manifest.audio;
    if (!audio) {
        return null;
    }
    return { bytes: await read(u64(32) + audio.byteOffset, audio.byteLength), mime: audio.mime };
};

export { readAsogAudio };
