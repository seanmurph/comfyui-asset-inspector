/**
 * Minimal client-side PNG metadata reader (fallback when server route is unavailable).
 * Reads IHDR dimensions and tEXt / iTXt chunks without decoding image pixels.
 */

const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];

export function readPngChunksFromBuffer(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  const view = new DataView(arrayBuffer);
  const chunks = {};
  let dimensions = null;

  if (bytes.length < 8) return { chunks, dimensions };
  for (let i = 0; i < 8; i++) {
    if (bytes[i] !== PNG_SIG[i]) return { chunks, dimensions };
  }

  const latin1 = new TextDecoder("latin1");
  const utf8 = new TextDecoder("utf-8", { fatal: false });

  let offset = 8;
  while (offset + 8 <= bytes.length) {
    const length = view.getUint32(offset, false);
    const type = latin1.decode(bytes.subarray(offset + 4, offset + 8));
    const dataStart = offset + 8;
    const dataEnd = dataStart + length;
    if (dataEnd > bytes.length) break;

    if (type === "IHDR" && length >= 8) {
      const width = view.getUint32(dataStart, false);
      const height = view.getUint32(dataStart + 4, false);
      dimensions = [width, height];
    } else if (type === "tEXt") {
      const slice = bytes.subarray(dataStart, dataEnd);
      const sep = slice.indexOf(0);
      if (sep !== -1) {
        const key = latin1.decode(slice.subarray(0, sep));
        const val = utf8.decode(slice.subarray(sep + 1));
        chunks[key] = val;
      }
    } else if (type === "iTXt") {
      const slice = bytes.subarray(dataStart, dataEnd);
      const sep = slice.indexOf(0);
      if (sep !== -1 && sep + 3 <= slice.length) {
        const key = latin1.decode(slice.subarray(0, sep));
        const compFlag = slice[sep + 1];
        if (compFlag === 0) {
          let pos = sep + 3;
          const null1 = slice.indexOf(0, pos);
          if (null1 !== -1) {
            const null2 = slice.indexOf(0, null1 + 1);
            if (null2 !== -1) {
              chunks[key] = utf8.decode(slice.subarray(null2 + 1));
            }
          }
        }
      }
    } else if (type === "IEND") {
      break;
    }

    offset = dataEnd + 4; // skip CRC
  }

  return { chunks, dimensions };
}
