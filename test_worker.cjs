const tf = require('@tensorflow/tfjs');
const fs = require('fs');

const HIST_LUMA_BINS = 64;
const HIST_RGB_BINS = 32;

function decodeFloat16(binary) {
    const uint16 = new Uint16Array(binary);
    const float32 = new Float32Array(uint16.length);
    for (let i = 0; i < uint16.length; i++) {
        const h = uint16[i];
        const s = (h & 0x8000) >> 15;
        const e = (h & 0x7C00) >> 10;
        const f = h & 0x03FF;

        if (e === 0) {
            float32[i] = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
        } else if (e === 0x1F) {
            float32[i] = f ? NaN : ((s ? -1 : 1) * Infinity);
        } else {
            float32[i] = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
        }
    }
    return float32;
}

class ImageHighlighterRunner {
    constructor(manifest, weightsF32) {
        this.m = manifest;
        this.w = weightsF32;
    }

    _get(off, n) {
        return tf.tensor1d(this.w.subarray(off, off + n));
    }

    forward(thumb, feats) {
        return tf.tidy(() => {
            const m = this.m;
            let x = thumb;

            if (m.cnn) {
                for (const L of m.cnn) {
                    if (L.op === "conv") {
                        const wShape = [L.k, L.k, L.cin, L.cout];
                        const w = this._get(L.w, L.k * L.k * L.cin * L.cout).reshape(wShape);
                        const b = this._get(L.b, L.cout);
                        x = tf.conv2d(x, w, L.s, 'same');
                        x = tf.add(x, b);
                        x = tf.relu(x);
                    } else if (L.op === "dw") {
                        const wShape = [L.k, L.k, L.c, 1];
                        const w = this._get(L.w, L.k * L.k * L.c).reshape(wShape);
                        const b = this._get(L.b, L.c);
                        x = tf.depthwiseConv2d(x, w, L.s, 'same');
                        x = tf.add(x, b);
                        x = tf.relu(x);
                    } else if (L.op === "pw") {
                        const wShape = [1, 1, L.cin, L.cout];
                        const w = this._get(L.w, L.cin * L.cout).reshape(wShape);
                        const b = this._get(L.b, L.cout);
                        x = tf.conv2d(x, w, 1, 'same');
                        x = tf.add(x, b);
                        x = tf.relu(x);
                    }
                }
            }

            const runDense = (vIn, spec) => {
                let v = vIn;
                for (const L of spec) {
                    const w = this._get(L.w, L.cin * L.cout).reshape([L.cin, L.cout]);
                    const b = this._get(L.b, L.cout);
                    v = tf.matMul(v, w);
                    v = tf.add(v, b);
                    if ((L.act || "relu") === "relu") {
                        v = tf.relu(v);
                    }
                }
                return v;
            };

            let h = (m.histMlp && m.histMlp.length > 0) ? runDense(feats, m.histMlp) : feats;
            let v;

            if (m.cnn && m.cnn.length > 0) {
                const xMean = tf.mean(x, [1, 2]); 
                const xMax = tf.max(x, [1, 2]); 
                const z = tf.concat([xMean, xMax], 1);
                v = tf.concat([z, h], 1);
            } else {
                v = h;
            }

            v = runDense(v, m.fuse);
            return runDense(v, m.head);
        });
    }
}

async function runTest() {
    const manifest = JSON.parse(fs.readFileSync('public/model/model.json', 'utf8'));
    const binBuf = fs.readFileSync('public/model/model.bin');
    let float32;
    if (manifest.dtype === "f16") {
        float32 = decodeFloat16(binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength));
    } else {
        float32 = new Float32Array(binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength));
    }
    const runner = new ImageHighlighterRunner(manifest, float32);

    const tensor = tf.fill([1, 224, 224, 3], 0.5);
    const feats = tf.zeros([1, 169]);
    
    const preds = runner.forward(tensor, feats);
    const parameters = preds.dataSync();
    console.log("Raw Model Output:", parameters);

    const PARAM_LOG_RANGE = manifest.paramLogRange || Math.log(3.0);
    const b = Math.exp(Math.tanh(parameters[0]) * PARAM_LOG_RANGE);
    const c = Math.exp(Math.tanh(parameters[1]) * PARAM_LOG_RANGE);
    const s = Math.exp(Math.tanh(parameters[2]) * PARAM_LOG_RANGE);
    console.log("b, c, s:", b, c, s);
}

runTest();
