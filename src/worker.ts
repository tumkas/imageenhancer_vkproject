import * as tf from '@tensorflow/tfjs';

tf.setBackend('webgl');

const HIST_LUMA_BINS = 64;
const HIST_RGB_BINS = 32;

class ImageHighlighterRunner {
    m: any;
    w: Float32Array;

    constructor(manifest: any, weightsF32: Float32Array) {
        this.m = manifest;
        this.w = weightsF32;
    }

    _get(off: number, n: number): tf.Tensor1D {
        return tf.tensor1d(this.w.subarray(off, off + n));
    }

    forward(thumb: tf.Tensor4D, feats: tf.Tensor2D): tf.Tensor2D {
        return tf.tidy(() => {
            const m = this.m;
            let x: tf.Tensor = thumb;

            if (m.cnn) {
                for (const L of m.cnn) {
                    if (L.op === "conv") {
                        const wShape = [L.k, L.k, L.cin, L.cout];
                        const w = this._get(L.w, L.k * L.k * L.cin * L.cout).reshape(wShape);
                        const b = this._get(L.b, L.cout);
                        x = tf.conv2d(x as tf.Tensor4D, w as tf.Tensor4D, L.s, 'same');
                        x = tf.add(x, b);
                        x = tf.relu(x);
                    } else if (L.op === "dw") {
                        const wShape = [L.k, L.k, L.c, 1];
                        const w = this._get(L.w, L.k * L.k * L.c).reshape(wShape);
                        const b = this._get(L.b, L.c);
                        x = tf.depthwiseConv2d(x as tf.Tensor4D, w as tf.Tensor4D, L.s, 'same');
                        x = tf.add(x, b);
                        x = tf.relu(x);
                    } else if (L.op === "pw") {
                        const wShape = [1, 1, L.cin, L.cout];
                        const w = this._get(L.w, L.cin * L.cout).reshape(wShape);
                        const b = this._get(L.b, L.cout);
                        x = tf.conv2d(x as tf.Tensor4D, w as tf.Tensor4D, 1, 'same');
                        x = tf.add(x, b);
                        x = tf.relu(x);
                    }
                }
            }

            const runDense = (vIn: tf.Tensor2D, spec: any[]): tf.Tensor2D => {
                let v = vIn;
                for (const L of spec) {
                    const w = this._get(L.w, L.cin * L.cout).reshape([L.cin, L.cout]);
                    const b = this._get(L.b, L.cout);
                    v = tf.matMul(v, w as tf.Tensor2D);
                    v = tf.add(v, b);
                    if ((L.act || "relu") === "relu") {
                        v = tf.relu(v);
                    }
                }
                return v;
            };

            let h = (m.histMlp && m.histMlp.length > 0) ? runDense(feats, m.histMlp) : feats;
            let v: tf.Tensor2D;

            if (m.cnn && m.cnn.length > 0) {
                const xMean = tf.mean(x, [1, 2]); 
                const xMax = tf.max(x, [1, 2]); 
                const z = tf.concat([xMean, xMax], 1) as tf.Tensor2D;
                v = tf.concat([z, h], 1) as tf.Tensor2D;
            } else {
                v = h;
            }

            v = runDense(v, m.fuse);
            return runDense(v, m.head);
        });
    }
}

function decodeFloat16(binary: ArrayBuffer): Float32Array {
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

let runner: ImageHighlighterRunner | null = null;
const abortControllers = new Map<string, AbortController>();

async function loadModel() {
    if (!runner) {
        const baseUrl = import.meta.env.BASE_URL;
        const manifestRes = await fetch(`${baseUrl}model/model.json?v=${Date.now()}`);
        const manifest = await manifestRes.json();
        const binRes = await fetch(`${baseUrl}model/model.bin?v=${Date.now()}`);
        const binBuf = await binRes.arrayBuffer();
        
        let float32: Float32Array;
        if (manifest.dtype === "f16") {
            float32 = decodeFloat16(binBuf);
        } else {
            float32 = new Float32Array(binBuf);
        }
        
        runner = new ImageHighlighterRunner(manifest, float32);
    }
    return runner;
}

async function createThumbnail(imageBitmap: ImageBitmap, size = 224) {
    const canvas = new OffscreenCanvas(size, size);
    const ctx = canvas.getContext('2d')!;
    ctx.drawImage(imageBitmap, 0, 0, size, size);
    return canvas;
}

function computeFeatures(canvas: OffscreenCanvas): { feats: tf.Tensor2D, mu0: number } {
    const ctx = canvas.getContext('2d')!;
    const imgData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const data = imgData.data;
    const npix = canvas.width * canvas.height;

    const histLuma = new Float32Array(HIST_LUMA_BINS);
    const histR = new Float32Array(HIST_RGB_BINS);
    const histG = new Float32Array(HIST_RGB_BINS);
    const histB = new Float32Array(HIST_RGB_BINS);

    let sumY = 0;
    let sumR = 0, sumG = 0, sumB = 0;
    let sumSat = 0;
    const lumas = new Float32Array(npix);

    for (let i = 0; i < npix; i++) {
        const r = data[i * 4] / 255.0;
        const g = data[i * 4 + 1] / 255.0;
        const b = data[i * 4 + 2] / 255.0;
        
        const y = 0.299 * r + 0.587 * g + 0.114 * b;
        lumas[i] = y;

        histLuma[Math.min(HIST_LUMA_BINS - 1, Math.max(0, Math.floor(y * HIST_LUMA_BINS)))]++;
        histR[Math.min(HIST_RGB_BINS - 1, Math.max(0, Math.floor(r * HIST_RGB_BINS)))]++;
        histG[Math.min(HIST_RGB_BINS - 1, Math.max(0, Math.floor(g * HIST_RGB_BINS)))]++;
        histB[Math.min(HIST_RGB_BINS - 1, Math.max(0, Math.floor(b * HIST_RGB_BINS)))]++;

        sumY += y;
        sumR += r; sumG += g; sumB += b;
        
        const cmax = Math.max(r, g, b);
        const cmin = Math.min(r, g, b);
        sumSat += (cmax - cmin);
    }

    let sqSumY = 0, sqSumR = 0, sqSumG = 0, sqSumB = 0;
    for (let i = 0; i < npix; i++) {
        const r = data[i * 4] / 255.0;
        const g = data[i * 4 + 1] / 255.0;
        const b = data[i * 4 + 2] / 255.0;
        const y = lumas[i];

        sqSumY += (y - sumY / npix) ** 2;
        sqSumR += (r - sumR / npix) ** 2;
        sqSumG += (g - sumG / npix) ** 2;
        sqSumB += (b - sumB / npix) ** 2;
    }

    for (let i = 0; i < HIST_LUMA_BINS; i++) histLuma[i] /= npix;
    for (let i = 0; i < HIST_RGB_BINS; i++) {
        histR[i] /= npix; histG[i] /= npix; histB[i] /= npix;
    }

    const feats = [];
    feats.push(...histLuma);
    feats.push(...histR);
    feats.push(...histG);
    feats.push(...histB);

    feats.push(sumY / npix);
    feats.push(Math.sqrt(sqSumY / npix));
    feats.push(sumR / npix, sumG / npix, sumB / npix);
    feats.push(Math.sqrt(sqSumR / npix), Math.sqrt(sqSumG / npix), Math.sqrt(sqSumB / npix));
    feats.push(sumSat / npix);

    return {
        feats: tf.tensor2d([feats]),
        mu0: sumY / npix
    };
}

async function warmup() {
    try {
        const modelInstance = await loadModel();
        const canvas = new OffscreenCanvas(224, 224);
        const { feats } = computeFeatures(canvas);
        tf.tidy(() => {
            const tensor = tf.browser.fromPixels(canvas as any)
                .toFloat()
                .div(tf.scalar(255))
                .expandDims();
            modelInstance.forward(tensor as tf.Tensor4D, feats);
        });
        feats.dispose();
        console.log("Model warmup complete.");
    } catch (e) {
        console.error("Warmup failed", e);
    }
}


warmup();

self.onmessage = async (event) => {
    const { type, taskId, file } = event.data;

    if (type === 'ABORT') {
        if (abortControllers.has(taskId)) {
            abortControllers.get(taskId)!.abort();
            abortControllers.delete(taskId);
        }
        return;
    }

    if (type === 'START') {
        const controller = new AbortController();
        abortControllers.set(taskId, controller);

        try {
            self.postMessage({ taskId, type: 'PROGRESS', progress: 10 });

            let currentFile = file;
            if (file.type === 'image/heic') {
                const heic2any = (await import('heic2any')).default;
                const blob = await heic2any({ blob: file, toType: "image/jpeg" });
                currentFile = Array.isArray(blob) ? blob[0] : blob;
            }

            self.postMessage({ taskId, type: 'PROGRESS', progress: 30 });

            const imageBitmap = await createImageBitmap(currentFile);
            if (controller.signal.aborted) return;

            const modelInstance = await loadModel();
            
            const thumbSize = modelInstance.m.thumb || 224;
            const thumbnailCanvas = await createThumbnail(imageBitmap, thumbSize);
            
            self.postMessage({ taskId, type: 'PROGRESS', progress: 50 });

            const { feats, mu0 } = computeFeatures(thumbnailCanvas);

            const startInference = performance.now();
            const parameters = tf.tidy(() => {
                const tensor = tf.browser.fromPixels(thumbnailCanvas as any)
                    .toFloat()
                    .div(tf.scalar(255))
                    .expandDims();
                const preds = modelInstance.forward(tensor as tf.Tensor4D, feats) as tf.Tensor2D;
                return preds.dataSync();
            });
            const endInference = performance.now();
            
            feats.dispose();

            if (controller.signal.aborted) return;
            self.postMessage({ taskId, type: 'PROGRESS', progress: 70 });

            const outCanvas = new OffscreenCanvas(imageBitmap.width, imageBitmap.height);
            const ctx = outCanvas.getContext('2d')!;
            ctx.drawImage(imageBitmap, 0, 0);

            const imgData = ctx.getImageData(0, 0, imageBitmap.width, imageBitmap.height);
            const data = imgData.data;

            const PARAM_LOG_RANGE = modelInstance.m.paramLogRange || Math.log(3.0);
            
            let b = Math.exp(Math.tanh(parameters[0]) * PARAM_LOG_RANGE);
            const c = Math.exp(Math.tanh(parameters[1]) * PARAM_LOG_RANGE);
            const s = Math.exp(Math.tanh(parameters[2]) * PARAM_LOG_RANGE);

            if (mu0 > 0.35 && b > 1.0) {
                const decay = Math.max(0, (0.65 - mu0) / 0.30);
                b = 1.0 + (b - 1.0) * decay;
            }

            const mu = Math.min(1.0, Math.max(0.0, mu0 * b));

            const startProcessing = performance.now();
            for (let i = 0; i < data.length; i += 4) {
                let r = data[i] / 255.0;
                let g = data[i+1] / 255.0;
                let b_px = data[i+2] / 255.0;

                r *= b; g *= b; b_px *= b;

                r = mu + c * (r - mu);
                g = mu + c * (g - mu);
                b_px = mu + c * (b_px - mu);

                const y = 0.299 * r + 0.587 * g + 0.114 * b_px;
                r = y + s * (r - y);
                g = y + s * (g - y);
                b_px = y + s * (b_px - y);

                data[i] = Math.max(0, Math.min(255, r * 255));
                data[i+1] = Math.max(0, Math.min(255, g * 255));
                data[i+2] = Math.max(0, Math.min(255, b_px * 255));
            }
            const endProcessing = performance.now();
            
            ctx.putImageData(imgData, 0, 0);

            self.postMessage({ taskId, type: 'PROGRESS', progress: 90 });
            const resultBlob = await outCanvas.convertToBlob({ type: 'image/jpeg', quality: 0.92 });

            if (controller.signal.aborted) return;

            self.postMessage({ 
                taskId, 
                type: 'SUCCESS', 
                result: resultBlob,
                metrics: {
                    inferenceTimeMs: endInference - startInference,
                    processingTimeMs: endProcessing - startProcessing,
                    totalTimeMs: performance.now() - startInference
                },
                params: {
                    brightness: b,
                    contrast: c,
                    saturation: s
                }
            });

            imageBitmap.close();
        } catch (error: any) {
            self.postMessage({ taskId, type: 'ERROR', error: error.message });
        } finally {
            abortControllers.delete(taskId);
        }
    }
};