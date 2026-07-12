import { ImageEnhancer, TaskState } from './ImageEnhancer';

const enhancer = new ImageEnhancer();
let currentTaskId: string | null = null;
let currentOriginalBlob: Blob | null = null;


const fileInput = document.getElementById('fileInput') as HTMLInputElement;
const processPanel = document.getElementById('processPanel') as HTMLDivElement;
const abortBtn = document.getElementById('abortBtn') as HTMLButtonElement;
const progressBar = document.getElementById('progressBar') as HTMLProgressElement;
const statusText = document.getElementById('statusText') as HTMLSpanElement;
const placeholder = document.getElementById('placeholder') as HTMLDivElement;

const metricsPanel = document.getElementById('metricsPanel') as HTMLDivElement;
const timeBadge = document.getElementById('timeBadge') as HTMLSpanElement;


const sliderWrapper = document.getElementById('sliderWrapper') as HTMLDivElement;
const imageBefore = document.getElementById('imageBefore') as HTMLImageElement;
const imageAfter = document.getElementById('imageAfter') as HTMLImageElement;
const sliderHandle = document.getElementById('sliderHandle') as HTMLDivElement;

const downloadBtn = document.getElementById('downloadBtn') as HTMLAnchorElement;


const valInference = document.getElementById('valInference') as HTMLElement;
const valProcessing = document.getElementById('valProcessing') as HTMLElement;
const valTotal = document.getElementById('valTotal') as HTMLElement;
const valBrightness = document.getElementById('valBrightness') as HTMLElement;
const valContrast = document.getElementById('valContrast') as HTMLElement;
const valSaturation = document.getElementById('valSaturation') as HTMLElement;

enhancer.onStatusChange((state: TaskState) => {
    progressBar.value = state.progress;
    statusText.textContent = `Статус: ${state.status === 'processing' ? 'Обработка нейросетью' : state.status} (${state.progress}%)`;

    if (state.status === 'completed' && state.result) {
        const objectUrlAfter = URL.createObjectURL(state.result);
        
        imageAfter.src = objectUrlAfter;
        downloadBtn.href = objectUrlAfter;

        imageAfter.onload = () => {
            sliderWrapper.style.display = 'block';
            placeholder.style.display = 'none';
            resetSlider();
        };

        abortBtn.disabled = true;

        if (state.metrics && state.params) {
            metricsPanel.style.display = 'block';
            valInference.textContent = `${state.metrics.inferenceTimeMs.toFixed(1)} мс`;
            valProcessing.textContent = `${state.metrics.processingTimeMs.toFixed(1)} мс`;
            valTotal.textContent = `${state.metrics.totalTimeMs.toFixed(1)} мс`;
            
            timeBadge.style.display = 'inline-block';
            timeBadge.textContent = `${state.metrics.totalTimeMs.toFixed(0)} мс`;
            
            if (state.metrics.totalTimeMs < 5000) {
                timeBadge.style.background = 'rgba(16, 185, 129, 0.2)';
                timeBadge.style.color = '#10b981';
            } else {
                timeBadge.style.background = 'rgba(245, 158, 11, 0.2)';
                timeBadge.style.color = '#f59e0b';
            }

            valBrightness.textContent = state.params.brightness.toFixed(3);
            valContrast.textContent = state.params.contrast.toFixed(3);
            valSaturation.textContent = state.params.saturation.toFixed(3);
        }
    }

    if (state.status === 'failed' || state.status === 'aborted') {
        abortBtn.disabled = true;
        if (state.error) {
            statusText.textContent = `Ошибка: ${state.error}`;
            statusText.style.color = '#ff4444';
        }
    }
});

function processFile(file: File | Blob) {
    sliderWrapper.style.display = 'none';
    placeholder.style.display = 'block';
    processPanel.style.display = 'block';
    metricsPanel.style.display = 'none';
    timeBadge.style.display = 'none';
    abortBtn.disabled = false;
    statusText.style.color = '';
    
    currentOriginalBlob = file;
    const objectUrlBefore = URL.createObjectURL(currentOriginalBlob);
    imageBefore.src = objectUrlBefore;
    
    currentTaskId = enhancer.submitTask(file as File);
}

fileInput.addEventListener('change', (e) => {
    const file = (e.target as HTMLInputElement).files?.[0];
    if (!file) return;
    processFile(file);
});

abortBtn.addEventListener('click', () => {
    if (currentTaskId) {
        enhancer.abortTask(currentTaskId);
    }
});

let isDragging = false;

function updateSlider(clientX: number) {
    const rect = sliderWrapper.getBoundingClientRect();
    let x = clientX - rect.left;
    x = Math.max(0, Math.min(x, rect.width));
    const percent = (x / rect.width) * 100;
    
    sliderHandle.style.left = `${percent}%`;
    imageAfter.style.clipPath = `polygon(${percent}% 0, 100% 0, 100% 100%, ${percent}% 100%)`;
}

function resetSlider() {
    sliderHandle.style.left = '50%';
    imageAfter.style.clipPath = `polygon(50% 0, 100% 0, 100% 100%, 50% 100%)`;
}

sliderHandle.addEventListener('mousedown', () => isDragging = true);
window.addEventListener('mouseup', () => isDragging = false);
window.addEventListener('mousemove', (e) => {
    if (isDragging) updateSlider(e.clientX);
});

sliderHandle.addEventListener('touchstart', () => isDragging = true);
window.addEventListener('touchend', () => isDragging = false);
window.addEventListener('touchmove', (e) => {
    if (isDragging) updateSlider(e.touches[0].clientX);
});


document.querySelectorAll('.static-slider-wrapper').forEach(wrapper => {
    const handle = wrapper.querySelector('.slider-handle') as HTMLDivElement;
    const imgAfter = wrapper.querySelector('.image-after') as HTMLImageElement;
    let dragging = false;

    const update = (clientX: number) => {
        const rect = wrapper.getBoundingClientRect();
        let x = clientX - rect.left;
        x = Math.max(0, Math.min(x, rect.width));
        const percent = (x / rect.width) * 100;
        handle.style.left = `${percent}%`;
        imgAfter.style.clipPath = `polygon(${percent}% 0, 100% 0, 100% 100%, ${percent}% 100%)`;
    };

    handle.addEventListener('mousedown', () => dragging = true);
    window.addEventListener('mouseup', () => dragging = false);
    window.addEventListener('mousemove', (e) => { if (dragging) update(e.clientX); });

    handle.addEventListener('touchstart', () => dragging = true);
    window.addEventListener('touchend', () => dragging = false);
    window.addEventListener('touchmove', (e) => { if (dragging) update(e.touches[0].clientX); });
});
