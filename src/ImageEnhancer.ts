export type TaskStatus = 'pending' | 'processing' | 'completed' | 'failed' | 'aborted';

export interface TaskState {
    id: string;
    status: TaskStatus;
    progress: number;
    result?: Blob;
    error?: string;
    metrics?: {
        inferenceTimeMs: number;
        processingTimeMs: number;
        totalTimeMs: number;
    };
    params?: {
        brightness: number;
        contrast: number;
        saturation: number;
    };
}

type EventHandler = (state: TaskState) => void;

export class ImageEnhancer {
    private worker: Worker;
    private tasks: Map<string, TaskState> = new Map();
    private listeners: Set<EventHandler> = new Set();

    constructor() {
        this.worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
        this.worker.onmessage = this.handleWorkerMessage.bind(this);
    }

    public onStatusChange(callback: EventHandler) {
        this.listeners.add(callback);
    }

    private emitChange(task: TaskState) {
        this.listeners.forEach(cb => cb(task));
    }

    public submitTask(file: File): string {
        const taskId = 'task_' + Date.now();
        const initialState: TaskState = { id: taskId, status: 'pending', progress: 0 };
        this.tasks.set(taskId, initialState);
        
        this.emitChange(initialState);
        this.worker.postMessage({ type: 'START', taskId, file });
        
        return taskId;
    }

    public getTaskStatus(taskId: string): TaskState | null {
        return this.tasks.get(taskId) || null;
    }

    public abortTask(taskId: string): boolean {
        if (!this.tasks.has(taskId)) return false;
        
        const task = this.tasks.get(taskId)!;
        if (task.status === 'completed' || task.status === 'failed') return false;

        this.worker.postMessage({ type: 'ABORT', taskId });
        task.status = 'aborted';
        this.emitChange(task);
        return true;
    }

    public getResult(taskId: string): Blob | null {
        const task = this.tasks.get(taskId);
        return task && task.status === 'completed' ? task.result! : null;
    }

    private handleWorkerMessage(event: MessageEvent) {
        const { taskId, type, progress, result, error, metrics, params } = event.data;
        const task = this.tasks.get(taskId);
        
        if (!task || task.status === 'aborted') return;

        if (type === 'PROGRESS') {
            task.status = 'processing';
            task.progress = progress;
        } else if (type === 'SUCCESS') {
            task.status = 'completed';
            task.progress = 100;
            task.result = result;
            task.metrics = metrics;
            task.params = params;
        } else if (type === 'ERROR') {
            task.status = 'failed';
            task.error = error;
        }

        this.tasks.set(taskId, task);
        this.emitChange(task);
    }
}