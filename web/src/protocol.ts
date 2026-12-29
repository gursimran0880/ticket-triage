export type ToWorker = { type: 'load'; singleThread?: boolean } | { type: 'classify'; id: number; text: string };

export type FromWorker =
  | { type: 'progress'; received: number; total: number }
  | { type: 'starting' }
  | { type: 'ready'; threads: number }
  | { type: 'failed'; reason: 'download' | 'damaged' | 'start'; detail: string }
  | { type: 'scores'; id: number; scores: Float32Array; tokens: number; truncated: boolean; ms: number }
  | { type: 'error'; id: number; detail: string };
