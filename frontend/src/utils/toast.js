// Lightweight global toast pub/sub
let listeners = [];
let idCounter = 0;

export const toast = {
  subscribe(fn) {
    listeners.push(fn);
    return () => {
      listeners = listeners.filter((l) => l !== fn);
    };
  },
  notify(payload) {
    // Ignore cancelled/aborted noise
    const m = (payload?.message || '').toLowerCase();
    if (m.includes('canceled') || m.includes('cancelled') || m.includes('aborted')) return;
    listeners.forEach((fn) => {
      try { fn(payload); } catch (_) {}
    });
  },
  error(message, opts = {}) {
    const msg = String(message || 'An error occurred');
    const lm = msg.toLowerCase();
    if (lm.includes('canceled') || lm.includes('cancelled') || lm.includes('aborted')) return;
    this.notify({ id: ++idCounter, type: 'error', message: msg, ...opts });
  },
  info(message, opts = {}) {
    this.notify({ id: ++idCounter, type: 'info', message: String(message || ''), ...opts });
  },
  success(message, opts = {}) {
    this.notify({ id: ++idCounter, type: 'success', message: String(message || ''), ...opts });
  }
};
