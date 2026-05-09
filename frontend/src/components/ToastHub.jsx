import React, { useEffect, useState } from 'react';
import { toast } from '../utils/toast';

const autoHideMs = 3500;

const Toast = ({ t, onClose }) => {
  const colorByType = {
    error: 'border-red-200 bg-red-50 text-red-800',
    info: 'border-blue-200 bg-blue-50 text-blue-800',
    success: 'border-green-200 bg-green-50 text-green-800',
  }[t.type] || 'border-gray-200 bg-white text-gray-800';

  useEffect(() => {
    const id = setTimeout(() => onClose(t.id), t.duration || autoHideMs);
    return () => clearTimeout(id);
  }, [t.id]);

  return (
    <div className={`rounded-lg border px-3 py-2 shadow-sm ${colorByType}`}>
      <div className="text-sm">{t.message}</div>
    </div>
  );
};

const ToastHub = () => {
  const [toasts, setToasts] = useState([]);

  useEffect(() => {
    const unsub = toast.subscribe((payload) => {
      setToasts((prev) => [...prev, payload]);
    });
    return () => unsub();
  }, []);

  const remove = (id) => setToasts((prev) => prev.filter((t) => t.id !== id));

  return (
    <div className="pointer-events-none fixed right-4 top-4 z-[1000] flex w-80 flex-col gap-2">
      {toasts.map((t) => (
        <Toast key={t.id} t={t} onClose={remove} />
      ))}
    </div>
  );
};

export default ToastHub;
