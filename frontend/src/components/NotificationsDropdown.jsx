import React, { useState } from 'react';
import { BellIcon, XMarkIcon, ClockIcon } from '@heroicons/react/24/outline';
import apiClient from '../api/apiClient';

const NotificationsDropdown = () => {
  const [open, setOpen] = useState(false);
  const [notifications, setNotifications] = useState([]);

  const unread = notifications.length;

  const formatTimestamp = (ts) => {
    const date = new Date(ts);
    const now = new Date();
    const diff = Math.floor((now - date) / (1000 * 60 * 60));
    if (diff < 1) return 'Just now';
    if (diff < 24) return `${diff}h ago`;
    if (diff < 48) return 'Yesterday';
    return date.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' });
  };

  const dismiss = (id) => setNotifications((prev) => prev.filter((n) => n.id !== id));

  return (
    <div className="relative">
      <button
        onClick={async () => {
          setOpen((v) => !v);
          if (!open) {
            try {
              const res = await apiClient.get('/notifications');
              const items = Array.isArray(res?.data?.notifications) ? res.data.notifications : [];
              setNotifications(items);
            } catch (_) {}
          }
        }}
        className="relative rounded-full p-2 text-gray-500 hover:bg-gray-100 hover:text-gray-700"
        aria-label="Toggle notifications"
      >
        <BellIcon className="h-6 w-6" />
        {unread > 0 && (
          <span className="absolute -right-0.5 -top-0.5 inline-flex h-4 min-w-[16px] items-center justify-center rounded-full bg-red-600 px-1 text-[10px] font-medium text-white">
            {unread}
          </span>
        )}
      </button>

      {open && (
        <div className="absolute right-0 z-50 mt-2 w-80 overflow-hidden rounded-xl border border-gray-200 bg-white shadow-lg">
          <div className="flex items-center justify-between border-b border-gray-100 px-3 py-2">
            <div className="text-sm font-semibold text-gray-900">Notifications</div>
            <button onClick={() => setOpen(false)} className="rounded p-1 text-gray-400 hover:bg-gray-100 hover:text-gray-600" aria-label="Close">
              <XMarkIcon className="h-5 w-5" />
            </button>
          </div>

          <div className="max-h-80 overflow-auto p-2">
            {notifications.length === 0 && (
              <div className="p-4 text-center text-sm text-gray-600">You’re all caught up! Add transactions or provide feedback to start receiving alerts.</div>
            )}
            {notifications.map((n, idx) => (
              <div key={(n.created_at || '') + '_' + idx} className="mb-2 last:mb-0 rounded-lg border border-gray-100 p-3">
                <div className="text-sm font-medium text-gray-900">{n.type === 'anomaly' ? 'New anomaly detected' : 'Feedback submitted'}</div>
                <div className="text-sm text-gray-600">{n.message}</div>
                <div className="mt-1 flex items-center justify-between text-xs text-gray-500">
                  <div className="flex items-center">
                    <ClockIcon className="mr-1 h-4 w-4" />
                    {formatTimestamp(n.created_at)}
                  </div>
                  <button
                    onClick={() => dismiss((n.created_at || '') + '_' + idx)}
                    className="rounded px-2 py-1 text-gray-500 hover:bg-gray-100 hover:text-gray-700"
                  >
                    Dismiss
                  </button>
                </div>
              </div>
            ))}
          </div>

          <div className="border-t border-gray-100 p-2 text-right text-xs text-blue-600">
            <a href="/notifications" className="hover:underline">View all</a>
          </div>
        </div>
      )}
    </div>
  );
};

export default NotificationsDropdown;
