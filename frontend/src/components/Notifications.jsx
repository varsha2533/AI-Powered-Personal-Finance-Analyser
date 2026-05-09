import React, { useState } from 'react';
import { 
  BellIcon,
  XMarkIcon,
  ClockIcon
} from '@heroicons/react/24/outline';

import apiClient from '../api/apiClient';

const Notifications = () => {
  const [notifications, setNotifications] = useState([]);
  const [loading, setLoading] = useState(false);

  const fetchNotifications = async () => {
    try {
      setLoading(true);
      const res = await apiClient.get('/notifications');
      const items = Array.isArray(res?.data?.notifications) ? res.data.notifications : [];
      setNotifications(items);
    } catch (_) {
      setNotifications([]);
    } finally {
      setLoading(false);
    }
  };


  const formatTimestamp = (timestamp) => {
    const date = new Date(timestamp);
    const now = new Date();
    const diffInHours = Math.floor((now - date) / (1000 * 60 * 60));
    
    if (diffInHours < 1) {
      return 'Just now';
    } else if (diffInHours < 24) {
      return `${diffInHours}h ago`;
    } else if (diffInHours < 48) {
      return 'Yesterday';
    } else {
      return date.toLocaleDateString('en-IN', {
        day: '2-digit',
        month: 'short',
        year: 'numeric'
      });
    }
  };

  const dismissNotification = (key) => {
    setNotifications(prev => prev.filter((_, idx) => `${prev[idx]?.created_at || ''}_${idx}` !== key));
  };

  return (
    <div className="p-4">
      <div className="mb-4 flex items-center justify-between gap-2">
        <BellIcon className="h-5 w-5 text-gray-600" />
        <h2 className="text-lg font-semibold text-gray-900">Notifications</h2>
        <button onClick={fetchNotifications} className="ml-auto rounded-md border border-gray-200 bg-white px-3 py-1.5 text-sm text-gray-700 hover:bg-gray-50">Refresh</button>
      </div>

      <div className="space-y-2">
        {notifications.map((n, idx) => (
          <div key={`${n.created_at || ''}_${idx}`} className="flex items-start justify-between rounded-lg border border-gray-200 bg-white p-3">
            <div className="mr-3 flex-1">
              <div className="text-sm font-medium text-gray-900">{n.type === 'anomaly' ? 'New anomaly detected' : 'Feedback submitted'}</div>
              <div className="text-sm text-gray-600">{n.message}</div>
              <div className="mt-1 flex items-center text-xs text-gray-500">
                <ClockIcon className="mr-1 h-4 w-4" />
                {formatTimestamp(n.created_at)}
              </div>
            </div>
            <button
              onClick={() => dismissNotification(`${n.created_at || ''}_${idx}`)}
              className="rounded p-1 text-gray-400 hover:bg-gray-100 hover:text-gray-600"
              aria-label="Dismiss notification"
              title="Dismiss"
            >
              <XMarkIcon className="h-5 w-5" />
            </button>
          </div>
        ))}
      </div>

      {loading && (
        <div className="mt-6 text-center text-sm text-gray-600">Loading…</div>
      )}
      {!loading && notifications.length === 0 && (
        <div className="mt-6 text-center text-sm text-gray-600">You’re all caught up! Add transactions or provide feedback to start receiving alerts.</div>
      )}
    </div>
  );
};

export default Notifications;
