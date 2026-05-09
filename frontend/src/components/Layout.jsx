import React, { useEffect, useState } from 'react';
import { Link, useLocation, Outlet, useNavigate } from 'react-router-dom';
import { 
  HomeIcon, 
  CreditCardIcon, 
  ChartBarIcon, 
  DocumentTextIcon, 
  ChatBubbleLeftRightIcon, 
  Cog6ToothIcon,
  Bars3Icon,
  XMarkIcon,
  UserCircleIcon,
  ExclamationTriangleIcon
} from '@heroicons/react/24/outline';
import NotificationsDropdown from './NotificationsDropdown';
import apiClient from '../api/apiClient';

const Layout = () => {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [user, setUser] = useState(null);
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    const token =
      localStorage.getItem('access_token') ||
      localStorage.getItem('token') ||
      localStorage.getItem('jwt');
    if (!token) {
      // Not authenticated, redirect to login
      if (location.pathname !== '/login' && location.pathname !== '/register') {
        navigate('/login');
      }
      return;
    }

    // Optimistic user from cached login response
    try {
      const cached = localStorage.getItem('user_mini');
      if (cached) {
        const parsed = JSON.parse(cached);
        if (parsed && !user) setUser(parsed);
      }
    } catch (_) {}

    let isMounted = true;
    // Background refresh (idle-based to avoid competing with initial render)
    let idleId = null;
    let timerId = null;
    const fetchUserMini = async () => {
      try {
        const lastFetched = Number(localStorage.getItem('user_mini_fetched_at') || 0);
        const now = Date.now();
        // If cache is fresh (<10s), skip immediate background fetch
        if (now - lastFetched < 10000 && user) return;
        const res = await apiClient.get('/auth/me/mini');
        if (isMounted) setUser(res?.data || null);
        // keep cache updated with timestamp
        try {
          localStorage.setItem('user_mini', JSON.stringify(res?.data || {}));
          localStorage.setItem('user_mini_fetched_at', String(Date.now()));
        } catch(_) {}
      } catch (err) {
        // On auth error, clear token and redirect to login
        localStorage.removeItem('access_token');
        localStorage.removeItem('token');
        localStorage.removeItem('jwt');
        localStorage.removeItem('user_mini');
        localStorage.removeItem('user_mini_fetched_at');
        if (isMounted && location.pathname !== '/login') navigate('/login');
      }
    };

    if (typeof window !== 'undefined' && 'requestIdleCallback' in window) {
      idleId = window.requestIdleCallback(() => fetchUserMini());
    } else {
      timerId = setTimeout(() => fetchUserMini(), 1500);
    }

    return () => {
      isMounted = false;
      if (idleId && typeof window !== 'undefined' && 'cancelIdleCallback' in window) {
        window.cancelIdleCallback(idleId);
      }
      if (timerId) clearTimeout(timerId);
    };
  }, []);

  // Avoid flashing protected UI before auth redirect occurs
  const hasToken = (() => {
    try {
      return (
        localStorage.getItem('access_token') ||
        localStorage.getItem('token') ||
        localStorage.getItem('jwt')
      );
    } catch (_) {
      return null;
    }
  })();
  const isAuthRoute = location.pathname === '/login' || location.pathname === '/register';
  if (!hasToken && !isAuthRoute) {
    return null;
  }

  const menuItems = [
    { name: 'Dashboard', icon: HomeIcon, path: '/' },
    { name: 'Transactions', icon: CreditCardIcon, path: '/transactions' },
    { name: 'Anomaly Review', icon: ExclamationTriangleIcon, path: '/anomaly-review' },
    { name: 'Insights', icon: ChartBarIcon, path: '/insights' },
    { name: 'Explanations', icon: DocumentTextIcon, path: '/explanations' },
    { name: 'Feedback', icon: ChatBubbleLeftRightIcon, path: '/feedback' },
    { name: 'Settings', icon: Cog6ToothIcon, path: '/settings' },
  ];

  return (
    <div className="min-h-screen bg-gray-50">
      {/* Top Navigation Bar */}
      <nav className="bg-white shadow-sm border-b border-gray-200">
        <div className="px-4 sm:px-6 lg:px-8">
          <div className="flex justify-between items-center h-16">
            {/* Logo */}
            <div className="flex items-center">
              <div className="flex-shrink-0">
                <Link to="/" className="text-xl font-bold text-gray-900">
                  AI Finance Analyzer
                </Link>
              </div>
            </div>

            {/* Right side actions */}
            <div className="flex items-center gap-3">
              <NotificationsDropdown />
              {user ? (
                <div className="flex items-center gap-3">
                  <div className="text-right hidden sm:block">
                    <div className="text-sm font-medium text-gray-900">{user.name || user.full_name || user.username || 'User'}</div>
                    <div className="text-xs text-gray-500">{user.email || ''}</div>
                  </div>
                  <UserCircleIcon className="h-8 w-8 text-gray-400" />
                  <button
                    onClick={() => {
                      localStorage.removeItem('access_token');
                      localStorage.removeItem('token');
                      localStorage.removeItem('jwt');
                      navigate('/login');
                    }}
                    className="rounded-lg border border-gray-200 px-3 py-1 text-sm text-gray-700 hover:bg-gray-100"
                  >
                    Logout
                  </button>
                </div>
              ) : (
                <div className="flex items-center gap-2">
                  <Link to="/login" className="text-sm text-blue-600 hover:underline">Login</Link>
                  <span className="text-gray-300">|</span>
                  <Link to="/register" className="text-sm text-blue-600 hover:underline">Register</Link>
                </div>
              )}
            </div>

            {/* Mobile menu button */}
            <div className="md:hidden">
              <button
                onClick={() => setSidebarOpen(!sidebarOpen)}
                className="text-gray-500 hover:text-gray-600"
              >
                {sidebarOpen ? (
                  <XMarkIcon className="h-6 w-6" />
                ) : (
                  <Bars3Icon className="h-6 w-6" />
                )}
              </button>
            </div>
          </div>
        </div>
      </nav>

      <div className="flex">
        {/* Sidebar */}
        <div className={`fixed inset-y-0 left-0 z-50 w-64 bg-white shadow-lg transform ${
          sidebarOpen ? 'translate-x-0' : '-translate-x-full'
        } transition-transform duration-300 ease-in-out md:translate-x-0 md:static md:inset-0`}>
          <div className="flex flex-col h-full pt-16 md:pt-0">
            <nav className="flex-1 px-4 py-4 space-y-2">
              {menuItems.map((item) => {
                const isActive = location.pathname === item.path;
                return (
                  <Link
                    key={item.name}
                    to={item.path}
                    className={`w-full flex items-center px-4 py-2 text-sm font-medium rounded-lg transition-colors ${
                      isActive
                        ? 'bg-blue-100 text-blue-700'
                        : 'text-gray-600 hover:bg-gray-100 hover:text-gray-900'
                    }`}
                    onClick={() => setSidebarOpen(false)}
                  >
                    <item.icon className="mr-3 h-5 w-5" />
                    {item.name}
                  </Link>
                );
              })}
            </nav>
          </div>
        </div>

        {/* Overlay for mobile */}
        {sidebarOpen && (
          <div
            className="fixed inset-0 z-40 bg-gray-600 bg-opacity-75 md:hidden"
            onClick={() => setSidebarOpen(false)}
          />
        )}

        {/* Main Content */}
        <div className="flex-1 md:ml-0">
          <Outlet />
        </div>
      </div>
    </div>
  );
};

export default Layout;
