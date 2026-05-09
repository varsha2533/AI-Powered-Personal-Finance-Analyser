// src/App.js
import React, { useEffect, useState } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import {
  BrowserRouter as Router,
  Routes,
  Route,
  Navigate,
  useLocation,
  useNavigate,
} from 'react-router-dom';

import MainLayout from './components/layout/MainLayout';
import Dashboard from './pages/Dashboard';
import TransactionsPage from './pages/TransactionsPage';
import LandingFlow from './components/LandingFlow';
import ToastHub from './components/ToastHub';
import ProtectedRoute from './components/auth/ProtectedRoute';
import apiClient, { setAuthToken } from './api/apiClient';

import Feedback from './components/Feedback';          // ✅ stays under components

import './index.css';

// You can keep Insights & Settings inline for now
const Insights = () => (
  <div>
    <h1 className="text-2xl font-bold text-gray-800 mb-6">Insights</h1>
    <div className="bg-white rounded-lg shadow p-6">
      <p className="text-gray-600">
        Financial insights and analytics will appear here.
      </p>
    </div>
  </div>
);

const Settings = () => (
  <div>
    <h1 className="text-2xl font-bold text-gray-800 mb-6">Settings</h1>
    <div className="bg-white rounded-lg shadow p-6">
      <p className="text-gray-600">
        Account and application settings will appear here.
      </p>
    </div>
  </div>
);

function AppContent() {
  const location = useLocation();
  const navigate = useNavigate();
  const [isAuthenticated, setIsAuthenticated] = useState(false);
  const [isLoading, setIsLoading] = useState(true);

  const checkAuth = async () => {
    const token = localStorage.getItem('access_token');

    if (!token) {
      setIsAuthenticated(false);
      setIsLoading(false);
      return;
    }

    setAuthToken(token);

    try {
      const response = await apiClient.get('/auth/me');
      if (response.status === 200) {
        setIsAuthenticated(true);
        if (location.pathname === '/') navigate('/app/dashboard');
      } else {
        setIsAuthenticated(false);
        localStorage.removeItem('access_token');
        localStorage.removeItem('user_mini');
      }
    } catch (error) {
      localStorage.removeItem('access_token');
      localStorage.removeItem('user_mini');
      setIsAuthenticated(false);
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    checkAuth();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [location.pathname]);

  if (isLoading) {
    return (
      <div className="flex items-center justify-center min-h-screen">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-indigo-500"></div>
      </div>
    );
  }

  const handleLoginSuccess = () => {
    const token = localStorage.getItem('access_token');
    if (token) {
      setAuthToken(token);
      setIsAuthenticated(true);
    }
  };

  return (
    <>
      <ToastHub />
      <Routes>
        {/* Public route */}
        <Route
          path="/"
          element={
            !isAuthenticated ? (
              <LandingFlow onLoginSuccess={handleLoginSuccess} />
            ) : (
              <Navigate to="/app/dashboard" replace />
            )
          }
        />

        {/* Protected app routes */}
        <Route element={<ProtectedRoute />}>
          <Route
            element={<MainLayout onLogout={() => setIsAuthenticated(false)} />}
          >
            <Route path="/app/dashboard" element={<Dashboard />} />
            <Route path="/app/transactions" element={<TransactionsPage />} />


            <Route path="/app/insights" element={<Insights />} />
            <Route path="/app/feedback" element={<Feedback />} />
            <Route path="/app/settings" element={<Settings />} />

            {/* Backward compatibility */}
            <Route
              path="/dashboard"
              element={<Navigate to="/app/dashboard" replace />}
            />
            <Route
              path="/transactions"
              element={<Navigate to="/app/transactions" replace />}
            />

            <Route
              path="/app"
              element={<Navigate to="/app/dashboard" replace />}
            />
          </Route>
        </Route>

        {/* Unknown routes */}
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </>
  );
}

const queryClient = new QueryClient();

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <Router>
        <AppContent />
      </Router>
    </QueryClientProvider>
  );
}

export default App;