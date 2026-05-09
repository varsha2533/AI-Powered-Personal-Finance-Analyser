import React, { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';

const Login = () => {
  const navigate = useNavigate();
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const onSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    
    try {
      const apiBase = process.env.REACT_APP_API_URL || 'http://localhost:8000';
      console.log('Attempting login to:', `${apiBase}/auth/login`);
      
      // Clear any existing auth data
      localStorage.removeItem('user_mini');
      
      // Clear cookies by setting an expired cookie
      document.cookie = 'session=; expires=Thu, 01 Jan 1970 00:00:00 UTC; path=/;';
      
      const response = await fetch(`${apiBase}/auth/login`, {
        method: 'POST',
        credentials: 'include',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        body: JSON.stringify({
          username: username.trim(),
          password: password.trim(),
        }),
      });

      console.log('Login response status:', response.status);
      
      if (!response.ok) {
        const errorData = await response.json().catch(() => ({}));
        throw new Error(errorData.detail || `Login failed with status ${response.status}`);
      }

      const data = await response.json();
      console.log('Login successful, response data:', data);
      
      if (!data.access_token) {
        throw new Error('No access token received from server');
      }
      
      // Store user data and token
      const userData = {
        ...(data.user || {}),
        token: data.access_token
      };
      
      console.log('Storing user data in localStorage:', {
        ...userData,
        token: userData.token ? '***' + userData.token.slice(-8) : 'none'
      });
      
      // Store the user data in localStorage
      localStorage.setItem('user_mini', JSON.stringify(userData));
      
      // Also set the token in a cookie for the API
      document.cookie = `session=Bearer ${data.access_token}; path=/; samesite=lax; max-age=${60 * 60 * 24 * 7}`; // 7 days
      
      // Force a full page reload to ensure all auth state is properly set
      window.location.href = '/app/dashboard';
      
    } catch (err) {
      console.error('Login error:', err);
      setError(err.message || 'Login failed. Please check your credentials and try again.');
      
      // Clear any partial auth state on error
      localStorage.removeItem('user_mini');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-[60vh] flex items-center justify-center px-4 font-inter">
      <div className="w-full max-w-md rounded-xl border border-gray-200 bg-white p-6 shadow-sm">
        <h2 className="mb-6 text-center text-2xl font-dm font-semibold tracking-tight text-gray-900">Login</h2>
        {error && (
          <div className="mb-4 rounded-lg border border-red-200 bg-red-50 p-2 text-sm text-red-700">{error}</div>
        )}
        <form onSubmit={onSubmit} className="space-y-4">
          <div>
            <label className="mb-1 block text-sm font-medium text-gray-700 font-inter">Username</label>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              autoComplete="username"
              required
              className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-transparent focus:outline-none focus:ring-2 focus:ring-blue-500 font-inter"
            />
          </div>
          <div>
            <label className="mb-1 block text-sm font-medium text-gray-700 font-inter">Password</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              autoComplete="current-password"
              required
              className="w-full rounded-lg border border-gray-300 px-3 py-2 text-sm focus:border-transparent focus:outline-none focus:ring-2 focus:ring-blue-500 font-inter"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-60 font-inter"
          >
            {loading ? 'Signing in...' : 'Login'}
          </button>
        </form>
        <p className="mt-4 text-center text-sm text-gray-600 font-inter">
          Don't have an account?{' '}
          <Link to="/register" className="text-blue-600 hover:underline font-inter">Register</Link>
        </p>
      </div>
    </div>
  );
};

export default Login;
