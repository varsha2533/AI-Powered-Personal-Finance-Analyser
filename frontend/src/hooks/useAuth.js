import { useCallback } from 'react';

export default function useAuth() {
  const getToken = useCallback(() => {
    try {
      return (
        localStorage.getItem('access_token') ||
        localStorage.getItem('token') ||
        localStorage.getItem('jwt')
      );
    } catch (_) {
      return null;
    }
  }, []);

  const logout = useCallback(() => {
    try {
      localStorage.removeItem('access_token');
      localStorage.removeItem('token');
      localStorage.removeItem('jwt');
      localStorage.removeItem('user_mini');
      localStorage.removeItem('user_mini_fetched_at');
    } catch (_) {}
    if (typeof window !== 'undefined') {
      window.location.href = '/login';
    }
  }, []);

  return { getToken, logout };
}
