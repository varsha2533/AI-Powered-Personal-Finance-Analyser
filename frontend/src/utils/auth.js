// frontend/src/utils/auth.js

export const setAuthToken = (token) => {
  if (token) {
    localStorage.setItem('token', token);
  } else {
    localStorage.removeItem('token');
  }
};

export const getAuthToken = () => {
  return localStorage.getItem('token');
};

export const isAuthenticated = () => {
  return !!getAuthToken();
};

export const logout = () => {
  localStorage.removeItem('token');
  // Clear any other user-related data
  localStorage.removeItem('user');
  // Redirect to login
  window.location.href = '/login';
};
