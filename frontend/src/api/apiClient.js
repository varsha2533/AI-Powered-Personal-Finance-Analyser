// frontend/src/api/apiClient.js
import axios from "axios";
import { logout } from "../utils/auth";

const API_BASE_URL =
  process.env.REACT_APP_API_BASE_URL || "http://localhost:8000";

// ------------------------------------
// Axios instance
// ------------------------------------
const apiClient = axios.create({
  baseURL: API_BASE_URL,
  headers: {
    "Content-Type": "application/json",
  },
});

// ------------------------------------
// Auth token helpers
// ------------------------------------
export const setAuthToken = (token) => {
  if (token) {
    apiClient.defaults.headers.common["Authorization"] = `Bearer ${token}`;
    // Persist in localStorage (used by interceptor)
    localStorage.setItem("token", token);
  } else {
    delete apiClient.defaults.headers.common["Authorization"];
    localStorage.removeItem("token");
  }
};

// Attach token on every request
apiClient.interceptors.request.use(
  (config) => {
    const token = localStorage.getItem("token");
    if (token) {
      config.headers.Authorization = `Bearer ${token}`;
    }
    return config;
  },
  (error) => Promise.reject(error)
);

// Handle 401 globally
apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (error?.response?.status === 401) {
      logout();
      // In your app, public route is "/"
      window.location.href = "/";
    }
    return Promise.reject(error);
  }
);

// ------------------------------------
// Auth APIs
// ------------------------------------
export const loginUser = async (username, password) => {
  const res = await apiClient.post("/auth/login", {
    username,
    password,
  });
  return res.data; // { access_token, token_type, user }
};

// ------------------------------------
// Transaction APIs
// ------------------------------------

// Get transaction details for multiple IDs
export const fetchTransactionDetails = async (ids) => {
  const idParams = Array.isArray(ids) ? ids.join(",") : ids;
  const res = await apiClient.get(`/transactions/details?ids=${idParams}`);
  return res.data?.items || [];
};

// Create a transaction (no ML here, just DB)
export const createTransaction = async (transactionPayload) => {
  // { amount, category, description?, timestamp? }
  const res = await apiClient.post("/transactions/", transactionPayload);
  return res.data; // TransactionRead
};

// List transactions
export const fetchTransactions = async (params = {}) => {
  const res = await apiClient.get("/transactions/", { params });
  return res.data;
};

// Get single transaction
export const fetchTransactionById = async (transactionId) => {
  const res = await apiClient.get(`/transactions/${transactionId}`);
  return res.data;
};

// ------------------------------------
// ML APIs (XGB V7 + SHAP + NLP)
// ------------------------------------

// Simple predict (no DB save)
export const predictAnomaly = async (payload) => {
  const res = await apiClient.post("/ml/predict", payload);
  return res.data;
};

// Full pipeline: predict + SHAP + NLP + save to DB
export const predictAndSaveForTransaction = async (transaction) => {
  const payload = {
    transaction_id: transaction.id,
    amount: transaction.amount,
    category: transaction.category,
    description: transaction.description ?? "",
    user_id: transaction.user_id,
    timestamp: transaction.timestamp,
  };

  const res = await apiClient.post("/ml/predict_and_save", payload);
  return res.data;
};

// ------------------------------------
// Weekly Spending API
// ------------------------------------

export const fetchWeeklySpending = async (year, month) => {
  const res = await apiClient.get('/dashboard/weekly-spending', {
    params: { year, month },
  });
  return res.data || [];
};
// ---------------------------
// Dashboard extra APIs
// ---------------------------

export const fetchMonthlySpending = async (year) => {
  const res = await apiClient.get('/dashboard/monthly-spending', {
    params: { year },
  });
  return res.data || [];
};

export const fetchCategoryBreakdown = async (rangeKey) => {
  const res = await apiClient.get('/dashboard/category-breakdown', {
    params: { range: rangeKey },
  });
  return res.data || { total_spending: 0, category_breakdown: {} };
};
// ---------------------------
// Dashboard overall stats
// ---------------------------

export const fetchOverallSummary = async () => {
  const res = await apiClient.get('/dashboard/overall-summary');
  return res.data || {
    total_transactions: 0,
    total_spending: 0,
    total_anomalies: 0,
    total_feedback: 0,
  };
};

// ------------------------------------
// Anomaly & Explanation APIs
// ------------------------------------

// List anomalies for current user
export const fetchAnomalies = async () => {
  const res = await apiClient.get("/anomalies");
  return res.data || [];
};

// (You aren't using this right now, but keeping it in case)
export const fetchAnomalyDetails = async (anomalyId) => {
  const res = await apiClient.get(`/anomalies/${anomalyId}`);
  return res.data;
};

// 🔥 Get the *latest saved explanation* for a transaction
// Used by AnomalyReview modal
export const fetchExplanationsForTransaction = async (transactionId) => {
  try {
    const res = await apiClient.get(
      `/transactions/${transactionId}/explanation`
    );
    // Shape: ExplanationRead
    // {
    //   id, transaction_id, model_type,
    //   explanation_data, natural_language_explanation, ...
    // }
    return res.data;
  } catch (error) {
    console.error("Error fetching explanation for transaction:", error);
    return null; // Let UI handle "no explanation"
  }
};

export default apiClient;
