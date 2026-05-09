import React, { useEffect, useState } from 'react';
import apiClient from '../api/apiClient';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from 'recharts';
import { 
  ChartBarIcon,
  InformationCircleIcon,
  DocumentTextIcon,
  EyeIcon,
  ArrowRightIcon,
  ExclamationTriangleIcon,
  CheckCircleIcon,
  XCircleIcon,
  MagnifyingGlassIcon,
  FunnelIcon,
  XMarkIcon
} from '@heroicons/react/24/outline';

const ExplanationViewer = () => {
  const [transactionId, setTransactionId] = useState('');
  const [activeTab, setActiveTab] = useState('SHAP');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [shap, setShap] = useState(null);
  const [lime, setLime] = useState(null);
  const [feedbacks, setFeedbacks] = useState([]);
  const [feedbackLoading, setFeedbackLoading] = useState(false);
  const [feedbackError, setFeedbackError] = useState('');
  const [feedbackMsg, setFeedbackMsg] = useState('');
  const [showFeedback, setShowFeedback] = useState(false);

  const formatAmount = (amount) => {
    return new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'INR',
      minimumFractionDigits: 0,
      maximumFractionDigits: 0
    }).format(amount);
  };

  const getNaturalLanguage = () => {
    try {
      if (shap?.feature_names && Array.isArray(shap.shap_values)) {
        const pairs = shap.feature_names.map((name, idx) => ({ name, value: Math.abs(shap.shap_values[idx] || 0) }));
        const top = pairs.sort((a,b) => b.value - a.value).slice(0, 3).map(p => p.name);
        if (top.length) {
          return `This prediction was influenced most by ${top.join(', ')} according to SHAP.`;
        }
      }
      const limeData = lime?.explanation_data?.feature_contributions || lime?.explanation_data;
      if (Array.isArray(limeData) && limeData.length) {
        const normalized = limeData.map(d => Array.isArray(d) ? { name: d[0], value: Math.abs(d[1]) } : d);
        const top = normalized.sort((a,b) => b.value - a.value).slice(0, 3).map(p => p.name);
        if (top.length) {
          return `Top local factors per LIME: ${top.join(', ')}.`;
        }
      }
    } catch (_) { /* noop */ }
    return 'No explanation available yet.';
  };

  const formatDate = (dateString) => {
    return new Date(dateString).toLocaleDateString('en-IN', {
      day: '2-digit',
      month: 'short',
      year: 'numeric'
    });
  };

  const formatScore = (score) => {
    return `${(score * 100).toFixed(1)}%`;
  };

  const getRiskLevelColor = (riskLevel) => {
    switch (riskLevel) {
      case 'High':
        return 'bg-red-100 text-red-800 border-red-200';
      case 'Medium':
        return 'bg-yellow-100 text-yellow-800 border-yellow-200';
      case 'Low':
        return 'bg-green-100 text-green-800 border-green-200';
      default:
        return 'bg-gray-100 text-gray-800 border-gray-200';
    }
  };

  const fetchExplanations = async () => {
    setError('');
    setLoading(true);
    setShap(null);
    setLime(null);
    try {
      const [shapRes, limeRes] = await Promise.allSettled([
        apiClient.get(`/explainability/local-explanation/${transactionId}`),
        apiClient.get(`/explainability/lime-explanation/${transactionId}`),
      ]);

      if (shapRes.status === 'fulfilled') setShap(shapRes.value?.data);
      if (limeRes.status === 'fulfilled') setLime(limeRes.value?.data);

      if (shapRes.status === 'rejected' && limeRes.status === 'rejected') {
        const msg = shapRes.reason?.response?.data?.detail || limeRes.reason?.response?.data?.detail || 'No explanation available yet.';
        setError(msg);
      }
      // Removed auto feedback fetch to avoid extra load during sign-in
    } catch (e) {
      setError(e?.response?.data?.detail || e?.message || 'Failed to load explanations');
    } finally {
      setLoading(false);
    }
  };

  const fetchFeedbacks = async () => {
    setFeedbackLoading(true);
    setFeedbackError('');
    try {
      const res = await apiClient.get('/feedback');
      const data = Array.isArray(res?.data) ? res.data : (res?.data || []);
      setFeedbacks(data);
    } catch (e) {
      setFeedbackError(e?.response?.data?.detail || 'Failed to load feedback');
    } finally {
      setFeedbackLoading(false);
    }
  };

  const submitFeedback = async (kind) => {
    if (!transactionId) return;
    setFeedbackMsg('');
    setFeedbackError('');
    try {
      await apiClient.post('/feedback/submit', { transaction_id: Number(transactionId), feedback: kind });
      setFeedbackMsg(kind === 'correct' ? 'Feedback submitted: Correct.' : 'Feedback submitted: Incorrect.');
      if (showFeedback) {
        await fetchFeedbacks();
      }
      // auto-clear message
      setTimeout(() => setFeedbackMsg(''), 2000);
    } catch (e) {
      setFeedbackError(e?.response?.data?.detail || 'Failed to submit feedback');
      setTimeout(() => setFeedbackError(''), 2500);
    }
  };

  // Optional: defer initial heavy fetch on mount if transactionId is preset
  useEffect(() => {
    if (!transactionId) return;
    const t = setTimeout(() => {
      fetchExplanations();
    }, 500);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="p-6">
      {/* Header */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-gray-900">Explanation Viewer</h1>
        <p className="text-gray-600 mt-1">AI-powered explanations for transaction anomalies</p>
      </div>

      {/* Transaction Input */}
      <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6 mb-6">
        <h2 className="text-lg font-semibold text-gray-900 mb-4">Load Explanation</h2>
        <div className="flex flex-col sm:flex-row gap-3">
          <input
            type="number"
            placeholder="Enter Transaction ID"
            value={transactionId}
            onChange={(e) => setTransactionId(e.target.value)}
            className="w-full sm:w-64 rounded-lg border border-gray-300 px-3 py-2 text-sm focus:ring-2 focus:ring-blue-500"
          />
          <button
            onClick={fetchExplanations}
            disabled={!transactionId || loading}
            className="rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:opacity-60"
          >
            {loading ? 'Loading...' : 'Fetch Explanations'}
          </button>
        </div>
        {error && (
          <div className="mt-3 rounded-lg border border-red-200 bg-red-50 p-2 text-sm text-red-700">{error}</div>
        )}
      </div>

      {/* Explanation Content */}
      {(shap || lime) && (
        <div className="space-y-6">
          {/* Tabs */}
          <div className="bg-white rounded-xl shadow-lg border border-gray-200">
            <div className="px-6 pt-4 border-b border-gray-200 flex gap-4">
              <button
                className={`pb-3 text-sm font-medium ${activeTab === 'SHAP' ? 'text-blue-600 border-b-2 border-blue-600' : 'text-gray-600'}`}
                onClick={() => setActiveTab('SHAP')}
              >
                SHAP
              </button>
              <button
                className={`pb-3 text-sm font-medium ${activeTab === 'LIME' ? 'text-purple-600 border-b-2 border-purple-600' : 'text-gray-600'}`}
                onClick={() => setActiveTab('LIME')}
              >
                LIME
              </button>
            </div>

            <div className="p-6">
              {activeTab === 'SHAP' && (
                shap ? (
                  <div>
                    <div className="flex items-center mb-4">
                      <ChartBarIcon className="h-5 w-5 text-green-600 mr-2" />
                      <h2 className="text-lg font-semibold text-gray-900">SHAP Feature Importance</h2>
                    </div>
                    <div className="h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={(shap.feature_names || []).map((name, idx) => ({ name, value: Math.abs((shap.shap_values || [])[idx] || 0) }))} layout="vertical">
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis type="number" tickFormatter={(v) => `${(v*100).toFixed(0)}%`} />
                          <YAxis dataKey="name" type="category" width={160} />
                          <Tooltip formatter={(v) => `${(v*100).toFixed(1)}%`} />
                          <Bar dataKey="value" fill="#10B981" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="mt-4 p-3 bg-blue-50 rounded-lg text-sm text-blue-800">
                      SHAP shows each feature's contribution to anomaly probability. Positive increases risk; negative decreases.
                    </div>
                  </div>
                ) : (
                  <div className="text-sm text-gray-600">No SHAP explanation available yet.</div>
                )
              )}

              {activeTab === 'LIME' && (
                lime ? (
                  <div>
                    <div className="flex items-center mb-4">
                      <DocumentTextIcon className="h-5 w-5 text-purple-600 mr-2" />
                      <h2 className="text-lg font-semibold text-gray-900">LIME Local Explanation</h2>
                    </div>
                    <div className="h-72">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={(lime.explanation_data?.feature_contributions || lime.explanation_data || []).map((d) => Array.isArray(d) ? ({ name: d[0], value: Math.abs(d[1]) }) : d)} layout="vertical">
                          <CartesianGrid strokeDasharray="3 3" />
                          <XAxis type="number" tickFormatter={(v) => `${(v*100).toFixed(0)}%`} />
                          <YAxis dataKey="name" type="category" width={160} />
                          <Tooltip formatter={(v) => `${(v*100).toFixed(1)}%`} />
                          <Bar dataKey="value" fill="#8B5CF6" />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="mt-4 p-3 bg-purple-50 rounded-lg text-sm text-purple-800">
                      LIME highlights which local conditions most influenced this prediction.
                    </div>
                  </div>
                ) : (
                  <div className="text-sm text-gray-600">No LIME explanation available yet.</div>
                )
              )}
            </div>
          </div>

          {/* Natural Language Explanation */}
          <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
            <div className="flex items-center mb-4">
              <DocumentTextIcon className="h-5 w-5 text-indigo-600 mr-2" />
              <h2 className="text-lg font-semibold text-gray-900">Natural Language Explanation</h2>
            </div>
            
            <div className="prose max-w-none">
              <p className="text-gray-700 leading-relaxed">
                {getNaturalLanguage()}
              </p>
            </div>
            
            {/* Feedback actions */}
            <div className="mt-4 flex items-center gap-2">
              <button
                onClick={() => submitFeedback('correct')}
                disabled={!transactionId}
                className="rounded-lg bg-green-600 px-3 py-1 text-xs font-medium text-white hover:bg-green-700 disabled:opacity-60"
              >
                ✅ Correct
              </button>
              <button
                onClick={() => submitFeedback('incorrect')}
                disabled={!transactionId}
                className="rounded-lg bg-red-600 px-3 py-1 text-xs font-medium text-white hover:bg-red-700 disabled:opacity-60"
              >
                ❌ Incorrect
              </button>
            </div>

            {/* Toast banners */}
            {feedbackMsg && (
              <div className="mt-3 rounded-lg border border-green-200 bg-green-50 p-2 text-sm text-green-700">{feedbackMsg}</div>
            )}
            {feedbackError && (
              <div className="mt-3 rounded-lg border border-red-200 bg-red-50 p-2 text-sm text-red-700">{feedbackError}</div>
            )}

            <div className="mt-4 flex items-center justify-between">
              <div className="flex items-center space-x-4">
                <button className="flex items-center px-4 py-2 text-sm font-medium text-green-700 bg-green-100 hover:bg-green-200 rounded-lg transition-colors">
                  <CheckCircleIcon className="h-4 w-4 mr-2" />
                  Mark as Valid
                </button>
                <button className="flex items-center px-4 py-2 text-sm font-medium text-red-700 bg-red-100 hover:bg-red-200 rounded-lg transition-colors">
                  <XCircleIcon className="h-4 w-4 mr-2" />
                  Mark as Invalid
                </button>
              </div>
              <button className="flex items-center px-4 py-2 text-sm font-medium text-blue-700 bg-blue-100 hover:bg-blue-200 rounded-lg transition-colors">
                <ArrowRightIcon className="h-4 w-4 mr-2" />
                View Similar Cases
              </button>
            </div>
          </div>
          {/* Past Feedback (Lazy panel) */}
          <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-sm font-semibold text-gray-900">Past Feedback</h3>
              <div className="flex items-center gap-3">
                {showFeedback && (
                  <button onClick={fetchFeedbacks} disabled={feedbackLoading} className="text-xs text-blue-600 hover:underline">
                    {feedbackLoading ? 'Refreshing...' : 'Refresh'}
                  </button>
                )}
                <button
                  onClick={async () => {
                    const next = !showFeedback;
                    setShowFeedback(next);
                    if (next && feedbacks.length === 0) {
                      await fetchFeedbacks();
                    }
                  }}
                  className="text-xs text-gray-600 hover:underline"
                >
                  {showFeedback ? 'Hide' : 'Show'}
                </button>
              </div>
            </div>
            {showFeedback && (
              feedbacks.length === 0 ? (
                <p className="text-sm text-gray-500">No feedback yet.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="min-w-full divide-y divide-gray-200">
                    <thead className="bg-gray-50">
                      <tr>
                        <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">ID</th>
                        <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Transaction</th>
                        <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">Feedback</th>
                        <th className="px-4 py-2 text-left text-xs font-medium text-gray-500 uppercase tracking-wider">When</th>
                      </tr>
                    </thead>
                    <tbody className="bg-white divide-y divide-gray-200">
                      {feedbacks.map((fb) => (
                        <tr key={fb.id}>
                          <td className="px-4 py-2 text-sm text-gray-700">{fb.id}</td>
                          <td className="px-4 py-2 text-sm text-gray-700">{fb.transaction_id}</td>
                          <td className="px-4 py-2 text-sm">
                            <span className="px-2 py-0.5 rounded-full bg-gray-100 text-gray-700 text-xs font-medium">{fb.feedback || fb.feedback_type || 'Unknown'}</span>
                          </td>
                          <td className="px-4 py-2 text-sm text-gray-500">{new Date(fb.created_at || fb.timestamp || Date.now()).toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )
            )}
          </div>
        </div>
      )}

      {/* Empty State */}
      {!(shap || lime) && !loading && !error && (
        <div className="text-center py-12">
          <EyeIcon className="mx-auto h-12 w-12 text-gray-400" />
          <h3 className="mt-2 text-sm font-medium text-gray-900">Select a Transaction</h3>
          <p className="mt-1 text-sm text-gray-500">
            Enter a transaction ID above to view its AI explanation.
          </p>
        </div>
      )}
    </div>
  );
};

export default ExplanationViewer;
