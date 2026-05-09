// src/pages/Feedback.jsx
import React, { useEffect, useMemo, useState } from 'react';
import {
  ChatBubbleLeftRightIcon,
  CheckCircleIcon,
  XCircleIcon,
  PaperAirplaneIcon,
  MagnifyingGlassIcon,
} from '@heroicons/react/24/outline';
import { useNavigate } from 'react-router-dom';
import apiClient from '../api/apiClient';
import { toast } from '../utils/toast';

// Map backend → simple UI label
// is_anomaly_correct: true → Agree, false → Disagree
const mapBackendFeedback = (fb) => {
  const feedback_type = fb.is_anomaly_correct ? 'Agree' : 'Disagree';
  return {
    ...fb,
    feedback_type,
  };
};

const Feedback = () => {
  const navigate = useNavigate();

  const [selectedTransaction, setSelectedTransaction] = useState(null);
  const [feedbackType, setFeedbackType] = useState('');
  const [comments, setComments] = useState('');

  // Search + filter in history
  const [searchTerm, setSearchTerm] = useState('');
  const [filterType, setFilterType] = useState('All');

  // Search in "Submit Feedback"
  const [txSearchTerm, setTxSearchTerm] = useState('');

  const [transactions, setTransactions] = useState([]);
  const [feedbacks, setFeedbacks] = useState([]);
  const [anomalies, setAnomalies] = useState([]);

  const [editingTxId, setEditingTxId] = useState(null);
  const [editType, setEditType] = useState('');
  const [editComments, setEditComments] = useState('');
  const [isSavingEdit, setIsSavingEdit] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  // Feedback choices
  const feedbackTypes = [
    {
      value: 'Agree',
      label: 'This looks right to me',
      icon: CheckCircleIcon,
      color: 'text-emerald-300',
    },
    {
      value: 'Disagree',
      label: 'This doesn’t look right',
      icon: XCircleIcon,
      color: 'text-rose-300',
    },
  ];

  // Helpers
  const formatAmount = (amount) =>
    new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'INR',
      minimumFractionDigits: 0,
      maximumFractionDigits: 0,
    }).format(amount ?? 0);

  const formatDateTime = (dateString) =>
    dateString
      ? new Date(dateString).toLocaleString('en-IN', {
          day: '2-digit',
          month: 'short',
          year: 'numeric',
          hour: '2-digit',
          minute: '2-digit',
        })
      : '';

  const getFeedbackTypeColor = (type) => {
    switch (type) {
      case 'Agree':
        return 'bg-emerald-500/15 text-emerald-200 border-emerald-400/40';
      case 'Disagree':
        return 'bg-rose-500/15 text-rose-200 border-rose-400/40';
      default:
        return 'bg-slate-500/15 text-slate-200 border-slate-400/40';
    }
  };

  const getAnomalyBadgeClasses = (isAnomalous) =>
    isAnomalous
      ? 'bg-rose-500/15 text-rose-200 border-rose-400/40'
      : 'bg-emerald-500/15 text-emerald-200 border-emerald-400/40';

  // Load data
  useEffect(() => {
    let active = true;

    const load = async () => {
      try {
        setLoading(true);
        setError(null);

        const [txRes, fbRes, anRes] = await Promise.all([
          apiClient.get('/transactions'),
          apiClient.get('/feedbacks'),
          apiClient.get('/anomalies'),
        ]);

        if (!active) return;

        setTransactions(txRes.data || []);
        setFeedbacks((fbRes.data || []).map(mapBackendFeedback));
        setAnomalies(anRes.data || []);
      } catch (err) {
        if (!active) return;
        console.error('Error loading feedback page data:', err);
        setError(
          'Failed to load transactions or feedback. Please check your login.'
        );
      } finally {
        if (active) setLoading(false);
      }
    };

    load();
    return () => {
      active = false;
    };
  }, []);

  // Derived maps/sets
  const anomalousTxIds = useMemo(
    () => new Set(anomalies.map((a) => a.transaction_id)),
    [anomalies]
  );

  const latestFeedbacks = useMemo(() => {
    const byTx = new Map();
    for (const fb of feedbacks) {
      const existing = byTx.get(fb.transaction_id);
      if (!existing) {
        byTx.set(fb.transaction_id, fb);
      } else {
        const a = new Date(existing.created_at || 0).getTime();
        const b = new Date(fb.created_at || 0).getTime();
        if (b >= a) byTx.set(fb.transaction_id, fb);
      }
    }
    return Array.from(byTx.values()).sort(
      (a, b) =>
        new Date(b.created_at || 0).getTime() -
        new Date(a.created_at || 0).getTime()
    );
  }, [feedbacks]);

  const reviewedTxIds = useMemo(
    () => new Set(latestFeedbacks.map((fb) => fb.transaction_id)),
    [latestFeedbacks]
  );

  // ✅ All unreviewed transactions
  const unreviewedTransactions = useMemo(
    () => transactions.filter((tx) => !reviewedTxIds.has(tx.id)),
    [transactions, reviewedTxIds]
  );

  // ✅ What to show in the cards: filter by search, then limit to 2
  const visibleTransactions = useMemo(() => {
    const term = txSearchTerm.trim().toLowerCase();
    let list = unreviewedTransactions;

    if (term) {
      list = list.filter((tx) => {
        const idMatch = String(tx.id).toLowerCase().includes(term);
        const catMatch = (tx.category || '').toLowerCase().includes(term);
        return idMatch || catMatch;
      });
    }

    return list.slice(0, 2);
  }, [unreviewedTransactions, txSearchTerm]);

  // For history: lookup tx by id
  const txById = useMemo(
    () => new Map(transactions.map((tx) => [tx.id, tx])),
    [transactions]
  );

  // Feedback history search + filter
  const filteredFeedback = useMemo(() => {
    const term = searchTerm.trim().toLowerCase();

    return latestFeedbacks.filter((feedback) => {
      const baseText =
        (feedback.comments || feedback.feedback_text || '').toLowerCase();
      const txId = String(feedback.transaction_id ?? '').toLowerCase();

      const matchesSearch =
        !term || txId.includes(term) || baseText.includes(term);
      const matchesFilter =
        filterType === 'All' || feedback.feedback_type === filterType;

      return matchesSearch && matchesFilter;
    });
  }, [latestFeedbacks, searchTerm, filterType]);

  // Build payload for /feedbacks
  const buildPayloadFromTypeAndComments = (type, commentsText, txId) => {
    let is_anomaly_correct = true;
    if (type === 'Disagree') is_anomaly_correct = false;

    const trimmed = (commentsText || '').trim();
    const feedback_text = trimmed ? `${type}: ${trimmed}` : type;

    return {
      transaction_id: Number(txId),
      feedback_text,
      is_anomaly_correct,
    };
  };

  // Submit feedback
  const handleSubmitFeedback = async (e) => {
    e.preventDefault();
    if (!selectedTransaction || !feedbackType) {
      alert(
        'Please select a transaction and choose whether the decision looks right or not.'
      );
      return;
    }

    try {
      const payload = buildPayloadFromTypeAndComments(
        feedbackType,
        comments,
        selectedTransaction.id
      );

      const res = await apiClient.post('/feedbacks', payload);
      const created = mapBackendFeedback(res.data);

      setFeedbacks((prev) => [created, ...prev]);

      // Clear selection and search so this tx disappears from cards
      setSelectedTransaction(null);
      setFeedbackType('');
      setComments('');
      setTxSearchTerm('');

      toast?.success?.('Feedback submitted');
    } catch (err) {
      console.error('Error submitting feedback:', err);
      toast?.error?.('Failed to submit feedback') ??
        alert('Failed to submit feedback');
    }
  };

  // Edit feedback
  const startEdit = (feedback) => {
    setEditingTxId(feedback.transaction_id);
    setEditType(feedback.feedback_type || 'Agree');
    setEditComments(feedback.comments || feedback.feedback_text || '');
  };

  const cancelEdit = () => {
    setEditingTxId(null);
    setEditType('');
    setEditComments('');
  };

  const saveEdit = async (feedback) => {
    if (!editType) {
      alert('Please choose if the decision looks right or not.');
      return;
    }
    setIsSavingEdit(true);
    try {
      const payload = buildPayloadFromTypeAndComments(
        editType,
        editComments,
        feedback.transaction_id
      );

      const res = await apiClient.post('/feedbacks', payload);
      const created = mapBackendFeedback(res.data);
      setFeedbacks((prev) => [created, ...prev]);

      cancelEdit();
      toast?.success?.('Feedback updated');
    } catch (err) {
      console.error('Error updating feedback:', err);
      toast?.error?.('Failed to update feedback') ??
        alert('Failed to update feedback');
    } finally {
      setIsSavingEdit(false);
    }
  };

  return (
    <div className="p-6 text-white font-inter space-y-6">
      {/* Header */}
      <div className="space-y-1">
        <h1 className="text-2xl font-semibold text-white">
          Feedback &amp; Review
        </h1>
        <p className="text-sm text-slate-200/80">
          Tell us if a transaction&apos;s decision looks right to you or not.
          Your feedback helps improve future alerts.
        </p>
      </div>

      {/* Errors / Loading */}
      {error && (
        <div className="mb-2 text-sm text-rose-100 bg-rose-500/10 border border-rose-400/40 rounded-xl px-4 py-2">
          {error}
        </div>
      )}
      {loading && (
        <div className="mb-2 text-sm text-slate-100 bg-slate-500/10 border border-slate-400/40 rounded-xl px-4 py-2">
          Loading data…
        </div>
      )}

      {/* Submit Feedback */}
      <div className="rounded-2xl border border-white/10 bg-white/5 backdrop-blur-md px-5 py-5 space-y-5">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-lg font-semibold text-white">Submit Feedback</h2>
          <button
            type="button"
            onClick={() => navigate('/app/transactions')}
            className="text-xs text-slate-200/80 hover:text-white underline underline-offset-4"
          >
            Go to Transactions →
          </button>
        </div>

        <form onSubmit={handleSubmitFeedback} className="space-y-6">
          {/* Transaction Selection */}
          <div className="space-y-3">
            <label className="block text-sm font-medium text-slate-100">
              Select Transaction <span className="text-rose-300">*</span>
            </label>

            {transactions.length === 0 ? (
              <p className="text-xs text-slate-200/70">
                No transactions found. Add a transaction first to give feedback.
              </p>
            ) : unreviewedTransactions.length === 0 ? (
              <p className="text-xs text-slate-200/80">
                All your transactions already have feedback. You can edit them
                in Feedback History below.
              </p>
            ) : (
              <>
                {/* 🔍 Search bar ABOVE cards */}
                <div className="space-y-2">
                  <label className="block text-xs font-medium text-slate-100">
                    Search by ID or category
                  </label>
                  <div className="relative max-w-md">
                    <MagnifyingGlassIcon className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-300/80" />
                    <input
                      type="text"
                      placeholder="e.g. 615675 or Groceries"
                      value={txSearchTerm}
                      onChange={(e) => setTxSearchTerm(e.target.value)}
                      className="w-full pl-9 pr-3 py-2 rounded-lg bg-white/10 border border-white/20 text-sm text-slate-50 placeholder-white/60 outline-none focus:border-violet-300/80 focus:bg-white/15"
                    />
                  </div>
                </div>

                {/* Cards: filtered list, max 2 */}
                <div className="mt-3">
                  {visibleTransactions.length === 0 ? (
                    <p className="text-xs text-slate-300/80">
                      No transactions match your search.
                    </p>
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      {visibleTransactions.map((tx) => {
                        const isSelected = selectedTransaction?.id === tx.id;
                        const isAnomalous = anomalousTxIds.has(tx.id);

                        return (
                          <button
                            type="button"
                            key={tx.id}
                            onClick={() => setSelectedTransaction(tx)}
                            className={[
                              'text-left rounded-xl border px-4 py-3 transition-colors',
                              'bg-white/5 hover:bg-white/10',
                              isSelected
                                ? 'border-violet-400/70'
                                : 'border-white/10',
                            ].join(' ')}
                          >
                            <div className="flex items-center justify-between mb-1.5">
                              <h3 className="text-sm font-semibold text-white">
                                ID: {tx.id}
                              </h3>
                              <div className="flex items-center gap-2">
                                <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border border-white/20 bg-white/10 text-slate-50">
                                  {tx.category || 'Uncategorized'}
                                </span>
                                <span
                                  className={
                                    'inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border ' +
                                    getAnomalyBadgeClasses(isAnomalous)
                                  }
                                >
                                  {isAnomalous ? 'Anomalous' : 'Normal'}
                                </span>
                              </div>
                            </div>
                            <p className="text-[11px] text-slate-200/80 mb-1">
                              {formatDateTime(tx.timestamp)}
                            </p>
                            <div className="text-xs text-slate-100">
                              {formatAmount(tx.amount)}
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              </>
            )}
          </div>

          {/* Feedback Type */}
          <div className="space-y-3">
            <label className="block text-sm font-medium text-slate-100">
              Does this decision look right to you?{' '}
              <span className="text-rose-300">*</span>
            </label>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {feedbackTypes.map((type) => {
                const isActive = feedbackType === type.value;
                return (
                  <button
                    key={type.value}
                    type="button"
                    onClick={() => setFeedbackType(type.value)}
                    className={[
                      'flex items-center gap-2 rounded-xl border px-3 py-3 text-left text-sm transition-colors',
                      'bg-white/5 hover:bg-white/10',
                      isActive
                        ? 'border-violet-300/80'
                        : 'border-white/10',
                    ].join(' ')}
                  >
                    <type.icon className={`h-5 w-5 ${type.color}`} />
                    <span className="text-slate-50 font-medium">
                      {type.label}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Comments */}
          <div className="space-y-2">
            <label className="block text-sm font-medium text-slate-100">
              Additional Comments (optional)
            </label>
            <textarea
              value={comments}
              onChange={(e) => setComments(e.target.value)}
              rows={4}
              className="w-full px-3 py-2 rounded-lg bg-white/10 border border-white/20 text-sm text-slate-50 placeholder-white/60 outline-none focus:border-violet-300/80 focus:bg-white/15"
              placeholder='Example: “This was a planned medical expense at midnight, high but normal for me.”'
            />
          </div>

          {/* Submit Button */}
          <div className="flex justify-end">
            <button
              type="submit"
              className="inline-flex items-center px-5 py-2.5 rounded-xl bg-gradient-to-r from-violet-500 to-fuchsia-500 text-sm font-semibold text-white hover:opacity-90 transition-all"
            >
              <PaperAirplaneIcon className="h-4 w-4 mr-2" />
              Submit Feedback
            </button>
          </div>
        </form>
      </div>

      {/* Feedback History */}
      <div className="rounded-2xl border border-white/10 bg-white/5 backdrop-blur-md px-5 py-5 space-y-4">
        {/* Search + filter row at top */}
        <div className="space-y-3">
          <div className="flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
            <div className="relative w-full md:w-80">
              <MagnifyingGlassIcon className="absolute left-3 top-1/2 -translate-y-1/2 h-4 w-4 text-slate-300/80" />
              <input
                type="text"
                placeholder="Search by ID or text…"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                className="w-full pl-9 pr-3 py-2 rounded-lg bg-white/10 border border-white/20 text-xs text-slate-50 placeholder-white/60 outline-none focus:border-violet-300/80 focus:bg-white/15"
              />
            </div>
            <div className="flex items-center gap-2">
              <select
                value={filterType}
                onChange={(e) => setFilterType(e.target.value)}
                className="px-3 py-2 rounded-lg bg-white/10 border border-white/20 text-xs text-slate-50 outline-none focus:border-violet-300/80"
              >
                <option value="All">All feedback</option>
                <option value="Agree">Agree</option>
                <option value="Disagree">Disagree</option>
              </select>
              <button
                type="button"
                onClick={() => {
                  setSearchTerm('');
                  setFilterType('All');
                }}
                className="text-[11px] text-slate-200/80 hover:text-white"
              >
                Clear
              </button>
            </div>
          </div>
        </div>

        <h2 className="text-lg font-semibold text-white pt-2">
          Feedback History
        </h2>

        {/* Feedback List */}
        <div className="space-y-3">
          {filteredFeedback.map((feedback) => {
            const isEditing = editingTxId === feedback.transaction_id;
            const tx = txById.get(feedback.transaction_id);
            const category = tx?.category || 'Uncategorized';
            const isAnomalous = anomalousTxIds.has(feedback.transaction_id);

            return (
              <div
                key={feedback.transaction_id}
                className="rounded-xl border border-white/10 bg-white/5 px-4 py-3 hover:bg-white/10 transition-colors"
              >
                <div className="flex items-start justify-between gap-2 mb-2">
                  <div className="space-y-1">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-medium text-slate-200">
                        ID: {feedback.transaction_id}
                      </span>
                      <span className="text-xs text-slate-200/90">
                        {category}
                      </span>
                      <span
                        className={
                          'inline-flex items-center px-2 py-0.5 rounded-full border text-[11px] font-medium ' +
                          getAnomalyBadgeClasses(isAnomalous)
                        }
                      >
                        {isAnomalous ? 'Anomalous' : 'Normal'}
                      </span>
                      <span
                        className={
                          'inline-flex items-center px-2 py-0.5 rounded-full border text-[11px] font-medium ' +
                          getFeedbackTypeColor(feedback.feedback_type)
                        }
                      >
                        {feedback.feedback_type}
                      </span>
                    </div>
                  </div>
                  <div className="flex flex-col items-end gap-1">
                    <span className="text-[11px] text-slate-300/80">
                      {formatDateTime(feedback.created_at)}
                    </span>
                    {!isEditing && (
                      <button
                        type="button"
                        onClick={() => startEdit(feedback)}
                        className="text-[11px] text-violet-200 hover:text-violet-100 underline underline-offset-4"
                      >
                        Edit
                      </button>
                    )}
                  </div>
                </div>

                {isEditing ? (
                  <div className="mt-2 space-y-3">
                    <div className="space-y-2">
                      <p className="text-[11px] text-slate-200/80">
                        Update your feedback:
                      </p>
                      <div className="flex flex-wrap gap-2">
                        {feedbackTypes.map((type) => {
                          const active = editType === type.value;
                          return (
                            <button
                              key={type.value}
                              type="button"
                              onClick={() => setEditType(type.value)}
                              className={[
                                'flex items-center gap-1.5 rounded-full px-3 py-1 text-[11px] border',
                                'bg-white/5 hover:bg-white/10',
                                active
                                  ? 'border-violet-300/80'
                                  : 'border-white/15',
                              ].join(' ')}
                            >
                              <type.icon
                                className={`h-4 w-4 ${type.color}`}
                              />
                              <span>{type.label}</span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                    <div className="space-y-1">
                      <p className="text-[11px] text-slate-200/80">
                        Update comments:
                      </p>
                      <textarea
                        rows={3}
                        value={editComments}
                        onChange={(e) => setEditComments(e.target.value)}
                        className="w-full px-3 py-2 rounded-lg bg-white/10 border border-white/20 text-xs text-slate-50 placeholder-white/60 outline-none focus:border-violet-300/80 focus:bg-white/15"
                        placeholder="Explain briefly why this looked right or not."
                      />
                    </div>
                    <div className="flex justify-end gap-2">
                      <button
                        type="button"
                        onClick={cancelEdit}
                        className="px-3 py-1.5 rounded-lg border border-white/20 text-xs text-slate-100 hover:bg-white/10"
                        disabled={isSavingEdit}
                      >
                        Cancel
                      </button>
                      <button
                        type="button"
                        onClick={() => saveEdit(feedback)}
                        className="px-3 py-1.5 rounded-lg bg-gradient-to-r from-violet-500 to-fuchsia-500 text-xs font-semibold text-white hover:opacity-90 disabled:opacity-60"
                        disabled={isSavingEdit}
                      >
                        {isSavingEdit ? 'Saving…' : 'Save'}
                      </button>
                    </div>
                  </div>
                ) : (
                  (feedback.comments || feedback.feedback_text) && (
                    <div className="mt-2">
                      <p className="text-xs text-slate-100 bg-white/5 rounded-lg px-3 py-2">
                        {feedback.comments || feedback.feedback_text}
                      </p>
                    </div>
                  )
                )}
              </div>
            );
          })}
        </div>

        {/* Empty State */}
        {filteredFeedback.length === 0 && !loading && (
          <div className="text-center py-8">
            <ChatBubbleLeftRightIcon className="mx-auto h-10 w-10 text-slate-400" />
            <h3 className="mt-2 text-sm font-medium text-slate-50">
              No feedback yet
            </h3>
            <p className="mt-1 text-xs text-slate-300">
              Submit feedback above to record whether decisions looked right to
              you or not.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};

export default Feedback;