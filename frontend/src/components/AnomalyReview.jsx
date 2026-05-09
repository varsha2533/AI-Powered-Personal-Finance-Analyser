// src/components/AnomalyReview.jsx
import React, { useState, useEffect, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ExclamationTriangleIcon,
  MagnifyingGlassIcon,
  ArrowTopRightOnSquareIcon,
} from '@heroicons/react/24/outline';
import {
  fetchAnomalies,
  fetchTransactionDetails,
  fetchExplanationsForTransaction,
} from '../api/apiClient';
import Modal from './ui/Modal';

const AnomalyReview = () => {
  const navigate = useNavigate();
  const [anomalies, setAnomalies] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedAnomaly, setSelectedAnomaly] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [isExplanationLoading, setIsExplanationLoading] = useState(false);

  // -------------------------
  // Formatting helpers
  // -------------------------
  const formatCurrency = (amount) =>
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

  const formatProb = (p) =>
    typeof p === 'number' ? `${(p * 100).toFixed(1)}%` : '—';

  const prettyFeatureName = (name) => {
    const mapping = {
      amount: 'Amount',
      hour: 'Hour of day',
      day_of_week: 'Day of week',
      is_weekend: 'Weekend',
      is_night: 'Late night',
      user_amount_z: 'User amount z-score',
      cat_amount_z: 'Category amount z-score',
      user_mean_amount: 'User average spend',
      cat_mean_amount: 'Category average spend',
      time_since_last_tx: 'Time since last transaction',
      gap_to_user_median: 'Gap vs typical spacing',
      rolling_5_mean_amount: 'Recent (5) avg amount',
      rolling_20_mean_amount: 'Recent (20) avg amount',
      night_x_amount: 'Night × amount',
      weekend_x_amount: 'Weekend × amount',
      high_gap_x_amount: 'High gap × amount',
      log_amount: 'Log amount',
    };
    return mapping[name] || name;
  };

  // -------------------------
  // Load anomalies + tx details
  // -------------------------
  useEffect(() => {
    let isMounted = true;

    const loadAnomalies = async () => {
      try {
        setLoading(true);
        setError(null);

        const data = await fetchAnomalies();
        if (!isMounted) return;

        // basic anomalies array
        setAnomalies(data || []);

        // fetch transactions for those anomaly transaction_ids
        const ids = [...new Set((data || []).map((a) => a.transaction_id))].filter(
          Boolean
        );
        if (ids.length > 0) {
          const transactions = await fetchTransactionDetails(ids);
          if (!isMounted) return;

          setAnomalies((prev) =>
            prev.map((anomaly) => ({
              ...anomaly,
              transaction: (transactions || []).find(
                (tx) => tx.id === anomaly.transaction_id
              ),
            }))
          );
        }
      } catch (err) {
        console.error('Error loading anomalies:', err);
        if (isMounted) {
          setError('Failed to load risk alerts. Please try again.');
        }
      } finally {
        if (isMounted) setLoading(false);
      }
    };

    loadAnomalies();
    return () => {
      isMounted = false;
    };
  }, []);

  // -------------------------
  // Search/filter
  // -------------------------
  const filteredAnomalies = useMemo(() => {
    if (!searchTerm.trim()) return anomalies;
    const term = searchTerm.toLowerCase().trim();

    return anomalies.filter((anomaly) => {
      const tx = anomaly.transaction || {};
      return (
        String(tx.id || '').toLowerCase().includes(term) ||
        (tx.description || '').toLowerCase().includes(term) ||
        (tx.category || '').toLowerCase().includes(term) ||
        String(tx.amount || '').includes(term)
      );
    });
  }, [anomalies, searchTerm]);

  // -------------------------
  // Load explanation for one anomaly
  // -------------------------
  const handleViewAnomaly = async (anomaly) => {
    if (!anomaly?.transaction_id) return;

    setSelectedAnomaly(anomaly);
    setIsExplanationLoading(true);
    setIsModalOpen(true);
    setExplanation(null);
    setError(null);

    try {
      // 🔹 Backend returns a SINGLE ExplanationRead object, not a list
      const exp = await fetchExplanationsForTransaction(anomaly.transaction_id);

      if (!exp) {
        setExplanation({ hasData: false });
        setIsExplanationLoading(false);
        return;
      }

      const expData = exp.explanation_data || {};
      const rule = expData.rule_based || {};

      const probRaw =
        typeof expData.pred_proba === 'number'
          ? expData.pred_proba
          : typeof expData.probability === 'number'
          ? expData.probability
          : null;

      const modalExplanation = {
        hasData: true,
        label: expData.final_is_anomaly ? 'Anomalous' : 'Normal',
        isAnomalous: !!expData.final_is_anomaly,
        prob: probRaw,
        threshold: expData.threshold,
        top_positive: expData.top_positive || [],
        top_negative: expData.top_negative || [],
        rule_flags: rule.rule_flags || [],
        rule_score: rule.rule_score,
        nlp_text: exp.natural_language_explanation || '',
      };

      setExplanation(modalExplanation);
    } catch (err) {
      console.error('Error fetching explanation:', err);
      setError('Failed to load explanation. Please try again.');
    } finally {
      setIsExplanationLoading(false);
    }
  };
  // -------------------------
  // UI
  // -------------------------
  return (
    <div className="p-6 text-white font-sans">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header */}
        <div className="space-y-2">
          <h1 className="text-2xl font-bold bg-gradient-to-r from-violet-400 to-indigo-300 bg-clip-text text-transparent">
            Risk Alerts
          </h1>
          <p className="text-sm text-slate-300">
            Review transactions flagged as potentially anomalous by our system.
          </p>
        </div>

        {/* Search */}
        <div className="relative">
          <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
            <MagnifyingGlassIcon className="h-4 w-4 text-slate-400" />
          </div>
          <input
            type="text"
            className="block w-full pl-10 pr-3 py-2.5 rounded-xl border border-white/10 bg-white/5 backdrop-blur-sm text-sm text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-violet-500/50 focus:border-transparent transition-all"
            placeholder="Search transactions by ID, category, or amount..."
            value={searchTerm}
            onChange={(e) => setSearchTerm(e.target.value)}
          />
        </div>

        {/* Error */}
        {error && (
          <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-400/30 text-sm text-rose-100">
            {error}
          </div>
        )}

        {/* Loading */}
        {loading && (
          <div className="flex justify-center py-12">
            <div className="animate-spin rounded-full h-8 w-8 border-t-2 border-b-2 border-violet-500"></div>
          </div>
        )}

        {/* Anomaly list */}
        {!loading && filteredAnomalies.length > 0 && (
          <div className="space-y-3">
            {filteredAnomalies.map((anomaly) => {
              const tx = anomaly.transaction || {};
              return (
                <div
                  key={anomaly.id}
                  onClick={() => handleViewAnomaly(anomaly)}
                  className="group cursor-pointer p-4 rounded-xl border border-white/10 bg-gradient-to-r from-white/5 to-white/[0.02] hover:border-violet-400/30 hover:bg-white/[0.03] transition-all duration-200"
                >
                  <div className="flex items-start justify-between">
                    <div className="space-y-1.5">
                      <div className="flex items-center space-x-2">
                        <span className="text-sm font-medium text-white">
                          #{tx.id}
                        </span>
                        <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-rose-500/20 text-rose-100 border border-rose-400/30">
                          Anomalous
                        </span>
                      </div>
                      <p className="text-sm text-slate-300">
                        {tx.category || 'Uncategorized'}
                      </p>
                      <div className="flex items-center space-x-4 text-xs text-slate-400">
                        <span>{formatDateTime(tx.timestamp)}</span>
                        <span>•</span>
                        <span className="font-medium text-white">
                          {formatCurrency(tx.amount)}
                        </span>
                      </div>
                    </div>

                    {/* Optional: still allow jump to Transactions via icon */}
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        navigate(`/app/transactions?focus=${tx.id}`);
                      }}
                      className="p-1.5 rounded-lg bg-white/5 border border-white/10 hover:bg-white/10 text-white/70 hover:text-white transition-colors"
                    >
                      <ArrowTopRightOnSquareIcon className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* Empty states */}
        {!loading && filteredAnomalies.length === 0 && searchTerm && (
          <div className="text-center py-12 rounded-xl border-2 border-dashed border-white/10">
            <ExclamationTriangleIcon className="mx-auto h-10 w-10 text-slate-400" />
            <h3 className="mt-3 text-sm font-medium text-slate-200">
              No matching transactions found
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Try adjusting your search or check back later for new anomalies.
            </p>
          </div>
        )}

        {!loading && anomalies.length === 0 && !searchTerm && (
          <div className="text-center py-12 rounded-xl border-2 border-dashed border-white/10">
            <ExclamationTriangleIcon className="mx-auto h-10 w-10 text-emerald-400/80" />
            <h3 className="mt-3 text-sm font-medium text-slate-200">
              No anomalies detected
            </h3>
            <p className="mt-1 text-xs text-slate-400">
              Your transactions look normal. New transactions will be analyzed
              automatically.
            </p>
          </div>
        )}
      </div>

      {/* Explanation Modal – full detail, NO redirect on main click */}
      <Modal isOpen={isModalOpen} onClose={() => setIsModalOpen(false)}>
        {!selectedAnomaly ? (
          <div className="py-6 text-sm text-slate-200">No transaction selected.</div>
        ) : (
          <div className="space-y-6">
            {/* Header with basic tx info */}
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-lg font-semibold text-white">
                  Transaction #{selectedAnomaly.transaction_id}
                </h3>
                {explanation && explanation.hasData && (
                  <span
                    className={[
                      'inline-flex items-center px-2.5 py-0.5 rounded-full text-[11px] font-medium border',
                      explanation.isAnomalous
                        ? 'bg-rose-500/20 text-rose-100 border-rose-400/40'
                        : 'bg-emerald-500/20 text-emerald-100 border-emerald-400/40',
                    ].join(' ')}
                  >
                    {explanation.label}
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-300">
                {formatDateTime(selectedAnomaly.transaction?.timestamp)} ·{' '}
                {formatCurrency(selectedAnomaly.transaction?.amount)} ·{' '}
                {selectedAnomaly.transaction?.category || 'Uncategorized'}
              </p>
            </div>

            {/* Loading state inside modal */}
            {isExplanationLoading && (
              <div className="flex justify-center py-6">
                <div className="animate-spin rounded-full h-6 w-6 border-t-2 border-b-2 border-violet-500"></div>
              </div>
            )}

            {/* No explanation available */}
            {!isExplanationLoading && explanation && !explanation.hasData && (
              <p className="text-sm text-slate-200">
                No detailed explanation is available yet for this transaction.
              </p>
            )}

            {/* Explanation content */}
            {!isExplanationLoading && explanation && explanation.hasData && (
              <div className="space-y-5">
                {/* Probability row */}
                <div className="flex items-center justify-between text-sm">
                  <span className="text-slate-300">Anomaly probability</span>
                  <span className="font-semibold text-white">
                    {formatProb(explanation.prob)}{' '}
                    <span className="text-xs text-slate-400">
                      (threshold {formatProb(explanation.threshold)})
                    </span>
                  </span>
                </div>

                {/* Rule flags */}
                {explanation.rule_flags && explanation.rule_flags.length > 0 && (
                  <div className="space-y-2">
                    <p className="text-xs font-medium text-slate-200">
                      Rule-based signals
                    </p>
                    <div className="flex flex-wrap gap-2">
                      {explanation.rule_flags.map((flag, idx) => (
                        <span
                          key={idx}
                          className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium bg-amber-500/15 text-amber-100 border border-amber-400/40"
                        >
                          {flag}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {/* SHAP contributions */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="space-y-2">
                    <p className="text-xs font-medium text-slate-200">
                      Factors pushing towards anomaly
                    </p>
                    {explanation.top_positive && explanation.top_positive.length > 0 ? (
                      <ul className="space-y-1.5">
                        {explanation.top_positive.map(([feat, val], idx) => (
                          <li
                            key={`${feat}-${idx}`}
                            className="flex items-center justify-between text-xs text-slate-200"
                          >
                            <span>{prettyFeatureName(feat)}</span>
                            <span className="text-rose-300 font-mono">
                              +{val.toFixed(3)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-xs text-slate-400">No strong drivers listed.</p>
                    )}
                  </div>

                  <div className="space-y-2">
                    <p className="text-xs font-medium text-slate-200">
                      Factors keeping it closer to normal
                    </p>
                    {explanation.top_negative && explanation.top_negative.length > 0 ? (
                      <ul className="space-y-1.5">
                        {explanation.top_negative.map(([feat, val], idx) => (
                          <li
                            key={`${feat}-${idx}`}
                            className="flex items-center justify-between text-xs text-slate-200"
                          >
                            <span>{prettyFeatureName(feat)}</span>
                            <span className="text-emerald-300 font-mono">
                              {val.toFixed(3)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-xs text-slate-400">
                        No strong stabilising factors listed.
                      </p>
                    )}
                  </div>
                </div>

                {/* NLP explanation */}
                {explanation.nlp_text && (
                  <div className="p-3 rounded-lg bg-white/5 border border-white/10">
                    <p className="text-xs font-medium text-slate-200 mb-1">
                      Plain-language explanation
                    </p>
                    <p className="text-sm text-slate-100 leading-relaxed">
                      {explanation.nlp_text}
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </Modal>
    </div>
  );
};

export default AnomalyReview;