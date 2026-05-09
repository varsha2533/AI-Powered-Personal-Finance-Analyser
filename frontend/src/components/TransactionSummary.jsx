// frontend/src/components/TransactionSummary.jsx
import React, { useState, useEffect, useMemo } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  AlertCircle,
  Loader2,
  CheckCircle,
  Info,
  AlertTriangle,
} from 'lucide-react';
import apiClient, { predictAndSaveForTransaction } from '../api/apiClient';

const FEATURE_LABELS = {
  amount: 'Transaction amount',
  user_amount_z: 'Amount vs your usual',
  amount_to_user_mean: 'Distance from your average',
  amount_to_cat_mean: 'Amount vs category average',
  cat_mean_amount: 'Category average behaviour',
  cat_amount_z: 'Deviation from category normal',
  hour: 'Time of day',
  is_weekend: 'Weekend vs weekday',
  is_night: 'Night-time transaction',
  time_since_last_tx: 'Gap since last transaction',
  user_tx_count: 'Your transaction history',
  rolling_5_mean_amount: 'Recent 5 transactions avg',
  rolling_20_mean_amount: 'Recent 20 transactions avg',
  abs_user_amount_z: 'How extreme for you',
  abs_cat_amount_z: 'How extreme for category',
  day_of_week: 'Day of week',
  day_of_month: 'Day of month',
  month: 'Month of year',
};

const prettifyFeatureName = (raw) => {
  if (!raw) return '';
  if (FEATURE_LABELS[raw]) return FEATURE_LABELS[raw];
  return raw
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
};

const TransactionSummary = ({ transactionId }) => {
  // =========================
  // 1) Fetch transaction
  // =========================
  const {
    data: transaction,
    isLoading: isLoadingTx,
    isError: isTxError,
    error: txError,
  } = useQuery({
    queryKey: ['transaction', transactionId],
    queryFn: async () => {
      const { data } = await apiClient.get(`/transactions/${transactionId}`);
      return data;
    },
    enabled: !!transactionId,
  });

  // =========================
  // 2) ML prediction + SHAP + NLP (live)
  // =========================
  const [mlResult, setMlResult] = useState(null);
  const [isLoadingExp, setIsLoadingExp] = useState(false);
  const [expError, setExpError] = useState(null);
  const [hasAnalysis, setHasAnalysis] = useState(false);

  useEffect(() => {
    // Reset when transaction changes
    setMlResult(null);
    setExpError(null);
    setHasAnalysis(false);

    if (!transactionId || !transaction) return;

    let cancelled = false;

    const runAnalysis = async () => {
      try {
        setIsLoadingExp(true);
        const result = await predictAndSaveForTransaction(transaction);
        if (!cancelled) {
          setMlResult(result);
          setHasAnalysis(true);
        }
      } catch (err) {
        if (!cancelled) {
          console.error('ML predict_and_save error:', err);
          setExpError(err);
        }
      } finally {
        if (!cancelled) {
          setIsLoadingExp(false);
        }
      }
    };

    runAnalysis();

    return () => {
      cancelled = true;
    };
  }, [transactionId, transaction]);

  // =========================
  // 3) Derived values
  // =========================

  const prediction = mlResult?.prediction || {};
  const shap = mlResult?.shap || {};

  // --- combine model + rules for the final badge ---
  const modelAnomalous =
    typeof prediction.is_anomaly === 'boolean'
      ? prediction.is_anomaly
      : Boolean(shap.pred_label);

  const ruleIsAnomaly = Boolean(prediction.rule_is_anomaly);
  const isAnomalous = modelAnomalous || ruleIsAnomaly;

  const nlpExplanation =
    mlResult?.nlp_explanation ||
    'AI explanation will appear here once the analysis is complete.';

  const topPositive = Array.isArray(shap.top_positive) ? shap.top_positive : [];
  const topNegative = Array.isArray(shap.top_negative) ? shap.top_negative : [];

  const keyFactors = useMemo(() => {
    const pos = topPositive
      .slice(0, 3)
      .map(([name, value]) => ({
        name: prettifyFeatureName(name),
        rawName: name,
        value: Math.abs(Number(value) || 0),
      }));

    const neg = topNegative
      .slice(0, 3)
      .map(([name, value]) => ({
        name: prettifyFeatureName(name),
        rawName: name,
        value: Math.abs(Number(value) || 0),
      }));

    const maxPos = pos.reduce((m, f) => Math.max(m, f.value), 0.0001);
    const maxNeg = neg.reduce((m, f) => Math.max(m, f.value), 0.0001);

    const scaledPos = pos.map((f) => ({
      ...f,
      width: Math.min((f.value / maxPos) * 100, 100),
    }));

    const scaledNeg = neg.map((f) => ({
      ...f,
      width: Math.min((f.value / maxNeg) * 100, 100),
    }));

    return {
      pushingAnomaly: scaledPos,
      pushingNormal: scaledNeg,
    };
  }, [topPositive, topNegative]);

  // =========================
  // 4) Helpers
  // =========================

  const formatCurrency = (amount) => {
    if (amount == null) return '₹0.00';
    return new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'INR',
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }).format(amount);
  };

  const formatDate = (dateString) => {
    if (!dateString) return '';
    const options = {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      hour12: true,
    };
    return new Date(dateString).toLocaleString('en-IN', options);
  };

  const getBadgeConfig = () => {
    // While analysing → neutral badge, no Normal/Anomalous
    if (isLoadingExp && !hasAnalysis) {
      return {
        label: 'Analyzing…',
        className:
          'bg-slate-500/30 text-slate-100 border border-slate-400/60 flex items-center gap-1',
        icon: Loader2,
        spinning: true,
      };
    }

    // If analysis failed
    if (expError && !hasAnalysis) {
      return {
        label: 'Analysis failed',
        className:
          'bg-amber-500/20 text-amber-200 border border-amber-400/60 flex items-center gap-1',
        icon: AlertTriangle,
      };
    }

    // No analysis yet (should be rare, but safe)
    if (!hasAnalysis) {
      return {
        label: 'Not analysed yet',
        className:
          'bg-slate-600/30 text-slate-100 border border-slate-500/70',
        icon: Info,
      };
    }

    // After analysis → Normal or Anomalous
    if (isAnomalous) {
      return {
        label: 'Anomalous',
        className:
          'bg-red-500/20 text-red-300 border border-red-500/50 flex items-center gap-1',
        icon: AlertCircle,
      };
    }

    return {
      label: 'Normal',
      className:
        'bg-emerald-500/20 text-emerald-300 border border-emerald-500/50 flex items-center gap-1',
      icon: CheckCircle,
    };
  };

  const badgeConfig = getBadgeConfig();

  // =========================
  // 5) Loading / empty states
  // =========================

  if (!transactionId) {
    return (
      <div className="bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-8 flex flex-col items-center justify-center text-center h-full">
        <Info className="w-12 h-12 text-white/30 mb-4" />
        <h3 className="text-lg font-medium text-white/80 mb-1">
          No transaction selected
        </h3>
        <p className="text-sm text-white/50">
          Select a transaction from the list to view details and analysis.
        </p>
      </div>
    );
  }

  if (isLoadingTx || (!transaction && !isTxError)) {
    return (
      <div className="bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6 h-full">
        <div className="animate-pulse space-y-4">
          <div className="h-8 bg-white/10 rounded w-3/4"></div>
          <div className="h-4 bg-white/10 rounded w-1/2"></div>
          <div className="h-4 bg-white/10 rounded w-full"></div>
          <div className="h-4 bg-white/10 rounded w-2/3"></div>
        </div>
      </div>
    );
  }

  if (isTxError || !transaction) {
    return (
      <div className="bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6">
        <div className="flex items-center text-red-400 mb-4">
          <AlertCircle className="w-5 h-5 mr-2" />
          <h3 className="font-medium">Error loading transaction</h3>
        </div>
        <p className="text-sm text-white/70">
          {txError?.message ||
            'Failed to load transaction. Please try again later.'}
        </p>
      </div>
    );
  }

  // =========================
  // 6) Main UI (no feedback, only analysis, no rule-based section)
  // =========================

  const BadgeIcon = badgeConfig.icon || null;

  return (
    <div className="bg-white/5 backdrop-blur-sm border border-white/10 rounded-2xl p-6 h-full flex flex-col gap-5">
      {/* Header */}
      <div>
        <div className="flex items-start justify-between gap-3 mb-2">
          <div>
            <h2 className="text-sm font-medium text-gray-300 mb-1">
              Transaction Summary
            </h2>
            <div className="text-2xl font-bold text-white">
              {formatCurrency(transaction.amount)}
            </div>
            <div className="text-sm text-gray-300">
              {transaction.category || 'Uncategorized'}
            </div>
            <div className="text-xs text-gray-400">
              {formatDate(transaction.timestamp)}
            </div>
          </div>
          <span
            className={`px-3 py-1 rounded-full text-xs font-medium self-start ${badgeConfig.className}`}
          >
            {BadgeIcon && (
              <BadgeIcon
                className={`w-3.5 h-3.5 mr-1 ${
                  badgeConfig.spinning ? 'animate-spin' : ''
                }`}
              />
            )}
            {badgeConfig.label}
          </span>
        </div>

        {isLoadingExp && !expError && (
          <div className="flex items-center gap-2 text-xs text-blue-400 mt-1">
            <Loader2 className="w-4 h-4 animate-spin" />
            <span>Analyzing this transaction with XGBoost &amp; SHAP…</span>
          </div>
        )}
        {expError && (
          <div className="flex items-center gap-2 text-xs text-yellow-400 mt-1">
            <AlertCircle className="w-4 h-4" />
            <span>
              AI analysis failed. Showing basic details only for now.
            </span>
          </div>
        )}
      </div>

      {/* AI Insight */}
      <div>
        <h3 className="text-sm font-medium text-gray-300 mb-2">AI Insight</h3>
        <div className="bg-black/20 rounded-lg p-4 text-sm text-gray-200 whitespace-pre-line max-h-40 overflow-y-auto">
          {nlpExplanation}
        </div>
      </div>

      {/* Key Factors */}
      {hasAnalysis &&
        (keyFactors.pushingAnomaly.length > 0 ||
          keyFactors.pushingNormal.length > 0) && (
          <div>
            <h3 className="text-sm font-medium text-gray-300 mb-3">
              Key Factors Behind This Decision
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              {/* Pushing towards anomaly */}
              <div>
                <div className="text-xs font-semibold text-red-300 mb-2">
                  Pushing towards anomaly
                </div>
                {keyFactors.pushingAnomaly.length === 0 && (
                  <div className="text-xs text-gray-500">
                    No strong anomaly drivers detected.
                  </div>
                )}
                <div className="space-y-2">
                  {keyFactors.pushingAnomaly.map((f) => (
                    <div key={f.rawName} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-gray-200">{f.name}</span>
                      </div>
                      <div className="w-full bg-gray-700/50 rounded-full h-1.5">
                        <div
                          className="h-1.5 rounded-full bg-red-500"
                          style={{
                            width: `${Math.min(f.width, 100)}%`,
                            transition: 'width 0.3s ease-in-out',
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Pushing towards normal */}
              <div>
                <div className="text-xs font-semibold text-green-300 mb-2">
                  Pushing towards normal
                </div>
                {keyFactors.pushingNormal.length === 0 && (
                  <div className="text-xs text-gray-500">
                    No strong normalising factors detected.
                  </div>
                )}
                <div className="space-y-2">
                  {keyFactors.pushingNormal.map((f) => (
                    <div key={f.rawName} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-gray-200">{f.name}</span>
                      </div>
                      <div className="w-full bg-gray-700/50 rounded-full h-1.5">
                        <div
                          className="h-1.5 rounded-full bg-green-500"
                          style={{
                            width: `${Math.min(f.width, 100)}%`,
                            transition: 'width 0.3s ease-in-out',
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        )}
    </div>
  );
};

export default TransactionSummary;