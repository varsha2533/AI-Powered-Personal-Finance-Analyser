import React, { useEffect, useState } from 'react';
import { 
  ChartBarIcon,
  ArrowTrendingUpIcon,
  ArrowTrendingDownIcon,
  ExclamationTriangleIcon,
  CurrencyDollarIcon,
  CalendarIcon,
  ArrowUpIcon,
  ArrowDownIcon
} from '@heroicons/react/24/outline';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar, PieChart, Pie, Cell } from 'recharts';
import apiClient from '../api/apiClient';

const Insights = () => {
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [summary, setSummary] = useState(null); // transactions/summary
  const [anomalySummary, setAnomalySummary] = useState(null); // anomalies/summary
  const [timeseries, setTimeseries] = useState([]); // transactions/timeseries
  const [anomalyFreq, setAnomalyFreq] = useState([]); // anomalies/frequency
  const [anomalyTs, setAnomalyTs] = useState([]); // anomalies/timeseries

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        setLoading(true);
        const [sumRes, anSumRes, tsRes, afRes, aTsRes] = await Promise.all([
          apiClient.get('/transactions/summary'),
          apiClient.get('/anomalies/summary'),
          apiClient.get('/transactions/timeseries', { params: { granularity: 'week' } }),
          apiClient.get('/anomalies/frequency', { params: { by: 'category' } }),
          apiClient.get('/anomalies/timeseries', { params: { granularity: 'week' } }),
        ]);
        if (!active) return;
        setSummary(sumRes.data);
        setAnomalySummary(anSumRes.data);
        setTimeseries(tsRes.data || []);
        setAnomalyFreq(afRes.data || []);
        setAnomalyTs(aTsRes.data || []);
        setError(null);
      } catch (e) {
        if (!active) return;
        setError('Failed to load insights. Please ensure you are logged in.');
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => { active = false; };
  }, []);

  const COLORS = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6', '#06B6D4'];

  const formatAmount = (amount) => {
    return new Intl.NumberFormat('en-IN', {
      style: 'currency',
      currency: 'INR',
      minimumFractionDigits: 0,
      maximumFractionDigits: 0
    }).format(amount);
  };

  const formatAmountShort = (amount) => {
    if (amount >= 100000) {
      return `₹${(amount / 100000).toFixed(1)}L`;
    } else if (amount >= 1000) {
      return `₹${(amount / 1000).toFixed(0)}k`;
    }
    return `₹${amount}`;
  };

  // Calculate insights
  const timeseriesData = timeseries.map((t) => ({ week: t.period, amount: t.total_spend }));
  const totalSpending = timeseries.reduce((sum, t) => sum + (t.total_spend || 0), 0);
  const avgWeekly = timeseries.length ? totalSpending / timeseries.length : 0;
  const totalAnomalies = anomalySummary?.total_anomalies ?? 0;
  const spendingChange = timeseries.length >= 2 ? ((timeseries[timeseries.length - 1].total_spend - timeseries[timeseries.length - 2].total_spend) / Math.max(timeseries[timeseries.length - 2].total_spend, 1)) * 100 : 0;
  const anomalyChange = 0; // not tracked in this endpoint; keep 0 for now

  const categorySpendingData = Object.entries(summary?.category_breakdown || {}).map(([name, total], i) => ({ name, value: Math.round(total || 0), color: COLORS[i % COLORS.length] }));
  const anomalyFrequencyData = anomalyFreq;

  // Format week period like '2025- W34' or '2025-34' variants to 'Week 34, 2025'
  const formatPeriodToWeek = (period) => {
    if (!period) return '';
    try {
      // Accept formats like '2025-W34', '2025-34', '2025-34'
      const cleaned = String(period).replace('W', '');
      const parts = cleaned.split('-');
      const year = parts[0];
      const week = parts[1];
      if (year && week) return `Week ${parseInt(week, 10)}, ${year}`;
      return `Week ${period}`;
    } catch (_) {
      return `Week ${period}`;
    }
  };

  // Compute highest/lowest spending week
  const highestWeek = timeseries.length ? timeseries.reduce((a, b) => (b.total_spend > a.total_spend ? b : a)) : null;
  const lowestWeek = timeseries.length ? timeseries.reduce((a, b) => (b.total_spend < a.total_spend ? b : a)) : null;

  // Compute peak anomaly month and trend from anomalies timeseries
  const peakAnomaly = anomalyTs.length ? anomalyTs.reduce((a, b) => (b.anomaly_count > a.anomaly_count ? b : a)) : null;
  const anomalyTrend = anomalyTs.length >= 2
    ? ((anomalyTs[anomalyTs.length - 1].anomaly_count - anomalyTs[anomalyTs.length - 2].anomaly_count) /
        Math.max(anomalyTs[anomalyTs.length - 2].anomaly_count, 1)) * 100
    : 0;

  // Most problematic category from frequency list
  const topCategory = anomalyFrequencyData.length ? anomalyFrequencyData[0] : null;

  return (
    <div className="p-6">
      {/* Header */}
      <div className="mb-6">
        <h1 className="text-2xl font-bold text-gray-900">Financial Insights</h1>
        <p className="text-gray-600 mt-1">Comprehensive analysis of your financial patterns and trends</p>
      </div>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6 mb-8">
        {/* Total Spending */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">Total Spending</p>
              <p className="text-2xl font-bold text-gray-900">{formatAmountShort(totalSpending)}</p>
              <p className="text-sm text-gray-500">This year</p>
            </div>
            <div className="w-12 h-12 bg-blue-100 rounded-lg flex items-center justify-center">
              <CurrencyDollarIcon className="h-6 w-6 text-blue-600" />
            </div>
          </div>
        </div>

        {/* Average Weekly */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">Avg Weekly</p>
              <p className="text-2xl font-bold text-gray-900">{formatAmountShort(avgWeekly)}</p>
              <p className="text-sm text-gray-500">Per week</p>
            </div>
            <div className="w-12 h-12 bg-green-100 rounded-lg flex items-center justify-center">
              <ArrowTrendingUpIcon className="h-6 w-6 text-green-600" />
            </div>
          </div>
        </div>

        {/* Total Anomalies */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">Total Anomalies</p>
              <p className="text-2xl font-bold text-gray-900">{totalAnomalies}</p>
              <p className="text-sm text-gray-500">This year</p>
            </div>
            <div className="w-12 h-12 bg-red-100 rounded-lg flex items-center justify-center">
              <ExclamationTriangleIcon className="h-6 w-6 text-red-600" />
            </div>
          </div>
        </div>

        {/* Weekly Change */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-sm font-medium text-gray-600">Weekly Change</p>
              <div className="flex items-center">
                {spendingChange >= 0 ? (
                  <ArrowUpIcon className="h-4 w-4 text-red-500 mr-1" />
                ) : (
                  <ArrowDownIcon className="h-4 w-4 text-green-500 mr-1" />
                )}
                <span className={`text-lg font-bold ${spendingChange >= 0 ? 'text-red-600' : 'text-green-600'}`}>
                  {Math.abs(spendingChange).toFixed(1)}%
                </span>
              </div>
              <p className="text-sm text-gray-500">vs last week</p>
            </div>
            <div className="w-12 h-12 bg-yellow-100 rounded-lg flex items-center justify-center">
              <ChartBarIcon className="h-6 w-6 text-yellow-600" />
            </div>
          </div>
        </div>
      </div>

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
        {/* Spending Trends Chart */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Weekly Spending Trends</h3>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={timeseriesData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis 
                  dataKey="week" 
                  stroke="#6b7280"
                  fontSize={12}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis 
                  stroke="#6b7280"
                  fontSize={12}
                  tickLine={false}
                  axisLine={false}
                  tickFormatter={(value) => `₹${(value / 1000).toFixed(0)}k`}
                />
                <Tooltip 
                  contentStyle={{
                    backgroundColor: 'white',
                    border: '1px solid #e5e7eb',
                    borderRadius: '8px',
                    boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.1)'
                  }}
                  formatter={(value) => [formatAmount(value), 'Spending']}
                  labelFormatter={(label) => `Week: ${formatPeriodToWeek(label)}`}
                />
                <Line 
                  type="monotone" 
                  dataKey="amount" 
                  stroke="#3B82F6" 
                  strokeWidth={3}
                  dot={{ fill: '#3B82F6', strokeWidth: 2, r: 4 }}
                  activeDot={{ r: 6, stroke: '#3B82F6', strokeWidth: 2 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Anomaly Frequency Chart */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Anomaly Frequency by Category</h3>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={anomalyFrequencyData} layout="horizontal">
                <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                <XAxis 
                  type="number"
                  stroke="#6b7280"
                  fontSize={12}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis 
                  dataKey="category"
                  type="category"
                  stroke="#6b7280"
                  fontSize={12}
                  tickLine={false}
                  axisLine={false}
                  width={80}
                />
                <Tooltip 
                  contentStyle={{
                    backgroundColor: 'white',
                    border: '1px solid #e5e7eb',
                    borderRadius: '8px',
                    boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.1)'
                  }}
                  formatter={(value, name, props) => [
                    `${value} anomalies (${props.payload.percentage}%)`,
                    'Count'
                  ]}
                />
                <Bar dataKey="count" fill="#EF4444" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Top Spending Categories */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Top Spending Categories</h3>
          <div className="h-80 min-h-[320px] w-full">
            <ResponsiveContainer width="100%" height="100%" minHeight={320}>
              <PieChart>
                <Pie
                  data={categorySpendingData.length > 0 ? categorySpendingData : [{ name: 'No Data', value: 1 }]}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={120}
                  paddingAngle={2}
                  dataKey="value"
                >
                  {categorySpendingData.length > 0 ? (
                    categorySpendingData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))
                  ) : (
                    <Cell key="no-data" fill="#e5e7eb" />
                  )}
                </Pie>
                <Tooltip 
                  contentStyle={{
                    backgroundColor: 'white',
                    border: '1px solid #e5e7eb',
                    borderRadius: '8px',
                    boxShadow: '0 4px 6px -1px rgba(0, 0, 0, 0.1)'
                  }}
                  formatter={(value, name, props) => {
                    if (props.payload.name === 'No Data') return ['No data available', ''];
                    return [formatAmount(value), 'Amount'];
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Category Legend and Details */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Category Breakdown</h3>
          <div className="space-y-4">
            {categorySpendingData.map((item, index) => (
              <div key={index} className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
                <div className="flex items-center">
                  <div 
                    className="w-4 h-4 rounded-full mr-3" 
                    style={{ backgroundColor: item.color }}
                  ></div>
                  <span className="text-sm font-medium text-gray-900">{item.name}</span>
                </div>
                <div className="text-right">
                  <p className="text-sm font-bold text-gray-900">{formatAmount(item.value)}</p>
                  <p className="text-xs text-gray-500">
                    {((item.value / categorySpendingData.reduce((sum, cat) => sum + cat.value, 0)) * 100).toFixed(1)}%
                  </p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Weekly Trends Analysis */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Spending Analysis */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Weekly Spending Analysis</h3>
          <div className="space-y-4">
            <div className="flex items-center justify-between p-3 bg-blue-50 rounded-lg">
            <div className="flex items-center">
              <ArrowTrendingUpIcon className="h-5 w-5 text-blue-600 mr-2" />
              <span className="text-sm font-medium text-blue-900">Highest Week</span>
            </div>
              <div className="text-right">
                <p className="text-sm font-bold text-blue-900">{formatPeriodToWeek(highestWeek?.period) || '—'}</p>
                <p className="text-xs text-blue-700">{formatAmount(highestWeek?.total_spend || 0)}</p>
              </div>
            </div>
            
            <div className="flex items-center justify-between p-3 bg-green-50 rounded-lg">
            <div className="flex items-center">
              <ArrowTrendingDownIcon className="h-5 w-5 text-green-600 mr-2" />
              <span className="text-sm font-medium text-green-900">Lowest Week</span>
            </div>
              <div className="text-right">
                <p className="text-sm font-bold text-green-900">{formatPeriodToWeek(lowestWeek?.period) || '—'}</p>
                <p className="text-xs text-green-700">{formatAmount(lowestWeek?.total_spend || 0)}</p>
              </div>
            </div>

            <div className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
              <div className="flex items-center">
                <CalendarIcon className="h-5 w-5 text-gray-600 mr-2" />
                <span className="text-sm font-medium text-gray-900">Average Weekly</span>
              </div>
              <div className="text-right">
                <p className="text-sm font-bold text-gray-900">{formatAmount(avgWeekly)}</p>
                <p className="text-xs text-gray-700">7-day average</p>
              </div>
            </div>
          </div>
        </div>

        {/* Anomaly Analysis */}
        <div className="bg-white rounded-xl shadow-lg border border-gray-200 p-6">
          <h3 className="text-lg font-semibold text-gray-900 mb-4">Anomaly Pattern Analysis</h3>
          <div className="space-y-4">
            <div className="flex items-center justify-between p-3 bg-red-50 rounded-lg">
              <div className="flex items-center">
                <ExclamationTriangleIcon className="h-5 w-5 text-red-600 mr-2" />
                <span className="text-sm font-medium text-red-900">Peak Anomaly Week</span>
              </div>
              <div className="text-right">
                <p className="text-sm font-bold text-red-900">{formatPeriodToWeek(peakAnomaly?.period) || '—'}</p>
                <p className="text-xs text-red-700">{peakAnomaly ? `${peakAnomaly.anomaly_count} anomalies` : 'No data'}</p>
              </div>
            </div>
            
            <div className="flex items-center justify-between p-3 bg-yellow-50 rounded-lg">
              <div className="flex items-center">
                <ChartBarIcon className="h-5 w-5 text-yellow-600 mr-2" />
                <span className="text-sm font-medium text-yellow-900">Most Problematic Category</span>
              </div>
              <div className="text-right">
                <p className="text-sm font-bold text-yellow-900">{topCategory?.category || '—'}</p>
                <p className="text-xs text-yellow-700">{topCategory ? `${topCategory.percentage}% of anomalies` : 'No data'}</p>
              </div>
            </div>

            <div className="flex items-center justify-between p-3 bg-gray-50 rounded-lg">
              <div className="flex items-center">
                <ArrowTrendingUpIcon className="h-5 w-5 text-gray-600 mr-2" />
                <span className="text-sm font-medium text-gray-900">Anomaly Trend</span>
              </div>
              <div className="text-right">
                <p className="text-sm font-bold text-gray-900">{`${anomalyTrend >= 0 ? '+' : ''}${anomalyTrend.toFixed(1)}%`}</p>
                <p className="text-xs text-gray-700">vs last week</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Insights;
