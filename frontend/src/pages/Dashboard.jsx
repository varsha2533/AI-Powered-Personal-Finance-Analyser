// frontend/src/pages/Dashboard.jsx
import React, { useEffect, useState, useMemo } from 'react';
import { 
  ArrowUpRight, 
  ArrowDownRight, 
  ChevronRight, 
  TrendingUp, 
  CreditCard, 
  AlertCircle, 
  MessageSquare,
  ChevronLeft,
  ChevronRight as ChevronRightIcon,
} from 'lucide-react';
import {
  PieChart,
  Pie,
  Cell,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import apiClient, {
  fetchMonthlySpending,
  fetchCategoryBreakdown,
  fetchOverallSummary,
} from '../api/apiClient';

/* ---------- Defaults & helpers ---------- */

// Default empty data structure
const defaultDashboardData = {
  user: {
    id: null,
    name: 'User',
    email: '',
  },
  transactions_summary: {
    total_transactions: 0,
    total_spending: 0,
    category_breakdown: {},
  },
  anomalies_summary: {
    total_anomalies: 0,
    recent_anomalies: [],
  },
  recent_feedback: [],
  transactions_timeseries: [],
  recent_transactions: [],
};

// 12-month skeleton in case backend returns partial / empty
const generateEmptyTrendData = () => {
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  return months.map((month) => ({
    month,
    amount: 0,
  }));
};

// Gradient color references for the pie slices
const COLORS = [
  'url(#colorGradient1)',
  'url(#colorGradient2)',
  'url(#colorGradient3)',
  'url(#colorGradient4)',
  'url(#colorGradient5)',
  'url(#colorGradient6)',
];

const GradientColors = () => (
  <defs>
    <linearGradient id="colorGradient1" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor="#3B82F6" />
      <stop offset="100%" stopColor="#1D4ED8" />
    </linearGradient>
    <linearGradient id="colorGradient2" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor="#10B981" />
      <stop offset="100%" stopColor="#059669" />
    </linearGradient>
    <linearGradient id="colorGradient3" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor="#F59E0B" />
      <stop offset="100%" stopColor="#D97706" />
    </linearGradient>
    <linearGradient id="colorGradient4" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor="#EF4444" />
      <stop offset="100%" stopColor="#DC2626" />
    </linearGradient>
    <linearGradient id="colorGradient5" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor="#8B5CF6" />
      <stop offset="100%" stopColor="#7C3AED" />
    </linearGradient>
    <linearGradient id="colorGradient6" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stopColor="#EC4899" />
      <stop offset="100%" stopColor="#DB2777" />
    </linearGradient>
  </defs>
);

/* ---------- Component ---------- */

const Dashboard = () => {
  const [dashboardData, setDashboardData] = useState(defaultDashboardData);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);

  // Year selector for bar chart
  const [selectedYear, setSelectedYear] = useState(new Date().getFullYear());
  const [monthlySpendingData, setMonthlySpendingData] = useState(generateEmptyTrendData());
  const [monthlyLoading, setMonthlyLoading] = useState(false);

  // Global / overall stats for cards
  const [overallSummary, setOverallSummary] = useState(null);
  const [overallLoading, setOverallLoading] = useState(true);

  // Range selector for pie chart
  const [categoryRange, setCategoryRange] = useState('this_month'); // this_month | last_month | last_3_months
  const [categoryData, setCategoryData] = useState({
    total_spending: 0,
    category_breakdown: {},
  });
  const [categoryLoading, setCategoryLoading] = useState(false);

  /* ---------- Fetch core dashboard summary (current-month window) ---------- */
  useEffect(() => {
    const fetchDashboardData = async () => {
      try {
        setIsLoading(true);
        const response = await apiClient.get('/dashboard/summary');
        const data = response.data;

        const transformedData = {
          user: {
            id: data.user?.id || null,
            name: data.user?.username || data.user?.name || 'User',
            email: data.user?.email || '',
          },
          transactions_summary: {
            total_transactions: data.transactions_summary?.total_transactions || 0,
            total_spending: data.transactions_summary?.total_spending || 0,
            category_breakdown: data.transactions_summary?.category_breakdown || {},
          },
          anomalies_summary: {
            total_anomalies: data.anomalies_summary?.total_anomalies || 0,
            recent_anomalies: data.anomalies_summary?.recent_anomalies || [],
          },
          recent_feedback: data.recent_feedback || [],
          transactions_timeseries: data.transactions_timeseries || [],
          recent_transactions: data.recent_transactions || [],
        };

        setDashboardData(transformedData);
        setError(null);
      } catch (err) {
        console.error('Error fetching dashboard data:', err);

        if (err.response?.status === 401 || err.response?.status === 403) {
          localStorage.removeItem('access_token');
          localStorage.removeItem('user_mini');
          window.location.href = '/';
          return;
        }

        setError('Failed to load dashboard data. Showing empty dashboard.');
        setDashboardData(defaultDashboardData);
      } finally {
        setIsLoading(false);
      }
    };

    fetchDashboardData();
  }, []);

  // Destructure after loading summary
  const {
    user,
    transactions_summary,
    anomalies_summary,
    recent_transactions = [],
    recent_feedback = [],
  } = dashboardData;

  /* ---------- Fetch overall (all-time) summary for cards ---------- */
  useEffect(() => {
    const loadOverall = async () => {
      try {
        setOverallLoading(true);
        const data = await fetchOverallSummary();
        // expect: { total_transactions, total_spending, total_anomalies, total_feedback }
        setOverallSummary(data || null);
      } catch (err) {
        console.error('Error fetching overall summary:', err);
        setOverallSummary(null);
      } finally {
        setOverallLoading(false);
      }
    };

    loadOverall();
  }, []);

  /* ---------- Fetch monthly spending (bar chart) ---------- */
  useEffect(() => {
    const loadMonthly = async () => {
      try {
        setMonthlyLoading(true);
        const apiData = await fetchMonthlySpending(selectedYear); // [{ month, amount }]
        const base = generateEmptyTrendData();
        const byMonth = {};

        (apiData || []).forEach((row) => {
          // row.month is already 'Jan', 'Feb', ...
          byMonth[row.month] =
            typeof row.amount === 'number'
              ? row.amount
              : parseFloat(row.amount || 0);
        });

        const merged = base.map((m) => ({
          month: m.month,
          amount: Number((byMonth[m.month] || 0).toFixed(2)),
        }));

        setMonthlySpendingData(merged);
      } catch (err) {
        console.error('Error fetching monthly spending:', err);
        setMonthlySpendingData(generateEmptyTrendData());
      } finally {
        setMonthlyLoading(false);
      }
    };

    loadMonthly();
  }, [selectedYear]);

  /* ---------- Fetch category breakdown (pie chart) ---------- */
  useEffect(() => {
    const loadCategory = async () => {
      try {
        setCategoryLoading(true);
        const data = await fetchCategoryBreakdown(categoryRange);
        setCategoryData({
          total_spending: data.total_spending || 0,
          category_breakdown: data.category_breakdown || {},
        });
      } catch (err) {
        console.error('Error fetching category breakdown:', err);
        // Fallback to current-month summary window if API fails
        setCategoryData({
          total_spending: transactions_summary.total_spending || 0,
          category_breakdown: transactions_summary.category_breakdown || {},
        });
      } finally {
        setCategoryLoading(false);
      }
    };

    // Only run once summary is loaded
    if (!isLoading) {
      loadCategory();
    }
  }, [categoryRange, isLoading, transactions_summary]);

  /* ---------- Pie chart data (using categoryData) ---------- */
  const pieData = useMemo(() => {
    const breakdown = categoryData.category_breakdown || {};
    const total = categoryData.total_spending || 0;

    const rawData = Object.entries(breakdown).map(([name, amount], index) => ({
      name: name || 'Uncategorized',
      amount: Math.abs(parseFloat(amount) || 0),
      color: ['#3B82F6', '#10B981', '#F59E0B', '#8B5CF6', '#EC4899'][index % 5],
    }));

    const denom = total || 1;

    return rawData.length > 0
      ? rawData.map((item) => ({
          ...item,
          percent: Math.round((item.amount / denom) * 100) || 0,
          value: item.amount,
        }))
      : [
          {
            name: 'No Data',
            amount: 1,
            percent: 100,
            color: '#6B7280',
            value: 1,
          },
        ];
  }, [categoryData]);

  /* ---------- Global values for cards (all-time) ---------- */
  const totalSpentAllTime =
    overallSummary && typeof overallSummary.total_spending === 'number'
      ? overallSummary.total_spending
      : transactions_summary.total_spending || 0;

  const totalTransactionsAllTime =
    overallSummary && typeof overallSummary.total_transactions === 'number'
      ? overallSummary.total_transactions
      : transactions_summary.total_transactions || 0;

  const totalAnomaliesAllTime =
    overallSummary && typeof overallSummary.total_anomalies === 'number'
      ? overallSummary.total_anomalies
      : anomalies_summary.total_anomalies || 0;

  const totalFeedbackAllTime =
    overallSummary && typeof overallSummary.total_feedback === 'number'
      ? overallSummary.total_feedback
      : recent_feedback.length || 0;

  /* ---------- Summary cards (now using ALL-TIME stats) ---------- */
  const summaryCards = [
    {
      id: 1,
      title: 'Total Spent (All Time)',
      value: overallLoading
        ? '…'
        : `₹${(totalSpentAllTime || 0).toLocaleString('en-IN')}`,
      change: 'All-time total',
      icon: <TrendingUp className="w-5 h-5" />,
      gradient: 'from-blue-500 to-purple-600',
      iconColor: 'text-blue-400',
      iconBg: 'bg-blue-500/20',
      trend: 'stable',
    },
    {
      id: 2,
      title: 'Transactions (All Time)',
      value: overallLoading ? '…' : totalTransactionsAllTime || 0,
      change: 'All-time count',
      icon: <CreditCard className="w-5 h-5" />,
      gradient: 'from-emerald-500 to-teal-600',
      iconColor: 'text-emerald-300',
      iconBg: 'bg-emerald-500/20',
      trend: 'stable',
    },
    {
      id: 3,
      title: 'Anomalies (All Time)',
      value: overallLoading ? '…' : totalAnomaliesAllTime || 0,
      change: 'All-time anomalies',
      icon: <AlertCircle className="w-5 h-5" />,
      gradient: 'from-amber-500 to-orange-600',
      iconColor: 'text-amber-300',
      iconBg: 'bg-amber-500/20',
      trend: 'stable',
    },
    {
      id: 4,
      title: 'Feedback (All Time)',
      value: overallLoading ? '…' : totalFeedbackAllTime || 0,
      change: 'All-time feedback',
      icon: <MessageSquare className="w-5 h-5" />,
      gradient: 'from-pink-500 to-rose-600',
      iconColor: 'text-pink-300',
      iconBg: 'bg-pink-500/20',
      trend: 'stable',
    },
  ];

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-64 bg-gradient-to-br from-[#0b1026] via-[#1e1b4b] to-[#3b0764]">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-indigo-500" />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#0b1026] via-[#1e1b4b] to-[#3b0764] text-white p-4 md:p-6">
      {/* Error banner */}
      {error && (
        <div className="mb-6 p-4 bg-rose-500/10 border border-rose-500/30 rounded-lg flex items-center justify-between">
          <div className="flex items-center">
            <AlertCircle className="w-5 h-5 text-rose-400 mr-3" />
            <span className="text-rose-400">{error}</span>
          </div>
          <button
            onClick={() => window.location.reload()}
            className="text-sm font-medium text-rose-300 hover:text-white"
          >
            Retry
          </button>
        </div>
      )}

      {/* Header */}
      <header className="flex justify-between items-center mb-6">
        <div>
          <h1 className="text-2xl font-bold">Welcome back, {user?.name || 'User'}!</h1>
          <p className="text-gray-400">Here's what's happening with your finances</p>
        </div>
      </header>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 mb-6">
        {summaryCards.map((card) => (
          <div
            key={card.id}
            className={`bg-gradient-to-r ${card.gradient} rounded-2xl p-5 text-white`}
          >
            <div className="flex justify-between items-start">
              <div>
                <p className="text-sm font-medium text-white/80">{card.title}</p>
                <p className="text-2xl font-bold mt-1">{card.value}</p>
                <p className="text-xs mt-2 flex items-center">
                  {card.trend === 'up' ? (
                    <ArrowUpRight className="w-4 h-4 text-green-400 mr-1" />
                  ) : card.trend === 'down' ? (
                    <ArrowDownRight className="w-4 h-4 text-rose-400 mr-1" />
                  ) : (
                    <ChevronRight className="w-4 h-4 text-amber-400 mr-1" />
                  )}
                  {card.change}
                </p>
              </div>
              <div className={`p-2 rounded-lg ${card.iconBg}`}>
                {React.cloneElement(card.icon, {
                  className: `w-5 h-5 ${card.iconColor}`,
                })}
              </div>
            </div>
          </div>
        ))}
      </div>

      {/* Main Content */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Left Column - Charts */}
        <div className="lg:col-span-2 space-y-6">
          {/* Spending by Category */}
          <div className="bg-white/5 backdrop-blur-sm rounded-2xl p-6 border border-white/10">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-lg font-semibold">Spending by Category</h2>
              <select
                className="bg-white/5 border border-white/10 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-indigo-500"
                value={categoryRange}
                onChange={(e) => setCategoryRange(e.target.value)}
              >
                <option value="this_month">This Month</option>
                <option value="last_month">Last Month</option>
                <option value="last_3_months">Last 3 Months</option>
              </select>
            </div>

            {categoryLoading ? (
              <div className="flex items-center justify-center py-16">
                <div className="animate-spin rounded-full h-8 w-8 border-t-2 border-b-2 border-indigo-500" />
              </div>
            ) : (
              <div className="flex flex-col md:flex-row items-center">
                {/* Pie Chart */}
                <div style={{ width: 300, height: 300 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <GradientColors />
                      <Pie
                        data={pieData}
                        cx="50%"
                        cy="50%"
                        innerRadius={60}
                        outerRadius={80}
                        paddingAngle={2}
                        dataKey="value"
                      >
                        {pieData.map((entry, index) => (
                          <Cell
                            key={`cell-${index}`}
                            fill={COLORS[index % COLORS.length]}
                            stroke="rgba(0, 0, 0, 0.3)"
                            strokeWidth={1}
                          />
                        ))}
                      </Pie>
                      <Tooltip
                        formatter={(value) => [`₹${value.toLocaleString('en-IN')}`, 'Amount']}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>

                {/* Category breakdown */}
                <div className="w-full md:w-1/2 mt-6 md:mt-0 md:pl-6">
                  <h4 className="text-xs font-medium text-gray-400 mb-4">
                    CATEGORY BREAKDOWN
                  </h4>
                  <div className="space-y-3 max-h-[200px] overflow-y-auto pr-2">
                    {pieData[0]?.name !== 'No Data' ? (
                      pieData.map((category, index) => (
                        <div key={index} className="flex items-center justify-between">
                          <div className="flex items-center">
                            <div
                              className="w-3 h-3 rounded-full mr-3"
                              style={{ backgroundColor: category.color }}
                            />
                            <span className="text-sm text-gray-300">
                              {category.name}
                            </span>
                          </div>
                          <div className="text-right">
                            <p className="text-sm font-medium text-white">
                              ₹{category.amount.toLocaleString('en-IN')}
                            </p>
                            <p className="text-xs text-gray-400">
                              {category.percent}%
                            </p>
                          </div>
                        </div>
                      ))
                    ) : (
                      <p className="text-sm text-gray-400 text-center py-4">
                        No category data available
                      </p>
                    )}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Monthly Spending */}
          <div className="bg-white/5 backdrop-blur-sm rounded-2xl p-6 border border-white/10">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-lg font-semibold">Monthly Spending</h2>
              <div className="flex items-center space-x-2">
                <button
                  onClick={() => setSelectedYear((prev) => prev - 1)}
                  className="p-1 rounded hover:bg-white/10"
                >
                  <ChevronLeft className="w-4 h-4" />
                </button>
                <span className="text-sm font-medium">{selectedYear}</span>
                <button
                  onClick={() => setSelectedYear((prev) => prev + 1)}
                  className="p-1 rounded hover:bg-white/10"
                >
                  <ChevronRightIcon className="w-4 h-4" />
                </button>
              </div>
            </div>

            <div style={{ height: 400 }}>
              {monthlyLoading ? (
                <div className="flex items-center justify-center h-full">
                  <div className="animate-spin rounded-full h-8 w-8 border-t-2 border-b-2 border-indigo-500" />
                </div>
              ) : (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={monthlySpendingData}>
                    <CartesianGrid
                      strokeDasharray="3 3"
                      stroke="rgba(255, 255, 255, 0.05)"
                      vertical={false}
                    />
                    <XAxis
                      dataKey="month"
                      tick={{ fill: 'rgba(255, 255, 255, 0.6)', fontSize: 12 }}
                      axisLine={false}
                      tickLine={false}
                    />
                    <YAxis
                      tick={{ fill: 'rgba(255, 255, 255, 0.6)', fontSize: 12 }}
                      axisLine={false}
                      tickLine={false}
                      tickFormatter={(value) => `₹${value / 1000}k`}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: 'rgba(15, 23, 42, 0.95)',
                        border: '1px solid rgba(255, 255, 255, 0.1)',
                        borderRadius: '6px',
                        color: 'white',
                        fontSize: '12px',
                        padding: '8px 12px',
                      }}
                      formatter={(value) => [
                        `₹${value.toLocaleString('en-IN')}`,
                        'Amount',
                      ]}
                      labelFormatter={(label) => `Month: ${label}`}
                    />
                    <defs>
                      <linearGradient id="barGradient" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#3B82F6" />
                        <stop offset="100%" stopColor="#1D4ED8" />
                      </linearGradient>
                    </defs>
                    <Bar
                      dataKey="amount"
                      radius={[4, 4, 0, 0]}
                      fill="url(#barGradient)"
                    />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </div>
          </div>
        </div>

        {/* Right Column - Recent Activity */}
        <div className="space-y-6">
          {/* Recent Anomalies */}
          <div className="bg-white/5 backdrop-blur-sm rounded-2xl p-6 border border-white/10">
            <div className="mb-6">
              <h2 className="text-lg font-semibold">Recent Anomalies</h2>
            </div>

            <div className="space-y-3 max-h-[420px] overflow-y-auto">
              {anomalies_summary.recent_anomalies?.length > 0 ? (
                anomalies_summary.recent_anomalies.map((anomaly, index) => (
                  <div
                    key={anomaly.id || index}
                    className="p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center space-x-3">
                        <div className="p-2 rounded-lg bg-rose-500/10 text-rose-400">
                          <AlertCircle className="w-5 h-5" />
                        </div>
                        <div>
                          <h3 className="text-sm font-medium">Suspicious Activity</h3>
                          <p className="text-xs text-gray-400">
                            {anomaly.category || 'Transaction'}
                          </p>
                        </div>
                      </div>
                      <div className="text-right">
                        <p className="text-sm font-medium">
                          {anomaly.amount
                            ? `₹${Math.abs(anomaly.amount).toLocaleString('en-IN')}`
                            : 'N/A'}
                        </p>
                        <p className="text-xs text-gray-400">
                          {anomaly.timestamp
                            ? new Date(anomaly.timestamp).toLocaleDateString()
                            : 'Recent'}
                        </p>
                      </div>
                    </div>
                    {anomaly.description && (
                      <p className="text-xs text-gray-400 mt-2 line-clamp-2">
                        {anomaly.description}
                      </p>
                    )}
                  </div>
                ))
              ) : (
                <div className="text-center py-8 text-gray-400">
                  <p>No anomalies detected</p>
                  <p className="text-xs mt-1">Your transactions look normal</p>
                </div>
              )}
            </div>
          </div>

          {/* Recent Transactions */}
          <div className="bg-white/5 backdrop-blur-sm rounded-2xl p-6 border border-white/10">
            <div className="mb-6">
              <h2 className="text-lg font-semibold">Recent Transactions</h2>
            </div>

            <div className="space-y-3 max-h-[420px] overflow-y-auto">
              {recent_transactions.length > 0 ? (
                recent_transactions.slice(0, 4).map((tx, index) => (
                  <div
                    key={tx.id || index}
                    className="p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center space-x-3">
                        <div className="p-2 rounded-lg bg-indigo-500/10 text-indigo-400">
                          <CreditCard className="w-5 h-5" />
                        </div>
                        <div>
                          <h3 className="text-sm font-medium">
                            {tx.description || 'Transaction'}
                          </h3>
                          <p className="text-xs text-gray-400">
                            {tx.category || 'Uncategorized'}
                          </p>
                        </div>
                      </div>
                      <div className="text-right">
                        <p
                          className={`text-sm font-medium ${
                            parseFloat(tx.amount || 0) < 0
                              ? 'text-rose-400'
                              : 'text-emerald-400'
                          }`}
                        >
                          {tx.amount
                            ? `₹${Math.abs(parseFloat(tx.amount)).toLocaleString('en-IN')}`
                            : 'N/A'}
                        </p>
                        <p className="text-xs text-gray-400">
                          {tx.date
                            ? new Date(tx.date).toLocaleDateString()
                            : 'Recent'}
                        </p>
                      </div>
                    </div>
                  </div>
                ))
              ) : (
                <div className="text-center py-8 text-gray-400">
                  <p>No recent transactions</p>
                  <p className="text-xs mt-1">Your transactions will appear here</p>
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Dashboard;