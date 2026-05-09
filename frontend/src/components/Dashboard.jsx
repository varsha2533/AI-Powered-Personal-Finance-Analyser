import React, { useEffect, useState } from 'react';
import { 
  ArrowUpRight, 
  ArrowDownRight, 
  Bell, 
  HelpCircle, 
  ChevronRight, 
  TrendingUp, 
  CreditCard, 
  AlertCircle, 
  MessageSquare,
  ChevronDown,
  ChevronLeft,
  ChevronRight as ChevronRightIcon,
} from 'lucide-react';
import { PieChart, Pie, Cell, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import apiClient from '../api/apiClient'; // ✅ NEW: use apiClient

// Default empty data structure
const defaultDashboardData = {
  user: {
    id: null,
    name: 'User',
    email: ''
  },
  transactions_summary: {
    total_transactions: 0,
    total_spending: 0,
    category_breakdown: {}
  },
  anomalies_summary: {
    total_anomalies: 0,
    recent_anomalies: []
  },
  recent_feedback: [],
  transactions_timeseries: [],
  recent_transactions: []
};

// Generate empty trend data for the last 6 months
const generateEmptyTrendData = () => {
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  return months.map(month => ({
    month,
    amount: 0
  }));
};

// Filter transactions by year
const filterTransactionsByYear = (transactions, year) => {
  if (!transactions || !transactions.length) return [];
  
  const monthlyData = Array(12).fill(0);
  
  transactions.forEach(tx => {
    const date = new Date(tx.date || tx.timestamp);
    if (date.getFullYear() === year) {
      const month = date.getMonth();
      monthlyData[month] += Math.abs(parseFloat(tx.amount) || 0);
    }
  });
  
  return monthlyData.map((amount, index) => ({
    month: new Date(2000, index, 1).toLocaleString('default', { month: 'short' }),
    amount: parseFloat(amount.toFixed(2))
  }));
};

// Gradient colors for charts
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

const Dashboard = () => {
  const [dashboardData, setDashboardData] = useState(defaultDashboardData);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  const [lastUpdated, setLastUpdated] = useState(new Date().toLocaleTimeString());
  const [selectedYear, setSelectedYear] = useState(new Date().getFullYear());

  // Fetch dashboard data
  useEffect(() => {
    const fetchDashboardData = async () => {
      try {
        setIsLoading(true);

        // ✅ use apiClient so token + cookies are sent automatically
        const response = await apiClient.get('/dashboard/summary');
        const data = response.data;

        const transformedData = {
          user: {
            id: data.user?.id || null,
            name: data.user?.username || data.user?.name || 'User',
            email: data.user?.email || ''
          },
          transactions_summary: {
            total_transactions: data.transactions_summary?.total_transactions || 0,
            total_spending: data.transactions_summary?.total_spending || 0,
            category_breakdown: data.transactions_summary?.category_breakdown || {}
          },
          anomalies_summary: {
            total_anomalies: data.anomalies_summary?.total_anomalies || 0,
            recent_anomalies: data.anomalies_summary?.recent_anomalies || []
          },
          recent_feedback: data.recent_feedback || [],
          transactions_timeseries: data.transactions_timeseries || [],
          recent_transactions: data.recent_transactions || []
        };

        setDashboardData(transformedData);
        setLastUpdated(new Date().toLocaleTimeString());
        setError(null);
      } catch (err) {
        console.error('Error fetching dashboard data:', err);

        // ✅ if unauthorized, clear token & send to login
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

  // Destructure with fallbacks
  const {
    user,
    transactions_summary,
    anomalies_summary,
    recent_transactions,
    transactions_timeseries = [],
    recent_feedback,
  } = dashboardData;

  // Process transactions data for the selected year
  const monthlySpendingData = React.useMemo(() => {
    const filtered = filterTransactionsByYear(transactions_timeseries, selectedYear);
    return filtered.length ? filtered : generateEmptyTrendData();
  }, [transactions_timeseries, selectedYear]);

  const username = user?.name || 'User';

  // Summary cards
  const summaryCards = [
    {
      id: 1,
      title: 'Total Spent',
      value: `₹${(transactions_summary.total_spending || 0).toLocaleString('en-IN')}`,
      change: 'No previous data',
      icon: <TrendingUp className="w-5 h-5" />,
      gradient: 'from-blue-500 to-purple-600',
      iconColor: 'text-blue-300',
      iconBg: 'bg-blue-500/20',
      trend: 'stable',
    },
    {
      id: 2,
      title: 'Transactions',
      value: transactions_summary.total_transactions || 0,
      change: 'No previous data',
      icon: <CreditCard className="w-5 h-5" />,
      gradient: 'from-emerald-500 to-teal-600',
      iconColor: 'text-emerald-300',
      iconBg: 'bg-emerald-500/20',
      trend: 'stable',
    },
    {
      id: 3,
      title: 'Anomalies',
      value: anomalies_summary.total_anomalies || 0,
      change: 'No previous data',
      icon: <AlertCircle className="w-5 h-5" />,
      gradient: 'from-amber-500 to-orange-600',
      iconColor: 'text-amber-300',
      iconBg: 'bg-amber-500/20',
      trend: 'stable',
    },
    {
      id: 4,
      title: 'Feedback',
      value: recent_feedback.length || 0,
      change: 'No previous data',
      icon: <MessageSquare className="w-5 h-5" />,
      gradient: 'from-pink-500 to-rose-600',
      iconColor: 'text-pink-300',
      iconBg: 'bg-pink-500/20',
      trend: 'stable',
    },
  ];

  const getTrendColor = (trend) => {
    switch (trend) {
      case 'up':
        return 'text-green-500';
      case 'down':
        return 'text-rose-500';
      default:
        return 'text-amber-500';
    }
  };

  const getTrendIcon = (trend) => {
    const Icon =
      trend === 'up' ? ArrowUpRight : trend === 'down' ? ArrowDownRight : ChevronRight;
    return <Icon className={`w-4 h-4 ${getTrendColor(trend)}`} />;
  };

  // Category / pie data
  const rawCategoryData = Object.entries(transactions_summary.category_breakdown || {}).map(
    ([name, amount], index) => ({
      name: name || 'Uncategorized',
      amount: parseFloat(amount) || 0,
      color: ['#3B82F6', '#10B981', '#F59E0B', '#8B5CF6', '#EC4899'][index % 5],
    })
  );

  const totalSpent = transactions_summary.total_spending || 1;
  const pieData =
    rawCategoryData.length > 0
      ? rawCategoryData.map((item) => ({
          ...item,
          percent: Math.round((item.amount / totalSpent) * 100) || 0,
          value: item.amount,
        }))
      : [{ name: 'No Data', amount: 1, percent: 100, color: '#6B7280', value: 1 }];

  // timeseries line chart data (still used for other visual logic if needed)
  const lineData =
    (transactions_timeseries || []).length > 0
      ? transactions_timeseries.map((item) => ({
          month: item.month || 'Jan',
          amount: parseFloat(item.amount) || 0,
        }))
      : generateEmptyTrendData();

  // Recent transactions / anomalies for cards
  const recentTransactions = (recent_transactions || []).slice(0, 5).map((tx) => ({
    id: tx.id,
    title: tx.merchant || 'Transaction',
    category: tx.category || 'Uncategorized',
    amount: parseFloat(tx.amount) || 0,
    date: tx.timestamp || new Date().toISOString(),
  }));

  const recentAnomalies = (anomalies_summary.recent_anomalies || []).slice(0, 5).map((a) => ({
    id: a.id,
    title: 'Anomaly Detected',
    category: a.category || 'Transaction',
    amount: parseFloat(a.amount) || 0,
    description: a.description || 'Unusual activity detected',
    timestamp: a.timestamp || new Date().toISOString(),
  }));

  if (isLoading) {
    return (
      <div className="flex items-center justify-center h-64 bg-gradient-to-br from-[#0b1026] via-[#1e1b4b] to-[#3b0764]">
        <div className="animate-spin rounded-full h-12 w-12 border-t-2 border-b-2 border-indigo-500" />
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-[#0b1026] via-[#1e1b4b] to-[#3b0764] text-white p-4 md:p-6">
      {/* Error banner (non-blocking) */}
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
          <h1 className="text-2xl font-bold">Welcome back, {username}!</h1>
          <p className="text-gray-400">Here's what's happening with your finances</p>
        </div>
        <div className="flex items-center space-x-4">
          <button className="p-2 rounded-full bg-white/5 hover:bg-white/10 transition-colors">
            <Bell className="w-5 h-5" />
          </button>
          <button className="p-2 rounded-full bg-white/5 hover:bg-white/10 transition-colors">
            <HelpCircle className="w-5 h-5" />
          </button>
        </div>
      </header>

      {/* Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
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
                  {getTrendIcon(card.trend)}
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
      {/* ✅ removed h-[calc(100%-4rem)] to avoid height issues */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mt-6">
        {/* Left Column */}
        <div className="lg:col-span-2 space-y-6">
          <div className="bg-white/5 backdrop-blur-sm rounded-2xl p-6 border border-white/10 min-h-0">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-lg font-semibold text-white">Spending Analytics</h2>
              <div className="relative">
                <select className="appearance-none bg-transparent border-0 text-sm text-indigo-300 hover:text-white cursor-pointer pr-6 focus:outline-none focus:ring-0">
                  <option>This Month</option>
                  <option>Last Month</option>
                  <option>Last 3 Months</option>
                </select>
                <ChevronDown className="w-4 h-4 text-indigo-300 absolute right-0 top-1/2 -translate-y-1/2 pointer-events-none" />
              </div>
            </div>

            <div className="space-y-6">
              {/* Pie */}
              <div className="bg-white/5 rounded-2xl p-6 border border-white/10 min-h-0">
                <div className="flex justify-between items-center mb-6">
                  <h3 className="text-sm font-medium text-white">Spending by Category</h3>
                  <div className="relative">
                    <select className="appearance-none bg-transparent border-0 text-xs text-gray-400 hover:text-white cursor-pointer pr-5 focus:outline-none focus:ring-0">
                      <option>This Month</option>
                      <option>Last Month</option>
                      <option>Last 3 Months</option>
                    </select>
                    <ChevronDown className="w-3 h-3 text-gray-400 absolute right-0 top-1/2 -translate-y-1/2 pointer-events-none" />
                  </div>
                </div>

                <div className="flex flex-col md:flex-row items-center">
                  {/* Pie Chart */}
                  <div className="relative h-48 w-48 min-h-[12rem] min-w-[12rem]">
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
                      </PieChart>
                    </ResponsiveContainer>
                    <div className="absolute inset-0 flex items-center justify-center">
                      <div className="text-center">
                        <p className="text-2xl font-bold text-white">
                          ₹{(transactions_summary.total_spending || 0).toLocaleString('en-IN')}
                        </p>
                        <p className="text-xs text-gray-400">Total Spent</p>
                      </div>
                    </div>
                  </div>

                  {/* Category breakdown */}
                  <div className="w-full md:w-1/2 mt-6 md:mt-0 md:pl-6">
                    <h4 className="text-xs font-medium text-gray-400 mb-4">
                      CATEGORY BREAKDOWN
                    </h4>
                    <div className="space-y-3 max-h-[420px] overflow-y-auto pr-2">
                      {pieData.length > 0 && pieData[0].name !== 'No Data' ? (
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
              </div>

              {/* Bar chart */}
              <div className="bg-white/5 rounded-2xl p-6 border border-white/10 flex flex-col">
                <div className="flex justify-between items-center mb-6">
                  <h3 className="text-sm font-medium text-white">Monthly Spending</h3>
                  <div className="flex items-center space-x-2">
                    <ChevronLeft 
                      className="w-4 h-4 text-gray-400 hover:text-white cursor-pointer" 
                      onClick={() => setSelectedYear(prev => prev - 1)}
                    />
                    <span className="text-xs text-white w-10 text-center">{selectedYear}</span>
                    <ChevronRightIcon 
                      className="w-4 h-4 text-gray-400 hover:text-white cursor-pointer" 
                      onClick={() => setSelectedYear(prev => prev + 1)}
                    />
                  </div>
                </div>

                {/* ✅ explicit height wrapper to avoid width/height -1 */}
                <div className="w-full" style={{ height: 300 }}>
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
                        <linearGradient
                          id="barGradientHighlight"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop offset="0%" stopColor="#2563EB" />
                          <stop offset="100%" stopColor="#1E40AF" />
                        </linearGradient>
                      </defs>
                      <Bar dataKey="amount" radius={[4, 4, 0, 0]} barSize={20}>
                        {/* ✅ use monthlySpendingData for cells */}
                        {monthlySpendingData.map((entry, index) => (
                          <Cell
                            key={`cell-${index}`}
                            fill={
                              index === monthlySpendingData.length - 1
                                ? 'url(#barGradientHighlight)'
                                : 'url(#barGradient)'
                            }
                            className="transition-all duration-300 hover:opacity-90"
                            strokeWidth={0}
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right Column */}
        <div className="space-y-4 flex flex-col h-full">
          {/* Recent Anomalies */}
          <div className="bg-white/5 backdrop-blur-sm rounded-2xl p-5 border border-white/10 h-[48%]">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-lg font-semibold text-white">Recent Anomalies</h2>
              <button className="text-sm font-medium text-indigo-400 hover:text-white transition-colors">
                View All
              </button>
            </div>
            <div className="space-y-3 max-h-[420px] overflow-y-auto pr-2">
              {recentAnomalies.length > 0 ? (
                recentAnomalies.map((anomaly) => (
                  <div
                    key={anomaly.id}
                    className="group p-3 rounded-xl bg-gradient-to-r from-white/3 to-transparent hover:from-white/5 transition-all border border-white/5 hover:border-white/10"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center space-x-3">
                        <div className="p-2 rounded-lg bg-rose-500/10 text-rose-400">
                          <AlertCircle className="w-5 h-5" />
                        </div>
                        <div>
                          <h3 className="text-sm font-medium text-white">
                            {anomaly.title}
                          </h3>
                          <p className="text-xs text-slate-400">{anomaly.category}</p>
                        </div>
                      </div>
                      <div className="text-right">
                        <p className="text-sm font-medium text-white">
                          ₹{Math.abs(anomaly.amount).toLocaleString('en-IN')}
                        </p>
                        <p className="text-xs text-slate-400">
                          {new Date(anomaly.timestamp).toLocaleDateString()}
                        </p>
                      </div>
                    </div>
                  </div>
                ))
              ) : (
                <div className="text-center py-8 text-gray-400">
                  <p>No recent anomalies detected</p>
                </div>
              )}
            </div>
          </div>

          {/* Recent Transactions */}
          <div className="bg-white/5 backdrop-blur-sm rounded-2xl p-5 border border-white/10 h-[48%] mt-4">
            <div className="flex justify-between items-center mb-6">
              <h2 className="text-lg font-semibold text-white">Recent Transactions</h2>
              <button className="text-sm font-medium text-indigo-400 hover:text-white transition-colors">
                View All
              </button>
            </div>
            <div className="space-y-3 max-h-[420px] overflow-y-auto pr-2">
              {recentTransactions.length > 0 ? (
                recentTransactions.map((transaction) => (
                  <div
                    key={transaction.id}
                    className="group p-3 rounded-xl bg-gradient-to-r from-white/3 to-transparent hover:from-white/5 transition-all border border-white/5 hover:border-white/10"
                  >
                    <div className="flex items-center justify-between">
                      <div className="flex items-center space-x-3">
                        <div className="p-2 rounded-lg bg-indigo-500/10 text-indigo-400">
                          <CreditCard className="w-5 h-5" />
                        </div>
                        <div>
                          <h3 className="text-sm font-medium text-white">
                            {transaction.title}
                          </h3>
                          <p className="text-xs text-slate-400">
                            {transaction.category}
                          </p>
                        </div>
                      </div>
                      <div className="text-right">
                        <p className="text-sm font-medium text-white">
                          ₹{Math.abs(transaction.amount).toLocaleString('en-IN')}
                        </p>
                        <p className="text-xs text-slate-400">
                          {new Date(transaction.date).toLocaleDateString()}
                        </p>
                      </div>
                    </div>
                  </div>
                ))
              ) : (
                <div className="text-center py-8 text-gray-400">
                  <p>No recent transactions</p>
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