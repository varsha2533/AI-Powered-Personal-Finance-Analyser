// src/components/layout/MainLayout.jsx
import React, { useState } from 'react';
import { NavLink, Outlet, useNavigate, useLocation } from 'react-router-dom';
import { 
  LayoutDashboard, 
  Settings, 
  LogOut, 
  Menu, 
  X, 
  IndianRupee, 
  MessageCircle 
} from 'lucide-react';

const MainLayout = ({ onLogout }) => {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const navigate = useNavigate();
  const location = useLocation();
  
  const navItems = [
    { name: 'Dashboard', path: '/app/dashboard', icon: LayoutDashboard, short: '≡' },
    { name: 'Transactions', path: '/app/transactions', icon: IndianRupee, short: '₹' },
    { name: 'Feedback', path: '/app/feedback', icon: MessageCircle, short: '?' },
  ];
  
  const handleLogout = () => {
    localStorage.removeItem('access_token');
    localStorage.removeItem('user_mini');
    localStorage.removeItem('username');
    if (onLogout) {
      onLogout();
    }
    navigate('/', { replace: true });
  };

  const storedName = localStorage.getItem('username') || 'User';
  const userInitial = storedName.charAt(0).toUpperCase();

  return (
    <div className="flex h-screen bg-gradient-to-br from-[#0b1026] via-[#1e1b4b] to-[#3b0764]">
      {/* Desktop Sidebar */}
      <div className="hidden md:flex flex-col w-64 bg-gradient-to-b from-[#0a0f23] via-[#0a0f23] to-[#0f172a] border-r border-white/5">
        <div className="flex flex-col h-full">
          {/* Top: App info */}
          <div className="px-6 pt-6 pb-5">
            <div className="text-xl font-bold text-white">Finance Analyzer</div>
            <p className="mt-1 text-sm text-slate-400">AI-powered spending insights</p>
          </div>

          {/* Navigation */}
          <nav className="flex-1 px-3 py-4 space-y-1">
            {navItems.map((item) => (
              <NavLink
                key={item.name}
                to={item.path}
                className={({ isActive }) =>
                  `flex items-center px-4 py-3 rounded-xl text-sm font-medium transition-colors ${
                    isActive 
                      ? 'bg-gradient-to-r from-indigo-500/20 to-purple-500/20 text-white shadow-lg shadow-indigo-500/10' 
                      : 'text-slate-400 hover:bg-white/5 hover:text-white'
                  }`
                }
              >
                <span className="w-8 h-8 rounded-lg bg-white/5 flex items-center justify-center text-sm font-medium mr-3">
                  {item.short}
                </span>
                {item.name}
              </NavLink>
            ))}
          </nav>

          {/* Bottom: User actions */}
          <div className="px-3 pb-6 space-y-2">
            <button
              onClick={handleLogout}
              className="w-full flex items-center px-4 py-3 rounded-xl text-slate-400 hover:bg-white/5 hover:text-red-400 transition-colors text-sm text-left"
            >
              <LogOut className="w-5 h-5 mr-3" />
              Logout
            </button>
          </div>
        </div>
      </div>

      {/* Mobile sidebar */}
      {sidebarOpen && (
        <div className="fixed inset-0 z-40 md:hidden">
          <div 
            className="fixed inset-0 bg-black/50 backdrop-blur-sm"
            onClick={() => setSidebarOpen(false)}
          />
          <div className="fixed inset-y-0 left-0 w-72 bg-gradient-to-b from-[#0a0f23] via-[#0a0f23] to-[#0f172a] shadow-xl">
            <div className="flex items-center justify-between p-6 border-b border-white/5">
              <div>
                <div className="text-xl font-bold text-white">Finance Analyzer</div>
                <p className="mt-1 text-sm text-slate-400">AI-powered spending insights</p>
              </div>
              <button
                onClick={() => setSidebarOpen(false)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-white/10 hover:text-white"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            <nav className="p-3 space-y-1">
              {navItems.map((item) => (
                <NavLink
                  key={item.name}
                  to={item.path}
                  className={({ isActive }) =>
                    `flex items-center px-4 py-3 rounded-xl text-sm font-medium transition-colors ${
                      isActive 
                        ? 'bg-gradient-to-r from-indigo-500/20 to-purple-500/20 text-white' 
                        : 'text-slate-400 hover:bg-white/5 hover:text-white'
                    }`
                  }
                  onClick={() => setSidebarOpen(false)}
                >
                  <span className="w-8 h-8 rounded-lg bg-white/5 flex items-center justify-center text-sm font-medium mr-3">
                    {item.short}
                  </span>
                  {item.name}
                </NavLink>
              ))}
            </nav>
            <div className="absolute bottom-0 left-0 right-0 p-4 space-y-2 bg-gradient-to-t from-[#0a0f23] to-transparent">
              <button
                onClick={() => {
                  handleLogout();
                  setSidebarOpen(false);
                }}
                className="w-full flex items-center px-4 py-3 rounded-xl text-slate-400 hover:bg-white/5 hover:text-red-400 transition-colors text-sm text-left"
              >
                <LogOut className="w-5 h-5 mr-3" />
                Logout
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Main content */}
      <div className="flex-1 flex flex-col overflow-hidden bg-gradient-to-br from-[#0b1026] via-[#1e1b4b] to-[#3b0764]">
        {/* Mobile menu button */}
        <div className="md:hidden p-4">
          <button
            onClick={() => setSidebarOpen(true)}
            className="text-slate-400 hover:text-white"
          >
            <Menu className="h-6 w-6" />
          </button>
        </div>

        {/* Page content */}
        <main className="flex-1 overflow-y-auto p-4 md:p-6">
          <div className="max-w-7xl mx-auto">
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
};

export default MainLayout;