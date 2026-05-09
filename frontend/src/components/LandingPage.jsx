import React, { useEffect, useMemo, useRef, useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import apiClient from '../api/apiClient';

const gradients = {
  lightBlend: 'bg-[linear-gradient(135deg,_#f5f3ff_0%,_#ede9fe_20%,_#ddd6fe_45%,_#c4b5fd_70%,_#a78bfa_100%)]',
  dark: 'from-[#0b1026] via-[#1e1b4b] to-[#3b0764]'
};

const heroStagger = {};

const glowShadow = 'shadow-[0_0_40px_rgba(216,180,254,0.35)]';

function useDarkMode() {
  const [isDark, setIsDark] = useState(() => {
    if (typeof window === 'undefined') return false;
    try {
      const saved = localStorage.getItem('theme');
      if (saved) return saved === 'dark';
      return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    } catch (_) {
      return false;
    }
  });

  const toggle = () => {
    setIsDark((v) => {
      const next = !v;
      try { localStorage.setItem('theme', next ? 'dark' : 'light'); } catch (_) {}
      return next;
    });
  };

  return { isDark, toggle };
}

function GradientBackground({ isDark }) {
  return (
    <div className={`pointer-events-none fixed inset-0 -z-10 overflow-hidden`}>
      <div className={`absolute inset-0 ${isDark ? `bg-gradient-to-br ${gradients.dark}` : gradients.lightBlend} opacity-100`} />
      {isDark ? (
        <div
          aria-hidden
          className={`absolute -inset-[20%] bg-[radial-gradient(circle_at_30%_20%,rgba(216,180,254,0.22),transparent_45%),radial-gradient(circle_at_70%_60%,rgba(167,139,250,0.18),transparent_40%)]`}
        />
      ) : (
        <div
          aria-hidden
          className={`absolute -inset-[18%] bg-[radial-gradient(circle_at_35%_25%,rgba(255,255,255,0.28),transparent_50%),radial-gradient(circle_at_70%_60%,rgba(216,180,254,0.38),transparent_42%),radial-gradient(circle_at_15%_80%,rgba(167,139,250,0.28),transparent_48%)] blur-[2px]`}
        />
      )}
      <ParticleField isDark={isDark} />
    </div>
  );
}

function ParticleField({ isDark }) {
  const count = 14;
  const dots = useMemo(() =>
    Array.from({ length: count }).map((_, i) => ({
      id: i,
      x: Math.random() * 100,
      y: Math.random() * 100,
      size: Math.random() * 6 + 3,
      delay: Math.random() * 6,
      duration: 8 + Math.random() * 8,
      opacity: isDark ? 0.15 + Math.random() * 0.2 : 0.25 + Math.random() * 0.25,
    })),
  [isDark]);
  return (
    <div className="absolute inset-0 -z-10">
      {dots.map((d) => (
        <motion.span
          key={d.id}
          className="absolute rounded-full"
          style={{
            left: `${d.x}%`,
            top: `${d.y}%`,
            width: d.size,
            height: d.size,
            background: 'radial-gradient(circle, rgba(255,255,255,0.9) 0%, rgba(216,180,254,0.6) 55%, rgba(216,180,254,0) 70%)'
          }}
          initial={{ opacity: 0, y: 0 }}
          animate={{ opacity: d.opacity, y: [0, -12, 0, 12, 0] }}
          transition={{ delay: d.delay, duration: d.duration, repeat: Infinity, ease: 'easeInOut' }}
        />
      ))}
    </div>
  );
}

function Navbar({ onLoginClick, onRegisterClick, isDark, onToggleTheme }) {
  const [elevated, setElevated] = useState(false);
  React.useEffect(() => {
    const onScroll = () => setElevated(window.scrollY > 8);
    window.addEventListener('scroll', onScroll);
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  return (
    <div className={`fixed top-0 left-0 right-0 z-20 transition-colors ${elevated ? (isDark ? 'bg-[#0b1026]/70' : 'bg-white/20') : 'bg-transparent'} backdrop-blur-md`}> 
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className={`h-9 w-9 rounded-xl bg-gradient-to-br from-[#f9a8d4] to-[#d8b4fe] ${glowShadow}`} />
          <span className={`text-lg font-semibold ${isDark ? 'text-white' : 'text-[#3b0764]'} drop-shadow-sm`}>Finance Analyzer</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            aria-label="Toggle theme"
            onClick={onToggleTheme}
            className={`ml-2 inline-flex h-9 w-9 items-center justify-center rounded-lg border ${isDark ? 'border-white/20 text-white/80 hover:text-white' : 'border-[#3b0764]/20 text-[#3b0764]/80 hover:text-[#3b0764]'} bg-white/10`}
          >
            {isDark ? '🌙' : '🌤️'}
          </button>
        </div>
      </div>
    </div>
  );
}

function GradientButton({ children, className = '', ...rest }) {
  return (
    <button
      {...rest}
      className={`w-full rounded-lg bg-gradient-to-r from-[#f9a8d4] to-[#d8b4fe] px-4 py-2.5 font-semibold text-[#3b0764] hover:opacity-95 active:opacity-90 transition ${glowShadow} ${className}`}
    >
      {children}
    </button>
  );
}

function Input({ label, type = 'text', value, onChange, placeholder, autoComplete }) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-sm text-white/90">{label}</span>
      <input
        type={type}
        value={value}
        onChange={onChange}
        placeholder={placeholder}
        autoComplete={autoComplete}
        className="w-full rounded-lg border border-white/20 bg-white/10 px-3 py-2 text-white placeholder-white/60 outline-none transition focus:border-white/40 focus:bg-white/15"
      />
    </label>
  );
}

function AuthCard({ isDark, initialTab = 'login' }) {
  const [tab, setTab] = useState(initialTab);
  const [form, setForm] = useState({ username: '', email: '', password: '', confirm: '' });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const onChange = (k) => (e) => setForm((f) => ({ ...f, [k]: e.target.value }));

  const handleLogin = async (e) => {
    e.preventDefault();
    setLoading(true); setError('');
    try {
      const payload = { username: form.username || form.email, password: form.password };
      const res = await apiClient.post('/auth/login', payload);
      const token = res?.data?.access_token;
      if (token) {
        try { localStorage.setItem('access_token', token); } catch (_) {}
        window.location.href = '/';
      }
    } catch (err) {
      setError(err?.response?.data?.detail || 'Login failed');
    } finally { setLoading(false); }
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    setLoading(true); setError('');
    if (form.password !== form.confirm) {
      setError('Passwords do not match');
      setLoading(false);
      return;
    }
    try {
      const payload = { username: form.username, email: form.email, password: form.password };
      await apiClient.post('/auth/register', payload);
      // auto-login UX
      const loginRes = await apiClient.post('/auth/login', { username: form.username, password: form.password });
      const token = loginRes?.data?.access_token;
      if (token) {
        try { localStorage.setItem('access_token', token); } catch (_) {}
        window.location.href = '/';
      }
    } catch (err) {
      setError(err?.response?.data?.detail || 'Registration failed');
    } finally { setLoading(false); }
  };

  const TabButton = ({ id, children }) => (
    <button
      onClick={() => setTab(id)}
      className={`flex-1 rounded-md px-3 py-2 text-sm font-medium transition ${
        tab === id
          ? 'bg-white/15 text-white shadow-sm'
          : 'text-white/80 hover:text-white hover:bg-white/10'
      }`}
    >
      {children}
    </button>
  );

  return (
    <div className={`w-full max-w-md rounded-2xl border ${isDark ? 'border-white/15' : 'border-white/30'} ${isDark ? 'bg-white/10' : 'bg-white/20'} p-6 backdrop-blur-lg ${isDark ? glowShadow : 'shadow-[0_0_65px_rgba(216,180,254,0.45)]'} ${isDark ? '' : 'ring-1 ring-white/40'}`}>
      <div className="mb-5 flex gap-2 rounded-lg bg-white/10 p-1">
        <TabButton id="login">Login</TabButton>
        <TabButton id="register">Register</TabButton>
      </div>

      <AnimatePresence mode="wait" initial={false}>
        {tab === 'login' ? (
          <motion.form
            key="login"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.25 }}
            onSubmit={handleLogin}
            className="space-y-4"
          >
            <Input label="Username or Email" value={form.username} onChange={onChange('username')} placeholder="Username or Email" autoComplete="username" />
            <Input label="Password" type="password" value={form.password} onChange={onChange('password')} placeholder="Password" autoComplete="current-password" />
            {error ? <p className="text-sm text-rose-200">{error}</p> : null}
            <GradientButton disabled={loading}>{loading ? 'Signing in…' : 'Login'}</GradientButton>
            <p className="text-center text-xs text-white/80">
              Don’t have an account?{' '}
              <button type="button" onClick={() => setTab('register')} className="underline decoration-white/50 underline-offset-4 hover:decoration-white">
                Register
              </button>
            </p>
            <p className="pt-1 text-center text-[11px] text-white/70">Securely powered by AI for smarter financial decisions.</p>
          </motion.form>
        ) : (
          <motion.form
            key="register"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.25 }}
            onSubmit={handleRegister}
            className="space-y-4"
          >
            <Input label="Username" value={form.username} onChange={onChange('username')} placeholder="Username" autoComplete="username" />
            <Input label="Email" type="email" value={form.email} onChange={onChange('email')} placeholder="Email" autoComplete="email" />
            <Input label="Password" type="password" value={form.password} onChange={onChange('password')} placeholder="Password" autoComplete="new-password" />
            <Input label="Confirm Password" type="password" value={form.confirm} onChange={onChange('confirm')} placeholder="Confirm Password" autoComplete="new-password" />
            {error ? <p className="text-sm text-rose-200">{error}</p> : null}
            <GradientButton disabled={loading}>{loading ? 'Creating…' : 'Create Account'}</GradientButton>
            <p className="text-center text-xs text-white/80">
              Already have an account?{' '}
              <button type="button" onClick={() => setTab('login')} className="underline decoration-white/50 underline-offset-4 hover:decoration-white">
                Login
              </button>
            </p>
            <p className="pt-1 text-center text-[11px] text-white/70">Securely powered by AI for smarter financial decisions.</p>
          </motion.form>
        )}
      </AnimatePresence>
    </div>
  );
}

function Hero({ isDark, onGetStarted }) {
  const cycleLines = useMemo(() => ([
    'Want to make smarter financial decisions?',
    'Detect unusual spending with Explainable AI.',
    'Understand your financial behavior effortlessly.'
  ]), []);
  const [idx, setIdx] = useState(0);
  const [phase, setPhase] = useState('cycling'); // 'cycling' | 'all'

  useEffect(() => {
    if (phase !== 'cycling') return;
    const id = setInterval(() => {
      setIdx((v) => {
        const next = (v + 1) % cycleLines.length;
        if (next === 0) {
          // after one full loop, show all
          clearInterval(id);
          setTimeout(() => setPhase('all'), 400);
        }
        return next;
      });
    }, 2000);
    return () => clearInterval(id);
  }, [phase, cycleLines.length]);

  return (
    <div className="max-w-3xl">
      <motion.h1
        className={`text-4xl sm:text-5xl lg:text-6xl font-extrabold leading-tight tracking-tight ${isDark ? 'text-white' : 'text-white'} ${isDark ? 'drop-shadow-[0_2px_32px_rgba(216,180,254,0.55)]' : 'drop-shadow-[0_6px_40px_rgba(216,180,254,0.75)]'}`}
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, ease: 'easeOut' }}
      >
        AI-Powered Personal Finance Analyzer
      </motion.h1>

      <div className="mt-6 min-h-[90px]">
        <AnimatePresence mode="wait">
          {phase === 'cycling' ? (
            <motion.p
              key={`line-${idx}`}
              className={`text-base sm:text-lg lg:text-xl ${isDark ? 'text-white/90' : 'text-white/95'}`}
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.4 }}
            >
              {cycleLines[idx]}
            </motion.p>
          ) : (
            <motion.div
              key="all-lines"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.6 }}
              className="space-y-2"
            >
              {cycleLines.map((t, i) => (
                <p key={i} className={`text-base sm:text-lg lg:text-xl ${isDark ? 'text-white/90' : 'text-white/95'}`}>{t}</p>
              ))}
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <motion.button
        onClick={onGetStarted}
        className={`mt-6 inline-flex items-center gap-2 rounded-full border border-white/30 bg-white/10 px-6 py-3 text-sm font-semibold text-white/90 transition hover:bg-white/15 ${glowShadow}`}
        whileHover={{ scale: 1.02 }}
        whileTap={{ scale: 0.98 }}
      >
        Get Started — It’s Free <span aria-hidden>→</span>
      </motion.button>
    </div>
  );
}

export default function LandingPage() {
  const { isDark, toggle } = useDarkMode();
  const authRef = useRef(null);

  const scrollToAuth = (tab) => {
    if (!authRef.current) return;
    authRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' });
    // small delay to allow scroll, then set tab via custom event
    setTimeout(() => {
      window.dispatchEvent(new CustomEvent('lp:setTab', { detail: tab }));
    }, 350);
  };

  const [authTab, setAuthTab] = useState('login');
  React.useEffect(() => {
    const handler = (e) => setAuthTab(e?.detail === 'register' ? 'register' : 'login');
    window.addEventListener('lp:setTab', handler);
    return () => window.removeEventListener('lp:setTab', handler);
  }, []);

  return (
    <div className={`${isDark ? 'dark' : ''} min-h-screen`}>
      <GradientBackground isDark={isDark} />
      <Navbar
        onLoginClick={() => { setAuthTab('login'); scrollToAuth('login'); }}
        onRegisterClick={() => { setAuthTab('register'); scrollToAuth('register'); }}
        isDark={isDark}
        onToggleTheme={toggle}
      />

      <main className="relative mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <section className="flex min-h-screen flex-col justify-center pt-20">
          <div className="grid items-center gap-12 lg:grid-cols-2">
            <Hero isDark={isDark} onGetStarted={() => { window.location.href = '/register'; }} />

            <div
              className="flex items-center justify-center"
            >
              <div ref={authRef} className="w-full">
                <AuthCard isDark={isDark} initialTab={authTab} />
              </div>
            </div>
          </div>

          <div className="mt-16" />
        </section>
      </main>

      {/* Mobile layout: stack hero and card automatically via grid; Desktop handled by grid columns */}
    </div>
  );
}
