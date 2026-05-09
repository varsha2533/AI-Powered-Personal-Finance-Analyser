import React, { useMemo, useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { useNavigate } from 'react-router-dom';
import apiClient from '../api/apiClient';

const gradients = {
  lightBlend: 'bg-[linear-gradient(135deg,_#f5f3ff_0%,_#ede9fe_20%,_#ddd6fe_45%,_#c4b5fd_70%,_#a78bfa_100%)]',
  dark: 'from-[#0b1026] via-[#1e1b4b] to-[#3b0764]'
};

function useSystemDark() {
  const [isDark, setIsDark] = useState(() => {
    if (typeof window === 'undefined') return false;
    try {
      return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    } catch (_) {
      return false;
    }
  });
  useEffect(() => {
    try {
      const mq = window.matchMedia('(prefers-color-scheme: dark)');
      const handler = () => setIsDark(mq.matches);
      mq.addEventListener('change', handler);
      return () => mq.removeEventListener('change', handler);
    } catch (_) {}
  }, []);
  return isDark;
}

function ParticleField({ isDark }) {
  const dots = useMemo(
    () =>
      Array.from({ length: 14 }).map((_, i) => ({
        id: i,
        x: Math.random() * 100,
        y: Math.random() * 100,
        size: Math.random() * 6 + 3,
        delay: Math.random() * 6,
        duration: 8 + Math.random() * 8,
        opacity: isDark ? 0.15 + Math.random() * 0.2 : 0.25 + Math.random() * 0.25,
      })),
    [isDark]
  );
  return (
    <div className="pointer-events-none absolute inset-0 -z-10 font-inter">
      {dots.map((d) => (
        <motion.span
          key={d.id}
          className="absolute rounded-full"
          style={{
            left: `${d.x}%`,
            top: `${d.y}%`,
            width: d.size,
            height: d.size,
            background:
              'radial-gradient(circle, rgba(255,255,255,0.9) 0%, rgba(216,180,254,0.6) 55%, rgba(216,180,254,0) 70%)',
          }}
          initial={{ opacity: 0, y: 0 }}
          animate={{ opacity: d.opacity, y: [0, -12, 0, 12, 0] }}
          transition={{ delay: d.delay, duration: d.duration, repeat: Infinity, ease: 'easeInOut' }}
        />
      ))}
    </div>
  );
}

function GradientBackground({ isDark }) {
  return (
    <div className="fixed inset-0 -z-20 overflow-hidden font-inter">
      <div
        className={`absolute inset-0 ${
          isDark ? `bg-gradient-to-br ${gradients.dark}` : gradients.lightBlend
        } opacity-100`}
      />
      <div
        aria-hidden
        className={`absolute -inset-[18%] ${
          isDark
            ? 'bg-[radial-gradient(circle_at_30%_20%,rgba(216,180,254,0.22),transparent_45%),radial-gradient(circle_at_70%_60%,rgba(167,139,250,0.18),transparent_40%)]'
            : 'bg-[radial-gradient(circle_at_35%_25%,rgba(255,255,255,0.28),transparent_50%),radial-gradient(circle_at_70%_60%,rgba(216,180,254,0.38),transparent_42%),radial-gradient(circle_at_15%_80%,rgba(167,139,250,0.28),transparent_48%)] blur-[2px]'
        }`}
      />
      <ParticleField isDark={isDark} />
    </div>
  );
}

const slideVariants = {
  initial: { opacity: 0, y: 20 },
  animate: { opacity: 1, y: 0, transition: { duration: 0.5, ease: 'easeOut' } },
  exit: { opacity: 0, y: -20, transition: { duration: 0.35, ease: 'easeIn' } },
};

function AuthCard({ onLoginSuccess }) {
  const [isLoginView, setIsLoginView] = useState(true);
  const [loginSuccessMessage, setLoginSuccessMessage] = useState('');

  useEffect(() => {
    if (!loginSuccessMessage) return;
    const t = setTimeout(() => setLoginSuccessMessage(''), 3000);
    return () => clearTimeout(t);
  }, [loginSuccessMessage]);

  const Input = ({ label, className = '', ...props }) => (
    <label className="block font-inter">
      <span className="mb-1.5 block text-sm text-white/90">{label}</span>
      <input
        autoComplete="off"
        spellCheck={false}
        {...props}
        className={`w-full rounded-xl border border-white/20 bg-white/10 px-4 py-3 text-base font-inter text-gray-800 dark:text-gray-200 placeholder-white/60 outline-none transition focus:border-white/40 focus:bg-white/15 ${className}`}
      />
    </label>
  );

  const GradientButton = ({ children, className = '', ...rest }) => (
    <button
      {...rest}
      className={`w-full rounded-2xl bg-gradient-to-r from-pink-400 to-violet-500 px-6 py-3 text-lg font-semibold text-white hover:opacity-90 transition-all duration-300 shadow-[0_0_40px_rgba(216,180,254,0.35)] font-inter ${className}`}
    >
      {children}
    </button>
  );

  const TabButton = ({ active, onClick, children }) => (
    <button
      onClick={onClick}
      className={`flex-1 rounded-md px-3 py-2 text-sm font-medium transition font-inter ${
        active ? 'bg-white/15 text-white shadow-sm' : 'text-white/80 hover:text-white hover:bg-white/10'
      }`}
    >
      {children}
    </button>
  );

  const IconEye = (props) => (
    <svg
      {...props}
      xmlns="http://www.w3.org/2000/svg"
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8Z"></path>
      <circle cx="12" cy="12" r="3"></circle>
    </svg>
  );
  const IconEyeOff = (props) => (
    <svg
      {...props}
      xmlns="http://www.w3.org/2000/svg"
      width="18"
      height="18"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"></path>
      <path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 11 7 11 7a18.78 18.78 0 0 1-5.17 5.94M6.61 6.61A18.76 18.76 0 0 0 1 12s4 7 11 7a10.5 10.5 0 0 0 4.39-.94"></path>
      <line x1="2" y1="2" x2="22" y2="22"></line>
    </svg>
  );

  const LoginForm = () => {
    const [username, setUsername] = useState('');
    const [password, setPassword] = useState('');
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState('');
    const [showPassword, setShowPassword] = useState(false);

    const navigate = useNavigate();

    const handleLogin = async (e) => {
      e.preventDefault();
      setError('');
      setLoading(true);
      try {
        const payload = { username: username, password };
        const response = await fetch(
          `${process.env.REACT_APP_API_URL || 'http://localhost:8000'}/auth/login`,
          {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
            },
            credentials: 'include', // ✅ allow backend to set HTTP-only session cookie
            body: JSON.stringify(payload),
          }
        );

        const data = await response.json();

        if (!response.ok) {
          throw new Error(data.detail || 'Login failed');
        }

        if (data.access_token) {
          // Store token and user data
          localStorage.setItem('access_token', data.access_token);
          if (data.user) {
            localStorage.setItem('user_mini', JSON.stringify(data.user));
          }
          // Navigate to dashboard with replace to prevent back navigation to login
          navigate('/app/dashboard', { replace: true });
        }
      } catch (err) {
        console.error('Login error:', err);
        const msg = err?.message || 'Login failed';
        setError(msg.toLowerCase().includes('credentials') ? 'Invalid username or password' : msg);
      } finally {
        setLoading(false);
      }
    };

    return (
      <form onSubmit={handleLogin} className={`${isLoginView ? 'block' : 'hidden'} space-y-5`}>
        {/** success message container with stable height to avoid layout shift */}
        <div className="min-h-[32px]">
          {loginSuccessMessage ? (
            <div className="text-sm text-green-600 bg-green-50 p-2 rounded-md">
              {loginSuccessMessage}
            </div>
          ) : null}
        </div>
        <Input
          label="Username or Email"
          placeholder="Username or Email"
          value={username}
          onChange={(e) => setUsername(e.target.value)}
        />
        <label className="block font-inter">
          <span className="mb-1.5 block text-sm text-white/90">Password</span>
          <div className="relative">
            <input
              autoComplete="off"
              spellCheck={false}
              type={showPassword ? 'text' : 'password'}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="Password"
              className="w-full rounded-xl border border-white/20 bg-white/10 px-4 py-3 pr-10 text-base font-inter text-gray-800 dark:text-gray-200 placeholder-white/60 outline-none transition focus:border-white/40 focus:bg-white/15"
            />
            <button
              type="button"
              aria-label="Toggle password visibility"
              onClick={() => setShowPassword((v) => !v)}
              className="absolute right-3 top-1/2 -translate-y-1/2 text-white/70 hover:text-white/90"
            >
              {showPassword ? <IconEyeOff /> : <IconEye />}
            </button>
          </div>
        </label>
        {error ? <p className="text-sm text-rose-200">{error}</p> : null}
        <GradientButton disabled={loading}>
          {loading ? (
            <div className="flex items-center justify-center space-x-2">
              <svg
                className="animate-spin h-4 w-4 text-white"
                xmlns="http://www.w3.org/2000/svg"
                fill="none"
                viewBox="0 0 24 24"
              >
                <circle
                  className="opacity-25"
                  cx="12"
                  cy="12"
                  r="10"
                  stroke="currentColor"
                  strokeWidth="4"
                ></circle>
                <path
                  className="opacity-75"
                  fill="currentColor"
                  d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                ></path>
              </svg>
              <span>Signing in...</span>
            </div>
          ) : (
            'Login'
          )}
        </GradientButton>
        <p className="text-center text-xs text-white/80 font-inter">
          Don’t have an account?{' '}
          <button
            type="button"
            onClick={() => setIsLoginView(false)}
            className="underline decoration-white/50 underline-offset-4 hover:decoration-white"
          >
            Register
          </button>
        </p>
        <p className="pt-1 text-center text-[11px] text-white/70 font-inter">Your data is secure.</p>
      </form>
    );
  };

  const RegisterForm = () => {
    const [username, setUsername] = useState('');
    const [email, setEmail] = useState('');
    const [password, setPassword] = useState('');
    const [confirm, setConfirm] = useState('');
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState('');
    const [usernameError, setUsernameError] = useState('');
    const [emailError, setEmailError] = useState('');
    const [passwordError, setPasswordError] = useState('');
    const [confirmError, setConfirmError] = useState('');
    const [success, setSuccess] = useState('');
    const [showPassword, setShowPassword] = useState(false);
    const [showConfirm, setShowConfirm] = useState(false);

    useEffect(() => {
      if (!success) return;
      const t = setTimeout(() => setSuccess(''), 4500);
      return () => clearTimeout(t);
    }, [success]);

    const handleRegister = async (e) => {
      e.preventDefault();
      setError('');
      setUsernameError('');
      setEmailError('');
      setPasswordError('');
      setConfirmError('');
      setLoading(true);
      if (password !== confirm) {
        setConfirmError('Passwords do not match');
        setLoading(false);
        return;
      }
      try {
        const payload = { username, email, password };
        await apiClient.post('/auth/register', payload);
        setSuccess('Account created successfully.');
        setIsLoginView(true);
        setLoginSuccessMessage('Account created successfully.');
      } catch (err) {
        const detail = err?.response?.data?.detail;
        const msg =
          typeof detail === 'string'
            ? detail
            : Array.isArray(detail)
            ? detail.map((d) => d?.msg).join(', ')
            : detail?.msg || 'Registration failed';
        const lm = String(msg || '').toLowerCase();
        if (lm.includes('username') && (lm.includes('exists') || lm.includes('already'))) {
          setUsernameError('Username already exists, please choose another.');
        }
        if (
          lm.includes('email') &&
          (lm.includes('exists') || lm.includes('already') || lm.includes('registered'))
        ) {
          setEmailError('Email already registered.');
        }
        if (!usernameError && !emailError) {
          setError(msg || 'Registration failed');
        }
      } finally {
        setLoading(false);
      }
    };

    return (
      <form onSubmit={handleRegister} className={`${!isLoginView ? 'block' : 'hidden'} space-y-5`}>
        <div>
          <Input
            label="Username"
            placeholder="Username"
            value={username}
            onChange={(e) => {
              setUsername(e.target.value);
              setUsernameError('');
            }}
          />
          {usernameError ? <p className="text-red-500 text-sm mt-1">{usernameError}</p> : null}
        </div>
        <div>
          <Input
            label="Email"
            placeholder="Email"
            type="email"
            value={email}
            onChange={(e) => {
              setEmail(e.target.value);
              setEmailError('');
            }}
          />
          {emailError ? <p className="text-red-500 text-sm mt-1">{emailError}</p> : null}
        </div>
        <div>
          <label className="block font-inter">
            <span className="mb-1.5 block text-sm text-white/90">Password</span>
            <div className="relative">
              <input
                autoComplete="off"
                spellCheck={false}
                type={showPassword ? 'text' : 'password'}
                value={password}
                onChange={(e) => {
                  setPassword(e.target.value);
                  setPasswordError('');
                }}
                placeholder="Password"
                className="w-full rounded-xl border border-white/20 bg-white/10 px-4 py-3 pr-10 text-base font-inter text-gray-800 dark:text-gray-200 placeholder-white/60 outline-none transition focus:border-white/40 focus:bg-white/15"
              />
              <button
                type="button"
                aria-label="Toggle password visibility"
                onClick={() => setShowPassword((v) => !v)}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-white/70 hover:text-white/90"
              >
                {showPassword ? <IconEyeOff /> : <IconEye />}
              </button>
            </div>
          </label>
          {passwordError ? <p className="text-red-500 text-sm mt-1">{passwordError}</p> : null}
        </div>
        <div>
          <label className="block font-inter">
            <span className="mb-1.5 block text-sm text-white/90">Confirm Password</span>
            <div className="relative">
              <input
                autoComplete="off"
                spellCheck={false}
                type={showConfirm ? 'text' : 'password'}
                value={confirm}
                onChange={(e) => {
                  setConfirm(e.target.value);
                  setConfirmError('');
                }}
                placeholder="Confirm Password"
                className="w-full rounded-xl border border-white/20 bg-white/10 px-4 py-3 pr-10 text-base font-inter text-gray-800 dark:text-gray-200 placeholder-white/60 outline-none transition focus:border-white/40 focus:bg-white/15"
              />
              <button
                type="button"
                aria-label="Toggle confirm password visibility"
                onClick={() => setShowConfirm((v) => !v)}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-white/70 hover:text-white/90"
              >
                {showConfirm ? <IconEyeOff /> : <IconEye />}
              </button>
            </div>
          </label>
          {confirmError ? <p className="text-red-500 text-sm mt-1">{confirmError}</p> : null}
        </div>
        {error ? <p className="text-sm text-rose-200">{error}</p> : null}
        <GradientButton disabled={loading}>{loading ? 'Creating…' : 'Create Account'}</GradientButton>
        {success ? (
          <div className="rounded-lg border border-emerald-300/60 bg-emerald-200/20 px-3 py-2 text-sm text-emerald-100">
            {success}
          </div>
        ) : null}
        <p className="text-center text-xs text-white/80 font-inter">
          Already have an account?{' '}
          <button
            type="button"
            onClick={() => setIsLoginView(true)}
            className="underline decoration-white/50 underline-offset-4 hover:decoration-white"
          >
            Login
          </button>
        </p>
        <p className="pt-1 text-center text-[11px] text-white/70 font-inter">Your data is secure.</p>
      </form>
    );
  };

  return (
    <div className="w-full max-w-md rounded-2xl border border-white/30 bg-white/20 p-8 md:p-10 backdrop-blur-lg shadow-[0_0_65px_rgba(216,180,254,0.45)] ring-1 ring-white/40 font-inter">
      <div className="mb-5 flex gap-2 rounded-lg bg-white/10 p-1">
        <TabButton active={isLoginView} onClick={() => setIsLoginView(true)}>
          Login
        </TabButton>
        <TabButton active={!isLoginView} onClick={() => setIsLoginView(false)}>
          Register
        </TabButton>
      </div>
      <div className="space-y-5">
        <LoginForm />
        <RegisterForm />
      </div>
    </div>
  );
}

function StepHero({ onNext }) {
  return (
    <motion.div variants={slideVariants} initial="initial" animate="animate" exit="exit" className="space-y-5">
      <motion.h1
        initial={{ filter: 'brightness(0.9)' }}
        animate={{ filter: ['brightness(0.9)', 'brightness(1.15)', 'brightness(1)'] }}
        transition={{ duration: 1.4 }}
        className="text-4xl sm:text-5xl lg:text-6xl font-extrabold leading-tight tracking-tight text-white drop-shadow-[0_6px_40px_rgba(216,180,254,0.75)]"
      >
        AI-Powered Personal Finance Analyzer
      </motion.h1>
      <p className="text-white/90 text-lg">Manage your personal finances effectively.</p>
      <motion.button
        whileHover={{ scale: 1.02 }}
        whileTap={{ scale: 0.98 }}
        onClick={onNext}
        className="inline-flex items-center gap-2 rounded-full border border-white/30 bg-white/10 px-6 py-3 text-sm font-semibold text-white/90 transition hover:bg-white/15 shadow-[0_0_40px_rgba(216,180,254,0.35)]"
      >
        Get to Know →
      </motion.button>
    </motion.div>
  );
}

function StepQA1({ onNext }) {
  return (
    <motion.div variants={slideVariants} initial="initial" animate="animate" exit="exit" className="space-y-4">
      <p className="text-xl sm:text-2xl text-white/95">Do you often wonder where your money goes?</p>
      <p className="text-white/90">We help you detect spending patterns and unusual activity in real-time.</p>
      <motion.button
        whileHover={{ scale: 1.02 }}
        whileTap={{ scale: 0.98 }}
        onClick={onNext}
        className="mt-2 inline-flex items-center gap-2 rounded-full border border-white/30 bg-white/10 px-6 py-3 text-sm font-semibold text-white/90 transition hover:bg-white/15 shadow-[0_0_30px_rgba(216,180,254,0.3)]"
      >
        Next →
      </motion.button>
    </motion.div>
  );
}

function StepQA2({ onNext }) {
  return (
    <motion.div variants={slideVariants} initial="initial" animate="animate" exit="exit" className="space-y-4">
      <p className="text-xl sm:text-2xl text-white/95">Want smarter, AI-driven financial insights?</p>
      <p className="text-white/90">
        Understand your behavior through Explainable AI that tells you why something’s unusual.
      </p>
      <motion.button
        whileHover={{ scale: 1.02 }}
        whileTap={{ scale: 0.98 }}
        onClick={onNext}
        className="mt-2 inline-flex items-center gap-2 rounded-full border border-white/30 bg-white/10 px-6 py-3 text-sm font-semibold text-white/90 transition hover:bg-white/15 shadow-[0_0_30px_rgba(216,180,254,0.3)]"
      >
        Get Started — It’s Free →
      </motion.button>
    </motion.div>
  );
}

export default function LandingFlow({ onLoginSuccess }) {
  const isDark = useSystemDark();
  const [step, setStep] = useState(1); // 1..4
  const navigate = useNavigate();

  useEffect(() => {
    // Check if user is already logged in
    const checkAuth = async () => {
      try {
        const token = localStorage.getItem('access_token');

        if (!token) {
          console.log('No token found, user is not authenticated');
          return;
        }

        console.log('Checking auth with token:', token.substring(0, 10) + '...');

        // apiClient already sends Authorization + cookies
        const response = await apiClient.get('/auth/me');

        console.log('Auth check response status:', response.status);

        if (response.status === 200) {
          const userData = response.data;
          console.log('User is authenticated:', userData);
          onLoginSuccess();
          navigate('/app/dashboard');
        } else {
          localStorage.removeItem('access_token');
          localStorage.removeItem('user_mini');
          console.log('Auth check failed, token might be invalid or expired');
        }
      } catch (error) {
        console.error('Auth check error:', error);
        localStorage.removeItem('access_token');
        localStorage.removeItem('user_mini');
      }
    };

    checkAuth();
  }, [navigate, onLoginSuccess]);

  const next = () => setStep((s) => Math.min(4, s + 1));
  const back = () => setStep((s) => Math.max(1, s - 1));
  const skipIntro = () => setStep(4);
  const backToIntro = () => setStep(1);

  const handleLoginSuccess = () => {
    onLoginSuccess();
    navigate('/app/dashboard');
  };

  return (
    <div className="min-h-screen">
      <GradientBackground isDark={isDark} />

      <main className="relative mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <section className="grid min-h-screen items-center gap-12 py-24 md:py-32 lg:grid-cols-2">
          <div className="flex flex-col justify-center">
            <AnimatePresence mode="wait">
              {step === 1 && (
                <motion.div
                  key="s1"
                  variants={slideVariants}
                  initial="initial"
                  animate="animate"
                  exit="exit"
                  className="space-y-6"
                >
                  <motion.h1
                    initial={{ filter: 'brightness(0.9)' }}
                    animate={{ filter: ['brightness(0.9)', 'brightness(1.15)', 'brightness(1)'] }}
                    transition={{ duration: 1.4 }}
                    className="text-6xl md:text-7xl font-dm font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-r from-pink-400 via-purple-400 to-violet-500 drop-shadow-[0_0_10px_rgba(200,150,255,0.3)]"
                  >
                    AI-Powered Personal Finance Analyzer
                  </motion.h1>
                  <p className="text-xl md:text-2xl font-inter font-medium text-gray-200 leading-relaxed">
                    Smarter insights. Simpler control. Safer spending.
                  </p>
                  <div className="flex items-center gap-3 pt-2">
                    <motion.button
                      whileHover={{ scale: 1.02 }}
                      whileTap={{ scale: 0.98 }}
                      onClick={next}
                      className="inline-flex items-center gap-2 rounded-2xl px-6 py-3 text-lg font-semibold bg-gradient-to-r from-pink-400 to-violet-500 text-white hover:opacity-90 transition-all duration-300"
                    >
                      Next →
                    </motion.button>
                    <button
                      onClick={skipIntro}
                      className="inline-flex items-center gap-2 rounded-2xl px-6 py-3 text-lg font-inter text-white/90 border border-white/30 hover:bg-white/10 transition-all duration-300"
                    >
                      Skip Intro →
                    </button>
                  </div>
                </motion.div>
              )}
              {step === 2 && (
                <motion.div
                  key="s2"
                  variants={slideVariants}
                  initial="initial"
                  animate="animate"
                  exit="exit"
                  className="space-y-5"
                >
                  <p className="text-4xl md:text-5xl font-dm font-semibold text-gray-100">
                    Do you often wonder where your money goes?
                  </p>
                  <p className="text-lg font-inter leading-relaxed text-gray-300">
                    We analyze your spending and find unusual patterns.
                  </p>
                  <div className="flex items-center gap-3 pt-2">
                    <button
                      onClick={back}
                      className="rounded-2xl px-6 py-3 text-lg font-inter text-white/90 border border-white/30 hover:bg-white/10 transition-all duration-300"
                    >
                      ← Back
                    </button>
                    <motion.button
                      whileHover={{ scale: 1.02 }}
                      whileTap={{ scale: 0.98 }}
                      onClick={next}
                      className="inline-flex items-center gap-2 rounded-2xl px-6 py-3 text-lg font-semibold bg-gradient-to-r from-pink-400 to-violet-500 text-white hover:opacity-90 transition-all duration-300"
                    >
                      Next →
                    </motion.button>
                  </div>
                </motion.div>
              )}
              {step === 3 && (
                <motion.div
                  key="s3"
                  variants={slideVariants}
                  initial="initial"
                  animate="animate"
                  exit="exit"
                  className="space-y-5"
                >
                  <p className="text-4xl md:text-5xl font-dm font-semibold text-gray-100">
                    Explainable AI for smarter financial decisions.
                  </p>
                  <p className="text-lg font-inter leading-relaxed text-gray-300">
                    We tell you why a transaction is flagged — not just that it is.
                  </p>
                  <div className="flex items-center gap-3 pt-2">
                    <button
                      onClick={back}
                      className="rounded-2xl px-6 py-3 text-lg font-inter text-white/90 border border-white/30 hover:bg-white/10 transition-all duration-300"
                    >
                      ← Back
                    </button>
                    <motion.button
                      whileHover={{ scale: 1.02 }}
                      whileTap={{ scale: 0.98 }}
                      onClick={next}
                      className="inline-flex items-center gap-2 rounded-2xl px-6 py-3 text-lg font-semibold bg-gradient-to-r from-pink-400 to-violet-500 text-white hover:opacity-90 transition-all duration-300"
                    >
                      Get Started — It’s Free →
                    </motion.button>
                  </div>
                </motion.div>
              )}
              {step === 4 && (
                <motion.div
                  key="s4"
                  variants={slideVariants}
                  initial="initial"
                  animate="animate"
                  exit="exit"
                  className="space-y-5"
                >
                  <h3 className="text-3xl md:text-4xl font-dm font-semibold tracking-tight text-white">
                    Your Smart Finance Companion
                  </h3>
                  <p className="text-base md:text-lg font-inter leading-relaxed text-gray-300">
                    Track your transactions, detect unusual spending, and get AI-driven insights about
                    your finances — all in one place.
                  </p>
                  <button
                    onClick={backToIntro}
                    className="rounded-2xl px-6 py-3 text-lg font-inter text-white/90 border border-white/30 hover:bg-white/10 transition-all duration-300 w-fit"
                  >
                    ← Back to Intro
                  </button>
                  <p className="sr-only">Login/Register</p>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          <div className="flex items-center justify-center">
            <div className={`w-full ${step < 4 ? 'hidden' : ''}`}>
              <AuthCard onLoginSuccess={handleLoginSuccess} />
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}