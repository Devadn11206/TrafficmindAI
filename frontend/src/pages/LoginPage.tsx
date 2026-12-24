import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';
import { Shield, TrafficCone } from 'lucide-react';
import { ROLE_HOME_ROUTE } from '../auth/permissions';
import { useAuth } from '../context/AuthContext';

const DEMO_ACCOUNTS = [
  {
    label: 'Sign in as Admin',
    email: 'admin@trafficmind.local',
    password: 'Admin@2026',
    desc: 'Full hardware, calibration, retention & audit control',
  },
  {
    label: 'Sign in as Operator',
    email: 'operator@trafficmind.local',
    password: 'Operator@2026',
    desc: 'Upload/process videos, monitor telemetry & analytics',
  },
  {
    label: 'Sign in as Reviewer',
    email: 'reviewer@trafficmind.local',
    password: 'Reviewer@2026',
    desc: 'Verify violations, correct plates & export bundles',
  },
];

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState('admin@trafficmind.local');
  const [password, setPassword] = useState('Admin@2026');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const loggedUser = await login(email, password);
      navigate(ROLE_HOME_ROUTE[loggedUser.role] || '/', { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setSubmitting(false);
    }
  };

  const handleDemoLogin = async (demoEmail: string, demoPassword: string) => {
    setEmail(demoEmail);
    setPassword(demoPassword);
    setError(null);
    setSubmitting(true);
    try {
      const loggedUser = await login(demoEmail, demoPassword);
      navigate(ROLE_HOME_ROUTE[loggedUser.role] || '/', { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 flex items-center justify-center p-4">
      <div className="w-full max-w-md bg-white border border-slate-200 rounded-md shadow-sm p-6 space-y-5">
        <div className="flex items-center gap-2.5 border-b border-slate-200 pb-4">
          <div className="h-9 w-9 rounded bg-slate-900 text-white flex items-center justify-center">
            <TrafficCone className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-semibold text-slate-900">TRAFFICMIND AI</h1>
            <p className="text-xs text-slate-500">Command Center Sign-In</p>
          </div>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Email</label>
            <input
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-200 rounded bg-white text-slate-900"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">Password</label>
            <input
              type="password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-200 rounded bg-white text-slate-900"
            />
          </div>
          {error && (
            <div className="text-xs text-red-600 bg-red-50 border border-red-200 rounded px-3 py-2">
              {error}
            </div>
          )}
          <button
            type="submit"
            disabled={submitting}
            className="w-full py-2 text-xs font-medium rounded bg-slate-900 text-white hover:bg-slate-800 disabled:opacity-50"
          >
            {submitting ? 'Signing in...' : 'Sign In'}
          </button>
        </form>

        <div className="border-t border-slate-200 pt-4 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-500 uppercase tracking-wide">
            <Shield className="h-3.5 w-3.5" />
            <span>Quick Dev Role Switcher</span>
          </div>
          <div className="space-y-1.5">
            {DEMO_ACCOUNTS.map((acc) => (
              <button
                key={acc.email}
                type="button"
                disabled={submitting}
                onClick={() => handleDemoLogin(acc.email, acc.password)}
                className="w-full text-left px-3 py-2 rounded border border-slate-200 hover:bg-slate-50 transition-colors"
              >
                <div className="text-xs font-semibold text-slate-800">{acc.label}</div>
                <div className="text-[11px] text-slate-500">{acc.desc}</div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
