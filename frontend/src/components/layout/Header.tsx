import { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Bell, Bot, Clock, LogOut, MapPin } from 'lucide-react';
import { ROLE_HOME_ROUTE } from '../../auth/permissions';
import { useAuth } from '../../context/AuthContext';
import { useTrafficWebSocket } from '../../hooks/useTrafficWebSocket';
import { apiClient } from '../../services/api';
import type { Camera, HealthStatusResponse, Intersection, UserRole } from '../../types/traffic';
import { TrafficAssistantDrawer } from '../assistant/TrafficAssistantDrawer';

const DEV_ROLE_CREDENTIALS: Record<UserRole, { email: string; password: string }> = {
  admin: { email: 'admin@trafficmind.local', password: 'Admin@2026' },
  operator: { email: 'operator@trafficmind.local', password: 'Operator@2026' },
  reviewer: { email: 'reviewer@trafficmind.local', password: 'Reviewer@2026' },
};

interface HeaderProps {
  intersections: Intersection[];
  cameras: Camera[];
  selectedIntersectionId: number | 'all';
  onSelectIntersection: (id: number | 'all') => void;
}

export function Header({
  intersections,
  cameras,
  selectedIntersectionId,
  onSelectIntersection,
}: HeaderProps) {
  const { user, login, logout } = useAuth();
  const navigate = useNavigate();
  const [health, setHealth] = useState<HealthStatusResponse | null>(null);
  const [healthError, setHealthError] = useState(false);
  const [now, setNow] = useState(() => new Date());
  const [toastMsg, setToastMsg] = useState<string | null>(null);
  const [assistantOpen, setAssistantOpen] = useState(false);

  const { connected: wsConnected } = useTrafficWebSocket(['violations:all'], (evt) => {
    if (evt.type === 'new_violation_candidate') {
      const code = String(evt.data.violation_code || 'Violation');
      const vtype = String(evt.data.violation_type || '').replace(/_/g, ' ');
      setToastMsg(`New candidate: ${code} (${vtype})`);
      setTimeout(() => setToastMsg(null), 6000);
    }
  });

  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    let active = true;
    const fetchHealth = async () => {
      try {
        const res = await apiClient.getHealth();
        if (active) {
          setHealth(res);
          setHealthError(false);
        }
      } catch {
        if (active) setHealthError(true);
      }
    };
    fetchHealth();
    const interval = setInterval(fetchHealth, 15000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  const utcStr = now.toISOString().slice(11, 19);
  const localStr = now.toLocaleTimeString('en-IN', { hour12: false });

  const isHealthy = health?.status === 'healthy' && !healthError;

  return (
    <header className="h-14 border-b border-slate-200 bg-white px-5 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-1.5 text-xs text-slate-600">
          <MapPin className="h-3.5 w-3.5 text-slate-400" />
          <select
            value={selectedIntersectionId}
            onChange={(e) =>
              onSelectIntersection(e.target.value === 'all' ? 'all' : Number(e.target.value))
            }
            className="border border-slate-200 rounded px-2 py-1 text-xs bg-slate-50 text-slate-800 focus:outline-none focus:ring-1 focus:ring-slate-400"
          >
            <option value="all">All Intersections ({intersections.length})</option>
            {intersections.map((i) => (
              <option key={i.id} value={i.id}>
                {i.code} — {i.name}
              </option>
            ))}
          </select>
        </div>

        <span className="text-xs text-slate-400">|</span>
        <span className="text-xs text-slate-600">
          Cameras: <strong className="text-slate-900">{cameras.length}</strong>
        </span>
      </div>

      <div className="flex items-center gap-4">
        <div className="flex items-center gap-1.5 text-xs text-slate-600 font-mono">
          <Clock className="h-3.5 w-3.5 text-slate-400" />
          <span>IST {localStr}</span>
          <span className="text-slate-300">/</span>
          <span className="text-slate-500">UTC {utcStr}</span>
        </div>

        <div
          className={`flex items-center gap-2 px-2.5 py-1 rounded-full border text-[11px] font-medium ${
            isHealthy
              ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
              : 'bg-amber-50 border-amber-200 text-amber-700'
          }`}
          title={
            health
              ? `PG: ${health.postgres} | Redis: ${health.redis} | MinIO: ${health.minio} | WS: ${wsConnected ? 'connected' : 'reconnecting'}`
              : 'Backend unreachable'
          }
        >
          <span
            className={`h-2 w-2 rounded-full ${isHealthy ? 'bg-emerald-500' : 'bg-amber-500'}`}
          />
          <span>
            {healthError
              ? 'API Offline'
              : health
                ? `System ${health.status.toUpperCase()}`
                : 'Checking...'}
          </span>
        </div>

        {toastMsg && (
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-amber-50 border border-amber-300 text-amber-800 text-[11px] font-medium">
            <Bell className="h-3 w-3" />
            <span>{toastMsg}</span>
          </div>
        )}

        <button
          type="button"
          onClick={() => setAssistantOpen(true)}
          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-blue-600 text-white text-xs font-medium hover:bg-blue-700"
        >
          <Bot className="h-3.5 w-3.5" />
          <span>Ask TrafficMind AI</span>
        </button>

        {user && (
          <div className="flex items-center gap-2 border-l border-slate-200 pl-3">
            <span className="text-xs text-slate-700 font-medium">{user.full_name}</span>
            <select
              aria-label="Switch Role"
              value={user.role}
              onChange={async (e) => {
                const targetRole = e.target.value as UserRole;
                const creds = DEV_ROLE_CREDENTIALS[targetRole];
                if (!creds) return;
                try {
                  const u = await login(creds.email, creds.password);
                  navigate(ROLE_HOME_ROUTE[u.role] || '/', { replace: true });
                } catch {
                  // ignore if dev account not present
                }
              }}
              className="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-800 font-semibold uppercase"
              title="Quick Switch Role (Dev/Demo)"
            >
              <option value="admin">ADMIN</option>
              <option value="operator">OPERATOR</option>
              <option value="reviewer">REVIEWER</option>
            </select>
            <button
              onClick={logout}
              title="Sign Out"
              className="p-1 rounded hover:bg-slate-100 text-slate-500 hover:text-slate-800"
            >
              <LogOut className="h-3.5 w-3.5" />
            </button>
          </div>
        )}
      </div>
      <TrafficAssistantDrawer
        open={assistantOpen}
        onClose={() => setAssistantOpen(false)}
        intersectionId={selectedIntersectionId === 'all' ? undefined : selectedIntersectionId}
      />
    </header>
  );
}
