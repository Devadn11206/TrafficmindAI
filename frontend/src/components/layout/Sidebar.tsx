import { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Camera,
  Car,
  FolderCheck,
  LayoutDashboard,
  ShieldAlert,
} from 'lucide-react';
import { NavLink } from 'react-router-dom';
import { ROLE_NAV_ITEMS, ROLE_WORKSPACE_META } from '../../auth/permissions';
import { useAuth } from '../../context/AuthContext';
import { useTrafficWebSocket } from '../../hooks/useTrafficWebSocket';
import { apiClient } from '../../services/api';

const ICON_MAP = {
  overview: LayoutDashboard,
  monitoring: Activity,
  violations: ShieldAlert,
  vehicles: Car,
  analytics: BarChart3,
  evidence: FolderCheck,
  cameras: Camera,
};

export function Sidebar() {
  const { user } = useAuth();
  const [pendingCount, setPendingCount] = useState<number>(0);

  const loadPendingCount = () => {
    apiClient
      .getViolations({ reviewStatus: 'pending', limit: 1 })
      .then((res) => setPendingCount(res.total))
      .catch(() => {});
  };

  useEffect(() => {
    loadPendingCount();
  }, []);

  useTrafficWebSocket(['violations:all'], (evt) => {
    if (evt.type === 'new_violation_candidate' || evt.type === 'violation_reviewed') {
      loadPendingCount();
    }
  });

  const role = user?.role ?? 'operator';
  const navItems = ROLE_NAV_ITEMS[role] ?? [];
  const meta = ROLE_WORKSPACE_META[role];

  return (
    <aside className="w-64 shrink-0 border-r border-slate-200 bg-white flex flex-col">
      <div className="h-14 px-4 flex items-center gap-2.5 border-b border-slate-200">
        <div className="h-7 w-7 rounded bg-blue-600 text-white flex items-center justify-center text-xs font-bold">
          TM
        </div>
        <div>
          <div className="text-sm font-semibold text-slate-900 leading-tight">TRAFFICMIND AI</div>
          <div className="text-[11px] text-slate-500">Command Center</div>
        </div>
      </div>

      <div className="px-3 pt-3 pb-1">
        <div
          className={`text-[10px] font-semibold tracking-wider uppercase px-2.5 py-1 rounded border text-center ${meta.badgeClass}`}
        >
          {meta.title}
        </div>
      </div>

      <nav className="flex-1 p-2.5 space-y-0.5">
        {navItems.map((item) => {
          const Icon = ICON_MAP[item.iconKey];
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === '/'}
              className={({ isActive }) =>
                `flex items-center justify-between gap-2 px-3 py-2 rounded-md text-xs font-medium transition-colors ${
                  isActive
                    ? meta.activeNavClass
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`
              }
            >
              {({ isActive }) => (
                <>
                  <span className="flex items-center gap-2.5">
                    <Icon className="h-4 w-4 shrink-0" />
                    <span>{item.label}</span>
                  </span>
                  {item.showPendingBadge && pendingCount > 0 && (
                    <span
                      className={`px-1.5 py-0.5 rounded-full text-[10px] font-semibold tabular-nums ${
                        isActive
                          ? 'bg-white/20 text-white'
                          : 'bg-amber-100 text-amber-800 border border-amber-200'
                      }`}
                    >
                      {pendingCount}
                    </span>
                  )}
                </>
              )}
            </NavLink>
          );
        })}
      </nav>

      <div className="p-3 border-t border-slate-200 text-[11px] text-slate-500">
        <div>Profile: RTX 3050 (4 GB VRAM)</div>
        <div>TRAFFICMIND AI • v1.0</div>
      </div>
    </aside>
  );
}
