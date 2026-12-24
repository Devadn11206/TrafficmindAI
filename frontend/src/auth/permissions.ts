import type { UserRole } from '../types/traffic';

export type PermissionKey =
  | 'media:upload'
  | 'media:process'
  | 'stream:control'
  | 'violation:review'
  | 'plate:correct'
  | 'evidence:export'
  | 'hard_negatives:export'
  | 'watchlist:write'
  | 'watchlist:delete'
  | 'camera:configure'
  | 'retention:manage'
  | 'users:manage';

export const ROLE_HOME_ROUTE: Record<UserRole, string> = {
  admin: '/',
  operator: '/monitoring',
  reviewer: '/evidence',
};

export const ROLE_WORKSPACE_META: Record<
  UserRole,
  { title: string; badgeClass: string; activeNavClass: string }
> = {
  admin: {
    title: 'ADMINISTRATOR WORKSPACE',
    badgeClass: 'bg-indigo-50 text-indigo-700 border-indigo-200',
    activeNavClass: 'bg-slate-900 text-white',
  },
  operator: {
    title: 'OPERATIONS WORKSPACE',
    badgeClass: 'bg-blue-50 text-blue-700 border-blue-200',
    activeNavClass: 'bg-blue-600 text-white',
  },
  reviewer: {
    title: 'REVIEWER AUDIT WORKSPACE',
    badgeClass: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    activeNavClass: 'bg-emerald-600 text-white',
  },
};

export interface RoleNavDef {
  to: string;
  label: string;
  iconKey: 'overview' | 'monitoring' | 'violations' | 'vehicles' | 'analytics' | 'evidence' | 'cameras';
  showPendingBadge?: boolean;
}

export const ROLE_NAV_ITEMS: Record<UserRole, RoleNavDef[]> = {
  admin: [
    { to: '/', label: 'Command Overview', iconKey: 'overview' },
    { to: '/monitoring', label: 'Live Camera & Media Ingestion', iconKey: 'monitoring' },
    { to: '/violations', label: 'All Violations', iconKey: 'violations', showPendingBadge: true },
    { to: '/vehicles', label: 'Vehicle Intelligence', iconKey: 'vehicles' },
    { to: '/analytics', label: 'Traffic & Compliance Analytics', iconKey: 'analytics' },
    { to: '/evidence', label: 'Forensic Evidence Center', iconKey: 'evidence' },
    { to: '/cameras', label: 'Cameras, Calibration & Admin', iconKey: 'cameras' },
  ],
  operator: [
    { to: '/monitoring', label: 'Live Monitoring & Upload', iconKey: 'monitoring' },
    { to: '/', label: 'Traffic Operations Overview', iconKey: 'overview' },
    { to: '/vehicles', label: 'Vehicle & Plate Lookup', iconKey: 'vehicles' },
    { to: '/analytics', label: 'Traffic Flow Analytics', iconKey: 'analytics' },
    { to: '/violations', label: 'Live Violation Feed', iconKey: 'violations' },
  ],
  reviewer: [
    { to: '/evidence', label: 'Evidence Audit Queue', iconKey: 'evidence', showPendingBadge: true },
    { to: '/violations', label: 'Violation Triage & Review', iconKey: 'violations', showPendingBadge: true },
    { to: '/vehicles', label: 'Vehicle & Plate Verification', iconKey: 'vehicles' },
    { to: '/', label: 'Enforcement Audit Summary', iconKey: 'overview' },
  ],
};

export const ROLE_ALLOWED_ROUTES: Record<UserRole, string[]> = {
  admin: ['/', '/monitoring', '/violations', '/vehicles', '/analytics', '/evidence', '/cameras'],
  operator: ['/', '/monitoring', '/vehicles', '/analytics', '/violations'],
  reviewer: ['/', '/evidence', '/violations', '/vehicles'],
};

const ROLE_PERMISSIONS: Record<UserRole, Set<PermissionKey>> = {
  admin: new Set<PermissionKey>([
    'media:upload',
    'media:process',
    'stream:control',
    'violation:review',
    'plate:correct',
    'evidence:export',
    'hard_negatives:export',
    'watchlist:write',
    'watchlist:delete',
    'camera:configure',
    'retention:manage',
    'users:manage',
  ]),
  operator: new Set<PermissionKey>(['media:upload', 'media:process', 'stream:control']),
  reviewer: new Set<PermissionKey>([
    'violation:review',
    'plate:correct',
    'evidence:export',
    'hard_negatives:export',
    'watchlist:write',
  ]),
};

export function hasRolePermission(role: UserRole | undefined, perm: PermissionKey): boolean {
  if (!role) return false;
  return ROLE_PERMISSIONS[role]?.has(perm) ?? false;
}

export function canRoleAccessRoute(role: UserRole | undefined, path: string): boolean {
  if (!role) return false;
  const normalized = path.split('?')[0] || '/';
  return ROLE_ALLOWED_ROUTES[role]?.includes(normalized) ?? false;
}
