import type { ReactNode } from 'react';
import { Navigate } from 'react-router-dom';
import { ROLE_HOME_ROUTE } from '../../auth/permissions';
import { useAuth } from '../../context/AuthContext';
import type { UserRole } from '../../types/traffic';

interface RoleGuardProps {
  allowedRoles: UserRole[];
  children: ReactNode;
}

export function RoleGuard({ allowedRoles, children }: RoleGuardProps) {
  const { user } = useAuth();
  if (!user) {
    return <Navigate to="/" replace />;
  }
  if (!allowedRoles.includes(user.role)) {
    const home = ROLE_HOME_ROUTE[user.role] || '/';
    return <Navigate to={`${home}?access_denied=1`} replace />;
  }
  return <>{children}</>;
}
