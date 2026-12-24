import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react';
import {
  canRoleAccessRoute,
  hasRolePermission,
  ROLE_HOME_ROUTE,
  type PermissionKey,
} from '../auth/permissions';
import { AUTH_TOKEN_KEY, apiClient } from '../services/api';
import type { UserRead, UserRole } from '../types/traffic';

interface AuthContextValue {
  user: UserRead | null;
  token: string | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<UserRead>;
  logout: () => void;
  hasRole: (...roles: UserRole[]) => boolean;
  hasPermission: (perm: PermissionKey) => boolean;
  canAccessRoute: (path: string) => boolean;
  homeRoute: string;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setToken] = useState<string | null>(() => localStorage.getItem(AUTH_TOKEN_KEY));
  const [user, setUser] = useState<UserRead | null>(null);
  const [loading, setLoading] = useState<boolean>(() => Boolean(localStorage.getItem(AUTH_TOKEN_KEY)));

  useEffect(() => {
    let active = true;
    if (!token) {
      setUser(null);
      setLoading(false);
      return;
    }
    setLoading(true);
    apiClient
      .getMe()
      .then((me) => {
        if (active) setUser(me);
      })
      .catch(() => {
        if (active) {
          localStorage.removeItem(AUTH_TOKEN_KEY);
          setToken(null);
          setUser(null);
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [token]);

  const login = useCallback(async (email: string, password: string): Promise<UserRead> => {
    const res = await apiClient.login(email, password);
    localStorage.setItem(AUTH_TOKEN_KEY, res.access_token);
    setToken(res.access_token);
    setUser(res.user);
    return res.user;
  }, []);

  const logout = useCallback(() => {
    localStorage.removeItem(AUTH_TOKEN_KEY);
    setToken(null);
    setUser(null);
  }, []);

  const hasRole = useCallback(
    (...roles: UserRole[]) => {
      if (!user) return false;
      return roles.includes(user.role);
    },
    [user]
  );

  const hasPermission = useCallback(
    (perm: PermissionKey) => hasRolePermission(user?.role, perm),
    [user?.role]
  );

  const canAccessRoute = useCallback(
    (path: string) => canRoleAccessRoute(user?.role, path),
    [user?.role]
  );

  const homeRoute = user ? ROLE_HOME_ROUTE[user.role] : '/';

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        loading,
        login,
        logout,
        hasRole,
        hasPermission,
        canAccessRoute,
        homeRoute,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider');
  return ctx;
}
