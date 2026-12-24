import { lazy, Suspense } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { ROLE_HOME_ROUTE } from './auth/permissions';
import { RoleGuard } from './components/auth/RoleGuard';
import { AuthProvider, useAuth } from './context/AuthContext';
import { FilterProvider } from './context/FilterContext';
import { MainLayout } from './components/layout/MainLayout';
import { LoginPage } from './pages/LoginPage';

const OverviewPage = lazy(() =>
  import('./pages/OverviewPage').then((m) => ({ default: m.OverviewPage }))
);
const LiveMonitoringPage = lazy(() =>
  import('./pages/LiveMonitoringPage').then((m) => ({ default: m.LiveMonitoringPage }))
);
const ViolationsPage = lazy(() =>
  import('./pages/ViolationsPage').then((m) => ({ default: m.ViolationsPage }))
);
const VehicleIntelligencePage = lazy(() =>
  import('./pages/VehicleIntelligencePage').then((m) => ({ default: m.VehicleIntelligencePage }))
);
const TrafficAnalyticsPage = lazy(() =>
  import('./pages/TrafficAnalyticsPage').then((m) => ({ default: m.TrafficAnalyticsPage }))
);
const EvidenceCenterPage = lazy(() =>
  import('./pages/EvidenceCenterPage').then((m) => ({ default: m.EvidenceCenterPage }))
);
const CameraManagementPage = lazy(() =>
  import('./pages/CameraManagementPage').then((m) => ({ default: m.CameraManagementPage }))
);

function AppRoutes() {
  const { user, loading } = useAuth();

  if (loading) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center text-xs text-slate-500">
        Verifying session...
      </div>
    );
  }

  if (!user) {
    return <LoginPage />;
  }

  const homeRoute = ROLE_HOME_ROUTE[user.role] || '/';

  return (
    <Suspense
      fallback={
        <div className="min-h-screen bg-slate-50 flex items-center justify-center text-xs text-slate-500">
          Loading workspace...
        </div>
      }
    >
      <Routes>
        <Route element={<MainLayout />}>
          <Route
            path="/"
            element={
              <RoleGuard allowedRoles={['admin', 'operator', 'reviewer']}>
                <OverviewPage />
              </RoleGuard>
            }
          />
          <Route
            path="/monitoring"
            element={
              <RoleGuard allowedRoles={['admin', 'operator']}>
                <LiveMonitoringPage />
              </RoleGuard>
            }
          />
          <Route path="/live" element={<Navigate to="/monitoring" replace />} />
          <Route
            path="/violations"
            element={
              <RoleGuard allowedRoles={['admin', 'operator', 'reviewer']}>
                <ViolationsPage />
              </RoleGuard>
            }
          />
          <Route
            path="/vehicles"
            element={
              <RoleGuard allowedRoles={['admin', 'operator', 'reviewer']}>
                <VehicleIntelligencePage />
              </RoleGuard>
            }
          />
          <Route
            path="/analytics"
            element={
              <RoleGuard allowedRoles={['admin', 'operator']}>
                <TrafficAnalyticsPage />
              </RoleGuard>
            }
          />
          <Route
            path="/evidence"
            element={
              <RoleGuard allowedRoles={['admin', 'reviewer']}>
                <EvidenceCenterPage />
              </RoleGuard>
            }
          />
          <Route
            path="/cameras"
            element={
              <RoleGuard allowedRoles={['admin']}>
                <CameraManagementPage />
              </RoleGuard>
            }
          />
          <Route path="*" element={<Navigate to={homeRoute} replace />} />
        </Route>
      </Routes>
    </Suspense>
  );
}

export function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <FilterProvider>
          <AppRoutes />
        </FilterProvider>
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
