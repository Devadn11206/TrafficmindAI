import { useEffect, useState } from 'react';
import { Outlet, useSearchParams } from 'react-router-dom';
import { AlertTriangle, X } from 'lucide-react';
import { useGlobalFilters } from '../../context/FilterContext';
import { apiClient } from '../../services/api';
import type { Camera, Intersection } from '../../types/traffic';
import { GlobalFilterBar } from '../common/GlobalFilterBar';
import { Header } from './Header';
import { Sidebar } from './Sidebar';

export function MainLayout() {
  const [intersections, setIntersections] = useState<Intersection[]>([]);
  const [cameras, setCameras] = useState<Camera[]>([]);
  const { filters, setFilter } = useGlobalFilters();
  const [searchParams, setSearchParams] = useSearchParams();
  const accessDenied = searchParams.get('access_denied') === '1';

  useEffect(() => {
    apiClient.getIntersections().then(setIntersections).catch(() => {});
    apiClient.getCameras().then(setCameras).catch(() => {});
  }, []);

  const selectedIntersectionId: number | 'all' = filters.intersectionId
    ? Number(filters.intersectionId)
    : 'all';

  return (
    <div className="min-h-screen flex bg-[#F8FAFC] text-[#0F172A]">
      <Sidebar />
      <div className="flex-1 flex flex-col min-w-0">
        <Header
          intersections={intersections}
          cameras={cameras}
          selectedIntersectionId={selectedIntersectionId}
          onSelectIntersection={(id) => setFilter('intersectionId', id === 'all' ? '' : String(id))}
        />
        <main className="flex-1 p-5 overflow-auto space-y-4">
          {accessDenied && (
            <div className="bg-amber-50 border border-amber-200 text-amber-800 rounded-md px-3 py-2 text-xs flex items-center justify-between">
              <span className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-amber-600" />
                <span>
                  Access restricted for your role. Redirected to your authorized workspace.
                </span>
              </span>
              <button
                type="button"
                onClick={() => {
                  const next = new URLSearchParams(searchParams);
                  next.delete('access_denied');
                  setSearchParams(next, { replace: true });
                }}
                className="p-0.5 rounded hover:bg-amber-100"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
          <GlobalFilterBar intersections={intersections} cameras={cameras} />
          <Outlet context={{ intersections, cameras, selectedIntersectionId }} />
        </main>
      </div>
    </div>
  );
}
